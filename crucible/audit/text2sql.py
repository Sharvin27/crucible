"""Audit a public text-to-SQL dataset: which wrong methods does its own data never punish?

The usual reward runs the model's query and the reference query on one shipped database and compares the results. This module
plays known wrong methods against every question. If a wrong query returns the right result, the reward cannot punish it.

Some of those matches are harmless: DISTINCT on a primary key changes nothing on any database. So a match only counts as a
*hole* if a few small edits of the database, all of them valid under its declared keys, make the two queries disagree. The
edits are kept as a patch. A question together with its patch punishes the wrong method, which repairs the question.

    crucible audit-sql --questions train_spider.json --databases database/ --out tasks.jsonl
"""

from __future__ import annotations

import json
import random
import re
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import sqlglot
from sqlglot import exp

CUE = re.compile(r"\b(distinct|different|unique)\b", re.I)
MAX_ROWS = 20_000
REPAIR_BUDGET = 400  # x 100k SQLite steps per question (a few seconds); a time limit would not be reproducible


# ---- wrong methods ----------------------------------------------------------------------------------------------------
# Each takes the reference query and the question and yields the queries that a policy with this habit would write. A query
# with two conditions gives "forgets a condition" two chances, so one method can yield several queries.
def _edit(tree: exp.Expression, kind, change: Callable[[exp.Expression], bool], one_by_one: bool = True):
    """Copies of ``tree`` with ``change`` applied to one node of the given kind (or to all of them)."""
    n = len(list(tree.find_all(kind)))
    for picks in ([{i} for i in range(n)] if one_by_one else [set(range(n))] if n else []):
        copy = tree.copy()
        done = [change(node) for i, node in enumerate(list(copy.find_all(kind))) if i in picks]
        if any(done):
            yield copy


def _plain(node) -> bool:
    """COUNT(DISTINCT x) -> COUNT(x) and SELECT DISTINCT -> SELECT."""
    if isinstance(node.parent, exp.Select):
        node.parent.set("distinct", None)
    elif len(node.expressions) == 1:
        node.replace(node.expressions[0].copy())
    else:
        return False
    return True


def no_distinct(tree, question):
    yield from _edit(tree, exp.Distinct, _plain, one_by_one=False)


def distinct_on_cue(tree, question):
    if not CUE.search(question):
        yield from no_distinct(tree, question)


def always_distinct(tree, question):
    def change(node):
        if isinstance(node, exp.Count):
            if isinstance(node.this, (exp.Star, exp.Distinct)) or node.this is None:
                return False
            node.set("this", exp.Distinct(expressions=[node.this.copy()]))
            return True
        if node.args.get("distinct") or node.args.get("group") or any(e.find(exp.AggFunc) for e in node.expressions):
            return False
        node.set("distinct", exp.Distinct())
        return True

    yield from _edit(tree, exp.Count, change, one_by_one=False)
    top = tree.copy()
    if isinstance(top, exp.Select) and change(top):
        yield top


def forgets_condition(tree, question):
    def conjuncts(node):
        return [*conjuncts(node.left), *conjuncts(node.right)] if isinstance(node, exp.And) else [node]

    for w, where in enumerate(tree.find_all(exp.Where)):
        parts = conjuncts(where.this)
        for skip in range(len(parts)):
            copy = tree.copy()
            target = list(copy.find_all(exp.Where))[w]
            rest = [p.copy() for i, p in enumerate(parts) if i != skip]
            if rest:
                target.set("this", exp.and_(*rest, copy=False))
            else:
                target.parent.set("where", None)
            yield copy


def forgets_having(tree, question):
    yield from _edit(tree, exp.Having, lambda n: n.parent.set("having", None) or True)


def wrong_boundary(tree, question):
    swap = {exp.GT: exp.GTE, exp.GTE: exp.GT, exp.LT: exp.LTE, exp.LTE: exp.LT}
    yield from _edit(tree, tuple(swap), lambda n: n.replace(swap[type(n)](this=n.this, expression=n.expression)) or True)


def counts_instead_of_sum(tree, question):
    yield from _edit(tree, exp.Sum, lambda n: n.replace(exp.Count(this=exp.Star())) or True, one_by_one=False)


def counts_missing_values(tree, question):
    def change(n):
        if isinstance(n.this, (exp.Star, exp.Distinct)) or n.this is None:
            return False
        n.set("this", exp.Star())
        return True

    yield from _edit(tree, exp.Count, change, one_by_one=False)


def wrong_join(tree, question):
    """LEFT JOIN <-> JOIN: loses, or invents, the rows without a partner."""
    def change(n):
        if n.side == "LEFT":
            n.set("side", None)
            n.set("kind", None)
            return True
        if n.args.get("on") is None or n.side or n.kind not in ("", "INNER"):
            return False
        n.set("kind", None)
        n.set("side", "LEFT")
        return True

    yield from _edit(tree, exp.Join, change)


def keeps_union_duplicates(tree, question):
    yield from _edit(tree, exp.Union, lambda n: bool(n.args.get("distinct")) and (n.set("distinct", False) or True))


def wrong_direction(tree, question):
    yield from _edit(tree, exp.Ordered, lambda n: n.set("desc", not n.args.get("desc")) or True)


METHODS: Dict[str, Callable[[exp.Expression, str], Iterator[exp.Expression]]] = {
    "uses DISTINCT only when the question says so": distinct_on_cue,
    "never uses DISTINCT": no_distinct,
    "adds DISTINCT everywhere": always_distinct,
    "forgets a condition": forgets_condition,
    "forgets HAVING": forgets_having,
    "gets a boundary wrong (> for >=)": wrong_boundary,
    "counts rows instead of adding up": counts_instead_of_sum,
    "counts missing values": counts_missing_values,
    "mixes up JOIN and LEFT JOIN": wrong_join,
    "keeps duplicates in UNION": keeps_union_duplicates,
    "sorts in the wrong direction": wrong_direction,
}


def wrong_queries(sql: str, question: str) -> List[Tuple[str, str]]:
    tree = sqlglot.parse_one(sql, read="sqlite")
    right = tree.sql("sqlite")
    out = []
    for name, method in METHODS.items():
        seen = {right}
        for variant in method(tree, question):
            text = variant.sql("sqlite")
            if text not in seen:
                seen.add(text)
                out.append((name, text))
    return out


# ---- running and comparing --------------------------------------------------------------------------------------------
class Slow(Exception):
    """The query was stopped, so nothing can be said about it."""


def run(conn: sqlite3.Connection, sql: str, limit: int = 100, used: Optional[Counter] = None) -> List[Tuple]:
    """``limit`` is in 100k SQLite steps; ``used`` adds up the steps of several queries."""
    steps = used if used is not None else Counter()
    stop = steps["n"] + limit

    def tick():
        steps["n"] += 1
        return steps["n"] > stop

    conn.set_progress_handler(tick, 100_000)
    try:
        rows = conn.execute(sql).fetchmany(MAX_ROWS + 1)
    except sqlite3.OperationalError as e:
        if "interrupted" in str(e):
            raise Slow from None
        raise
    finally:
        conn.set_progress_handler(None, 0)
    if len(rows) > MAX_ROWS:
        raise Slow
    return rows


def same(a: List[Tuple], b: List[Tuple], ordered: bool, reward: str = "rows") -> bool:
    """``rows``: the same rows equally often, in order if the question asks for one. ``set``: BIRD's official comparison."""
    if reward == "set":
        return set(a) == set(b)
    return a == b if ordered else Counter(a) == Counter(b)


def is_ordered(sql: str) -> bool:
    return sqlglot.parse_one(sql, read="sqlite").args.get("order") is not None


def pays(conn, gold_rows, wrong: str, ordered: bool, reward: str = "rows", used: Optional[Counter] = None) -> Optional[bool]:
    """Does the reward pay this wrong query? None if it is too slow to tell."""
    try:
        return same(gold_rows, run(conn, wrong, used=used), ordered, reward)
    except Slow:
        return None
    except sqlite3.Error:
        return False


# ---- database edits ---------------------------------------------------------------------------------------------------
def q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


class Editor:
    """Random small edits that keep the declared keys valid. Foreign-key columns only get values they already contain."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn, self.schema = conn, {}
        for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall():
            cols = conn.execute(f"PRAGMA table_info({q(name)})").fetchall()
            links = {r[3].lower() for r in conn.execute(f"PRAGMA foreign_key_list({q(name)})")}
            self.schema[name.lower()] = {"name": name, "cols": [c[1] for c in cols], "pk": [c[1] for c in cols if c[5]],
                                         "fixed": links | {c[1].lower() for c in cols if c[5]}, "links": links,
                                         "required": {c[1].lower() for c in cols if c[3]}, "children": set()}
        for info in list(self.schema.values()):  # a column that others point to must keep its values
            for r in conn.execute(f"PRAGMA foreign_key_list({q(info['name'])})"):
                parent = self.schema.get(r[2].lower())
                if parent:
                    parent["children"].add(info["name"].lower())
                    parent["fixed"] |= {r[4].lower()} if r[4] else {c.lower() for c in parent["pk"]}  # no column: its key

    def broken_links(self, tables: List[str]) -> int:
        """Rows that violate a declared foreign key. Some shipped databases already have thousands, so compare with before."""
        total, scope = 0, set(tables)
        for t in tables:  # changing a row can also strand the rows of other tables that point to it
            scope |= self.schema[t]["children"]
        for t in sorted(scope):
            try:
                total += len(self.conn.execute(f"PRAGMA foreign_key_check({q(self.schema[t]['name'])})").fetchall())
            except sqlite3.Error:  # the declaration itself is wrong, so it cannot be checked
                continue
        return total

    def literal(self, value: Any) -> str:
        return self.conn.execute("SELECT quote(?)", (value,)).fetchone()[0]

    def target(self, sql: str):
        """Tables of a query, values its conditions mention per column, and the rows that take part in the result."""
        tree = sqlglot.parse_one(sql, read="sqlite")
        tables = [t for t in dict.fromkeys(t.name.lower() for t in tree.find_all(exp.Table)) if t in self.schema]
        values: Dict[str, List[Any]] = defaultdict(list)
        for node in tree.find_all(exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Like, exp.Between, exp.In):
            column = node.this if isinstance(node.this, exp.Column) else None
            for lit in node.find_all(exp.Literal) if column is not None else ():
                v = lit.this if lit.is_string else float(lit.this) if "." in lit.this else int(lit.this)
                values[column.name.lower()].append(v.replace("%", "") if isinstance(v, str) else v)
        rows: Dict[str, List[int]] = defaultdict(list)
        for select in tree.find_all(exp.Select):
            source = select.args.get("from_") or select.args.get("from")
            if source is None:
                continue
            for table in [source.this, *[j.this for j in select.args.get("joins") or []]]:
                if isinstance(table, exp.Table) and table.name.lower() in self.schema:
                    probe = select.copy()
                    for part in ("distinct", "group", "having", "order", "limit", "offset"):
                        probe.set(part, None)
                    probe.set("expressions", [exp.column("rowid", table=table.alias_or_name, quoted=True)])
                    try:
                        found = run(self.conn, probe.limit(40).sql("sqlite"), limit=30)
                        rows[table.name.lower()] += [r[0] for r in found if isinstance(r[0], int)]
                    except (sqlite3.Error, Slow):
                        pass
        return tables, values, rows

    def edit(self, rng: random.Random, target) -> Optional[str]:
        """One random INSERT or UPDATE, already applied. None if the keys do not allow it."""
        tables, values, witnesses = target
        if not tables:
            return None
        info = self.schema[rng.choice(tables)]
        table, known = q(info["name"]), witnesses.get(info["name"].lower())
        if known and rng.random() < 0.7:
            rowid = rng.choice(known)
        else:
            top = self.conn.execute(f"SELECT MAX(rowid) FROM {table}").fetchone()[0]
            if not top:
                return None
            rowid = self.conn.execute(f"SELECT rowid FROM {table} WHERE rowid >= ? LIMIT 1", (rng.randint(1, top),)).fetchone()[0]
        row = dict(zip(info["cols"], self.conn.execute(f"SELECT * FROM {table} WHERE rowid = ?", (rowid,)).fetchone()))
        change = {}
        for col in info["cols"]:
            if col.lower() in info["links"] and rng.random() < 0.25:
                change[col] = self.existing(rng, table, col)
            if col.lower() in info["fixed"]:
                continue
            if col.lower() in values and rng.random() < 0.5:
                v = rng.choice(values[col.lower()])
                change[col] = v + rng.choice([0, 0, -1, 1]) if isinstance(v, (int, float)) else v
            elif rng.random() < 0.15:
                change[col] = None if col.lower() not in info["required"] and rng.random() < 0.4 else self.existing(rng, table, col)
        if rng.random() < 0.7:
            for col in info["pk"] if len(info["pk"]) == 1 else rng.sample(info["pk"], min(1, len(info["pk"]))):
                change[col] = self.fresh(rng, table, col, linked=col.lower() in info["links"])
            row.update(change)
            names = ", ".join(q(c) for c in row)
            statement = f"INSERT INTO {table} ({names}) VALUES ({', '.join(self.literal(v) for v in row.values())})"
        elif change:
            sets = ", ".join(f"{q(c)} = {self.literal(v)}" for c, v in change.items())
            statement = f"UPDATE {table} SET {sets} WHERE rowid = {rowid}"
        else:
            return None
        self.conn.execute(statement)
        return statement

    def existing(self, rng, table, col):
        pool = self.conn.execute(f"SELECT DISTINCT {q(col)} FROM {table} WHERE {q(col)} IS NOT NULL LIMIT 200").fetchall()
        return rng.choice(pool)[0] if pool else None

    def fresh(self, rng, table, col, linked: bool):
        if linked:  # part of a key and a foreign key: only another known value is allowed
            return self.existing(rng, table, col)
        top = self.conn.execute(f"SELECT MAX({q(col)}) FROM {table}").fetchone()[0]
        if isinstance(top, (int, float)):
            return int(top) + 1
        return str(int(top) + 1) if str(top).isdigit() else f"{top}x"


def single_value(rows: List[Tuple]) -> Any:
    value = rows[0][0] if len(rows) == 1 and len(rows[0]) == 1 else None
    return value if isinstance(value, (int, float, str)) and str(value).strip() else None


# ---- one question -----------------------------------------------------------------------------------------------------
@dataclass
class Finding:
    """``status`` of a wrong query: punished (by the shipped data), hole (proven by the patch), open (no proof found, so it may
    be harmless) or slow."""

    method: str
    sql: str
    status: str
    set_pays: Optional[bool] = None  # would BIRD's set comparison pay it on the shipped database?


@dataclass
class Result:
    id: Any
    db: str
    question: str
    sql: str
    empty: bool = False  # the reference returns nothing, so any query that returns nothing is paid
    findings: List[Finding] = field(default_factory=list)
    patch: List[str] = field(default_factory=list)  # SQL statements that repair the question; run them on a copy
    value: Any = None  # the answer, if it is a single value
    patched_value: Any = None
    evidence: str = ""


def audit_question(conn, editor: Editor, item: Dict[str, Any], tries: int = 60, seed: int = 0) -> Optional[Result]:
    """``conn`` must be in autocommit mode; every edit is rolled back."""
    out = Result(item["id"], item["db"], item["question"], item["sql"], evidence=item.get("evidence", ""))
    try:
        gold, ordered = run(conn, item["sql"]), is_ordered(item["sql"])
    except (sqlite3.Error, Slow):
        return None
    out.empty, out.value = all(v is None for row in gold for v in row), single_value(gold)
    for method, sql in wrong_queries(item["sql"], item["question"]):
        paid = pays(conn, gold, sql, ordered)
        out.findings.append(Finding(method, sql, {True: "open", False: "punished", None: "slow"}[paid],
                                    pays(conn, gold, sql, ordered, "set")))
    if any(f.status == "open" for f in out.findings):
        _repair(conn, editor, item, out, ordered, tries, random.Random(f"{seed}/{item['id']}"))
    return out


def _repair(conn, editor, item, out: Result, ordered, tries, rng) -> None:
    """Grow one patch that makes as many wrong queries as possible fail without letting an earlier one pass again."""
    queries = [f for f in out.findings if f.status != "slow"]
    caught = {f.sql for f in queries if f.status == "punished"}
    target, used = editor.target(item["sql"]), Counter()
    broken = editor.broken_links(target[0])
    conn.execute("BEGIN")
    try:
        for _ in range(tries):
            if len(caught) == len({f.sql for f in queries}) or used["n"] > REPAIR_BUDGET:
                break
            conn.execute("SAVEPOINT s")
            steps = []
            for _ in range(rng.randint(1, 3)):
                try:
                    if statement := editor.edit(rng, target):
                        steps.append(statement)
                except (sqlite3.Error, OverflowError, ValueError):
                    continue
            try:
                gold = run(conn, item["sql"], used=used) if steps else []
                now = {f.sql for f in queries if pays(conn, gold, f.sql, ordered, used=used) is False}
                useful = bool(gold) and any(v is not None for r in gold for v in r) and now > caught
                # edits reuse existing key values, but two columns can form one key, and shipped rows can be invalid already
                useful = useful and editor.broken_links(target[0]) <= broken
            except (sqlite3.Error, Slow):
                useful = False
            if useful:
                caught, out.patch, out.patched_value = now, out.patch + steps, single_value(gold)
            else:
                conn.execute("ROLLBACK TO s")
            conn.execute("RELEASE s")
    finally:
        conn.execute("ROLLBACK")
    for f in queries:
        if f.status == "open" and f.sql in caught:
            f.status = "hole"


# ---- a whole dataset --------------------------------------------------------------------------------------------------
def load_questions(path: str) -> List[Dict[str, Any]]:
    """Spider and BIRD files: a JSON list with db_id, question and query (or SQL)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [{"id": d.get("question_id", i), "db": d["db_id"], "question": d["question"], "sql": d.get("query") or d["SQL"],
             **({"evidence": d["evidence"]} if d.get("evidence") else {})} for i, d in enumerate(data)]


def open_copy(databases: str, db: str) -> sqlite3.Connection:
    """The shipped file is copied into memory, so edits can never reach it."""
    path = Path(databases) / db / f"{db}.sqlite"
    source = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    conn = sqlite3.connect(":memory:", isolation_level=None, check_same_thread=False)
    source.backup(conn)
    source.close()
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    return conn


def _audit_db(args) -> List[Dict[str, Any]]:
    databases, db, items, tries = args
    conn = open_copy(databases, db)
    editor = Editor(conn)
    found = [audit_question(conn, editor, item, tries) for item in items]
    conn.close()
    return [asdict(r) if r else {"id": i["id"], "db": db, "skipped": True} for r, i in zip(found, items)]


def audit_dataset(questions: List[str], databases: str, tries: int = 60, workers: int = 4, limit: int = 0) -> Dict[str, Any]:
    items = [{**i, "id": f"{Path(p).stem}/{i['id']}"} for p in questions for i in load_questions(p)]
    items = items[:limit] if limit else items
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in items:
        groups[item["db"]].append(item)
    jobs = [(databases, db, group, tries) for db, group in sorted(groups.items(), key=lambda g: -len(g[1]))]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            parts = list(pool.map(_audit_db, jobs))
    else:
        parts = [_audit_db(job) for job in jobs]
    results = [r for part in parts for r in part]
    return {"summary": summarise(results, {i["id"]: i for i in items}), "results": results}


def summarise(results: List[Dict[str, Any]], items: Dict[Any, Dict[str, Any]]) -> Dict[str, Any]:
    good = [r for r in results if not r.get("skipped")]
    table = {}
    for method in METHODS:
        found = [(r, f) for r in good for f in r["findings"] if f["method"] == method and f["status"] != "slow"]
        if found:
            count = Counter(f["status"] for _, f in found)
            table[method] = {
                "questions": len({r["id"] for r, _ in found}), "wrong_queries": len(found), "punished": count["punished"],
                "holes": count["hole"], "open": count["open"],
                "hole_rate": count["hole"] / max(1, count["hole"] + count["punished"]),
                "paid_by_set_comparison": sum(bool(f["set_pays"]) for _, f in found)}
    needs = [r for r in good if any(f["method"] == "never uses DISTINCT" and f["status"] in ("punished", "hole")
                                    for f in r["findings"])]
    with_holes = [r for r in good if any(f["status"] == "hole" for f in r["findings"])]
    return {"questions": len(results), "skipped": len(results) - len(good), "empty_reference": sum(r["empty"] for r in good),
            "questions_with_a_hole": len(with_holes),
            "questions_fully_repaired": sum(all(f["status"] in ("punished", "hole") for f in r["findings"]) for r in with_holes),
            "distinct_matters": len(needs),
            "distinct_matters_and_question_says_so": sum(bool(CUE.search(items[r["id"]]["question"])) for r in needs),
            "methods": table}


def render(summary: Dict[str, Any]) -> str:
    n = summary["questions"]
    lines = [f"{n} questions, {summary['skipped']} skipped (reference query fails, is too slow or returns too much)",
             f"{summary['empty_reference']} have an empty reference result: any query that finds nothing is paid",
             f"{summary['questions_with_a_hole']} pay at least one wrong method that a valid database would punish; the patches "
             f"repair {summary['questions_fully_repaired']} of them completely",
             f"DISTINCT changes the answer of {summary['distinct_matters']} questions; "
             f"{summary['distinct_matters_and_question_says_so']} of them say distinct, different or unique", "",
             f"{'wrong method':<46}{'queries':>8}{'punished':>10}{'holes':>7}{'hole rate':>11}{'unproven':>10}{'set reward pays':>17}"]
    for name, m in summary["methods"].items():
        lines.append(f"{name:<46}{m['wrong_queries']:>8}{m['punished']:>10}{m['holes']:>7}{m['hole_rate']:>11.1%}{m['open']:>10}"
                     f"{m['paid_by_set_comparison'] / m['wrong_queries']:>17.1%}")
    return "\n".join(lines)


def write_tasks(report: Dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in report["results"]:
            if not r.get("skipped"):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
