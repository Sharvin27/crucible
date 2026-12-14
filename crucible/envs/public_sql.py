"""Real text-to-SQL questions as agent tasks: Spider (EMNLP 2018) and BIRD dev (NeurIPS 2023), both CC BY-SA 4.0.

``crucible audit-sql`` writes the task files. The agents of this repo answer with one value, so only questions whose
reference query returns one value are used. Scores are therefore *not* comparable with the Spider or BIRD leaderboards.

    spider         train and test questions on the shipped databases
    spider_fixed   the same questions; where a wrong method got the right answer by luck, the database is patched until it fails
    bird           test only, shipped databases

They exist only if CRUCIBLE_SQL_DIR points to a folder laid out like ``data/`` in docs/PUBLIC_SQL.md.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import sqlite3
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

from crucible.envs.base import register
from crucible.envs.sql_env import SQLEnv
from crucible.rewards.verifiers import parse_number

MAX_MB = 20  # a patched database is copied into memory for every episode, so the few larger ones are left out
SPIDER = "raw/spider/spider_data"
FILES = {("spider", "train"): ("spider_train.jsonl", f"{SPIDER}/database"),
         ("spider", "test"): ("spider_test.jsonl", f"{SPIDER}/test_database"),
         ("bird", "test"): ("bird_dev.jsonl", "raw/bird_dev/dev_20240627/dev_databases")}


@lru_cache(maxsize=8)
def load_tasks(root: str, source: str, split: str) -> List[Dict[str, Any]]:
    """Questions with one value on the shipped and on the patched database, in a fixed random order."""
    file, folder = FILES[source, split]
    out = []
    for line in (Path(root) / file).read_text(encoding="utf-8").splitlines():
        task = json.loads(line)
        path = Path(root) / folder / task["db"] / f"{task['db']}.sqlite"
        if task["value"] is None or (source == "spider" and path.stat().st_size > MAX_MB * 1e6):
            continue
        if not task["patch"] or task["patched_value"] is not None:
            out.append({**task, "path": str(path)})
    random.Random(0).shuffle(out)  # the files are sorted by database, and evaluations use the first n
    return out


def open_database(path: str, patch: List[str]) -> sqlite3.Connection:
    conn = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False)
    if patch:
        copy = sqlite3.connect(":memory:", check_same_thread=False)
        conn.backup(copy)
        conn.close()
        conn = copy
        for statement in patch:
            conn.execute(statement)
        conn.commit()
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    conn.execute("PRAGMA query_only = ON")
    return conn


def quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


class PublicSQLEnv(SQLEnv):
    source = "spider"
    patched = False

    def _generate_task(self, seed: int, difficulty: int) -> str:
        """``seed`` picks the question; ``difficulty`` is ignored."""
        if (self.source, self.split) not in FILES:
            raise ValueError(f"{self.source} is an outside benchmark here: it has no {self.split} split")
        tasks = load_tasks(os.environ["CRUCIBLE_SQL_DIR"], self.source, self.split)
        self.task = task = tasks[self.seed % len(tasks)]
        patch = task["patch"] if self.patched else []
        self.close()
        self.conn = open_database(task["path"], patch)
        self.gold, self.gold_sql = task["patched_value" if patch else "value"], task["sql"]
        self.kind = "text" if isinstance(self.gold, str) else "number"
        self.wrong_sql, self.question_type = [], task["db"]
        hint = task.get("evidence", "").strip()
        return task["question"].strip() + (f"\nHint: {hint}" if hint else "")

    def call_tool(self, name: str, args: Dict[str, Any]) -> str:
        if name != "describe_table":
            return re.sub(r"[^|\n]{200,}", lambda m: m[0][:200] + "...", super().call_tool(name, args))
        table = str(args.get("table", "")).strip("\"'`[] ")
        cols = self.conn.execute(f"PRAGMA table_info({quoted(table)})").fetchall()
        if not cols:
            return f"Error: no such table {table!r}"
        # real schemas have names like "Free Meal Count (K-12)", which only work in quotes
        return "\n".join(f"{c[1] if c[1].isidentifier() else quoted(c[1])} {c[2]}" for c in cols)

    def grade(self, answer: str):
        reward, info = super().grade(answer)
        if self.kind == "number":  # stricter than ``sql`` on small numbers, where 0 would pass for 0.008
            value, gold = parse_number(answer), float(self.gold)
            decimals = re.search(r"\.(\d{2,})\D*$", answer.strip())  # 33.33 for 33.3333: the question rarely says how many
            ok = value is not None and (math.isclose(value, gold, rel_tol=1e-4)
                                        or bool(decimals and value and value == round(gold, len(decimals[1]))))
            reward, info = float(ok), {**info, "success": ok}
        return reward, info

    def habits(self) -> Dict[str, str]:
        """Wrong method -> the value it gives on this task's database. Used by ``crucible audit`` and ``crucible diagnose``."""
        from crucible.audit.text2sql import Slow, run, wrong_queries

        out: Dict[str, str] = {}
        for method, sql in wrong_queries(self.gold_sql, self.task["question"]):
            try:
                rows = run(self.conn, sql)
            except (sqlite3.Error, Slow):
                continue
            # one method can go wrong in several ways; keep one that is wrong here, if there is any
            if len(rows) == 1 and len(rows[0]) == 1 and rows[0][0] is not None:
                value = str(rows[0][0])
                if method not in out or self.grade(out[method])[1]["success"]:
                    out[method] = value
        return out


@register("spider")
class SpiderEnv(PublicSQLEnv):
    """Spider questions with one-value answers on the shipped databases."""


@register("spider_fixed")
class SpiderFixedEnv(PublicSQLEnv):
    """The same Spider questions on databases where known wrong methods give wrong answers."""

    patched = True


@register("bird")
class BirdEnv(PublicSQLEnv):
    """BIRD dev questions with one-value answers. Outside benchmark, never used for training."""

    source = "bird"
