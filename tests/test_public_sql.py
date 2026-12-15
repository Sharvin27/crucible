"""The dataset audit and the Spider/BIRD environments, on a small stand-in with the same file layout."""

import json
import sqlite3

import pytest

sqlglot = pytest.importorskip("sqlglot")

from crucible.audit import text2sql as t  # noqa: E402
from crucible.envs import base, make  # noqa: E402

QUESTIONS = [
    ("In how many cities do shops exist?", "SELECT COUNT(DISTINCT city) FROM shop"),
    ("How many shops have more than 10 staff?", "SELECT COUNT(*) FROM shop WHERE staff > 10"),
    ("How many different ids are there?", "SELECT COUNT(DISTINCT id) FROM shop"),
    ("What is the average staff?", 'SELECT AVG(staff) FROM shop'),
    ("List the cities.", "SELECT city FROM shop"),
    ("Is there a shop in Rome?", "SELECT name FROM shop WHERE city = 'Rome'"),
    ("Broken?", "SELECT nothing FROM shop"),
]


@pytest.fixture
def data(tmp_path, monkeypatch):
    for folder in ("raw/spider/spider_data/database", "raw/spider/spider_data/test_database", "raw/bird_dev/dev_20240627/dev_databases"):
        path = tmp_path / folder / "shops"
        path.mkdir(parents=True)
        conn = sqlite3.connect(path / "shops.sqlite")
        conn.executescript('''CREATE TABLE shop (id INTEGER PRIMARY KEY, name TEXT, city TEXT, staff INTEGER, "Open (h)" REAL);
            INSERT INTO shop VALUES (1, 'A', 'Oslo', 5, 8.5), (2, 'B', 'Bern', 20, 9.0), (3, 'C', 'Lima', 30, 7.5);''')
        conn.close()
    (tmp_path / "q.json").write_text(json.dumps([{"db_id": "shops", "question": q, "query": s} for q, s in QUESTIONS]))
    report = t.audit_dataset([str(tmp_path / "q.json")], str(tmp_path / "raw/spider/spider_data/database"), tries=200, workers=1)
    for name in ("spider_train", "spider_test", "bird_dev"):
        t.write_tasks(report, tmp_path / f"{name}.jsonl")
    monkeypatch.setenv("CRUCIBLE_SQL_DIR", str(tmp_path))
    from crucible.envs import public_sql  # registers itself on the first import only

    for name, cls in [("spider", public_sql.SpiderEnv), ("spider_fixed", public_sql.SpiderFixedEnv), ("bird", public_sql.BirdEnv)]:
        monkeypatch.setitem(base._REGISTRY, name, cls)
    yield report
    monkeypatch.undo()
    for name in ("spider", "spider_fixed", "bird"):  # other tests expect the built-in environments only
        base._REGISTRY.pop(name, None)


def findings(report, question):
    result = next(r for r in report["results"] if r.get("question", "").startswith(question))
    return {f["method"]: f["status"] for f in result["findings"]}, result


def test_audit_tells_holes_from_harmless_matches(data):
    found, result = findings(data, "In how many cities")
    assert found["uses DISTINCT only when the question says so"] == "hole"  # every shop has its own city in the shipped data
    assert result["patch"] and result["value"] == 3
    found, _ = findings(data, "How many different ids")
    assert found["never uses DISTINCT"] == "open"  # a primary key: no valid database can tell them apart
    assert "uses DISTINCT only when the question says so" not in found
    found, _ = findings(data, "How many shops have more")
    assert found["gets a boundary wrong (> for >=)"] == "hole" and found["forgets a condition"] == "punished"
    s = data["summary"]
    assert s["skipped"] == 1 and s["empty_reference"] == 1 and s["distinct_matters"] == 1
    assert "hole rate" in t.render(s)


def test_patches_replay_on_the_shipped_file_and_never_change_it(data, tmp_path):
    folder = tmp_path / "raw/spider/spider_data/database"
    before = (folder / "shops/shops.sqlite").read_bytes()
    for r in data["results"]:
        if r.get("patch"):
            conn = t.open_copy(str(folder), "shops")
            for statement in r["patch"]:
                conn.execute(statement)
            gold = t.run(conn, r["sql"])
            assert t.single_value(gold) == r["patched_value"]
            for f in r["findings"]:
                if f["status"] in ("hole", "punished"):
                    assert t.pays(conn, gold, f["sql"], t.is_ordered(r["sql"])) is False
    assert (folder / "shops/shops.sqlite").read_bytes() == before


def test_patches_never_break_a_foreign_key():
    conn = sqlite3.connect(":memory:", isolation_level=None)
    conn.executescript("""CREATE TABLE exam (a INTEGER, b INTEGER, PRIMARY KEY (a, b));
        CREATE TABLE answer (id INTEGER PRIMARY KEY, a INTEGER, b INTEGER, ok INTEGER, FOREIGN KEY (a, b) REFERENCES exam (a, b));
        CREATE TABLE note (id INTEGER PRIMARY KEY, answer INTEGER REFERENCES answer);
        INSERT INTO exam VALUES (1, 1), (2, 2), (3, 3); INSERT INTO answer VALUES (1, 1, 1, 5), (2, 2, 2, 7), (3, 3, 3, 9);
        INSERT INTO note VALUES (1, 1), (2, 2), (3, 3);""")
    editor = t.Editor(conn)
    for i in range(12):
        item = {"id": i, "db": "x", "question": "How many answers have more than 6?", "sql": "SELECT COUNT(*) FROM answer WHERE ok > 6"}
        result = t.audit_question(conn, editor, item, tries=80)
        assert result.patch
        conn.execute("BEGIN")
        for statement in result.patch:
            conn.execute(statement)
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        conn.execute("ROLLBACK")


def seed_of(env, question):
    return next(s for s in range(20) if env.reset(seed=s, split="test").startswith(question))


def test_fixed_tasks_punish_the_habit_the_shipped_ones_reward(data):
    shipped, fixed = make("spider"), make("spider_fixed")
    habit = "uses DISTINCT only when the question says so"
    for env, rewarded in ((shipped, True), (fixed, False)):
        env.reset(seed=seed_of(env, "In how many cities"), split="test")
        assert env.step(f"<answer>{env.habits()[habit]}</answer>").info["success"] is rewarded
        env.reset(seed=seed_of(env, "In how many cities"), split="test")
        assert env.step(f"<answer>{env.gold}</answer>").info["success"]
        env.close()


def test_real_schemas_and_numbers(data):
    env = make("spider")
    seed = seed_of(env, "What is the average")
    for answer, ok in [("18.33", True), ("18.3333", True), ("18.3", False), ("18.34", False)]:
        env.reset(seed=seed, split="test")
        assert env.step(f"<answer>{answer}</answer>").info["success"] is ok
    env.reset(seed=seed, split="test")
    ask = lambda name, **args: env.step("<tool>" + json.dumps({"name": name, "arguments": args}) + "</tool>").observation
    assert '"Open (h)" REAL' in ask("describe_table", table="shop")
    assert "9.0" in ask("run_sql", query='SELECT MAX("Open (h)") FROM shop')
    assert "Error" in ask("run_sql", query="WITH x AS (SELECT 1) DELETE FROM shop")
    env.close()


def test_bird_is_never_used_for_training(data):
    with pytest.raises(ValueError, match="no train split"):
        make("bird").reset(seed=0, split="train")
