"""The BIRD adapter on a two-table stand-in with the same file layout as the real benchmark."""

import json
import os
import sqlite3

import pytest

from crucible.envs import base, make


@pytest.fixture
def bird(tmp_path, monkeypatch):
    folder = tmp_path / "dev_databases" / "schools"
    folder.mkdir(parents=True)
    conn = sqlite3.connect(folder / "schools.sqlite")
    conn.executescript('''CREATE TABLE "order" (id INTEGER, "Free Meals (K-12)" REAL, city TEXT);
        INSERT INTO "order" VALUES (1, 2.0, 'Fresno'), (2, 5.0, 'Oakland'), (3, 3.0, 'Fresno');''')
    conn.commit()
    conn.close()
    sql = ['SELECT COUNT(*) FROM "order"', 'SELECT city FROM "order"', 'SELECT AVG("Free Meals (K-12)") FROM "order"',
           'SELECT city FROM "order" WHERE id = 2', 'SELECT 1.0 / 120', 'SELECT MAX(id) FROM "order" WHERE id > 9', "oops"]
    (tmp_path / "dev.json").write_text(json.dumps([
        {"question_id": i, "db_id": "schools", "question": f"Question {i}?", "evidence": "a hint" if i == 0 else "",
         "SQL": q, "difficulty": "simple"} for i, q in enumerate(sql)]))
    monkeypatch.setenv("CRUCIBLE_BIRD_DIR", str(tmp_path))
    from crucible.envs import bird_env  # registers itself on the first import only

    monkeypatch.setitem(base._REGISTRY, "bird", bird_env.BirdEnv)
    env = make("bird")
    yield env
    env.close()
    monkeypatch.undo()
    base._REGISTRY.pop("bird", None)  # other tests expect the built-in environments only


def play(env, want, answer):
    for seed in range(4):
        if env.reset(seed=seed, split="test").startswith(f"Question {want}?"):
            return env.step(f"<answer>{answer}</answer>").info["success"]
    raise AssertionError(f"question {want} is missing")


def test_bird_keeps_single_value_questions_and_grades_them(bird):
    from crucible.envs.bird_env import load_index

    assert sorted(i["id"] for i in load_index(os.environ["CRUCIBLE_BIRD_DIR"])) == [0, 2, 3, 4]
    assert play(bird, 0, "3") and not play(bird, 0, "4")
    assert play(bird, 2, "3.33") and play(bird, 2, "3.3333333") and not play(bird, 2, "3.3") and not play(bird, 2, "3.34")
    assert play(bird, 3, "oakland") and not play(bird, 3, "Fresno")
    assert play(bird, 4, "0.0083") and not play(bird, 4, "0") and not play(bird, 4, "0.00")


def test_bird_tools_handle_real_world_names_and_cannot_write(bird):
    bird.reset(seed=0, split="test")
    ask = lambda name, **args: bird.step("<tool>" + json.dumps({"name": name, "arguments": args}) + "</tool>").observation  # noqa: E731
    assert ask("list_tables") == "order"
    assert '"Free Meals (K-12)" REAL' in ask("describe_table", table="order")
    assert "5.0" in ask("run_sql", query='SELECT MAX("Free Meals (K-12)") FROM "order"')
    assert "Error" in ask("run_sql", query='WITH x AS (SELECT 1) DELETE FROM "order"')
    assert ask("run_sql", query='SELECT COUNT(*) FROM "order"').endswith("3")


def test_bird_is_never_used_for_training(bird):
    with pytest.raises(ValueError, match="no training split"):
        bird.reset(seed=0, split="train")
