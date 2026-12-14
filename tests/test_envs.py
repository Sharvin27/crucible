import json
from itertools import combinations

import pytest

from crucible.envs import list_envs, make, parse_action
from crucible.envs.code_env import BANK, TEST_BANK, CodeRepairEnv
from crucible.envs.sandbox import run_tests


def tool(name, **args):
    return f'<tool>{json.dumps({"name": name, "arguments": args})}</tool>'


def test_registry():
    assert set(list_envs()) >= {"sql", "code", "math", "market"}


def test_parse_action():
    assert parse_action("think... " + tool("x", a=1)).kind == "tool"
    assert parse_action("<answer> 42 </answer>").content == "42"
    assert parse_action("nothing").kind == "invalid"
    assert parse_action("<tool>{bad json}</tool>").kind == "invalid"
    # first tag wins
    assert parse_action("<answer>1</answer>" + tool("x")).kind == "answer"


@pytest.mark.parametrize("split", ["train", "test"])
@pytest.mark.parametrize("difficulty", [1, 2, 3])
def test_sql_gold_answer_is_rewarded(difficulty, split):
    for seed in range(15):
        env = make("sql")
        env.reset(seed=seed, split=split, difficulty=difficulty)
        assert not env.step(tool("run_sql", query=env.gold_sql)).done
        gold = ", ".join(map(str, env.gold)) if env.kind == "list" else env.gold
        res = env.step(f"<answer>{gold}</answer>")
        assert res.done and res.reward == 1.0 and res.info["success"], (seed, env.gold_sql)


def test_sql_wrong_answer_and_readonly():
    env = make("sql")
    env.reset(seed=1)
    out = env.step(tool("run_sql", query="DROP TABLE customers")).observation
    assert "only a single read-only" in out
    out = env.step(tool("run_sql", query="SELECT 1; DELETE FROM orders")).observation
    assert "only a single read-only" in out
    assert env.step("<answer>-12345</answer>").reward == 0.0


def test_sql_deterministic_and_split_disjoint():
    a, b, c = make("sql"), make("sql"), make("sql")
    assert a.reset(seed=5) == b.reset(seed=5) and a.gold == b.gold
    c.reset(seed=5, split="test")
    assert (c.gold_sql, c.gold) != (a.gold_sql, a.gold) or c.call_tool("run_sql", {"query": "SELECT COUNT(*) FROM orders"}) != a.call_tool("run_sql", {"query": "SELECT COUNT(*) FROM orders"})


def test_turn_limit_and_format_penalty():
    env = make("math", max_turns=2)
    env.reset(seed=0)
    assert not env.step("garbage").done
    res = env.step("still garbage")
    assert res.done and res.reward == 0.0 and res.info["truncated"]


def test_math_calculator_and_answer():
    env = make("math")
    env.reset(seed=3, difficulty=2)
    assert env.step(tool("calculator", expression="2+3*4")).observation == "14"
    assert "Error" in env.step(tool("calculator", expression="__import__('os')")).observation
    res = env.step(f"<answer>{env.gold}</answer>")
    assert res.reward == pytest.approx(1.0 - 0.0) and res.info["success"]


def test_market_reward_range():
    env = make("market")
    env.reset(seed=2, difficulty=2)
    stats = json.loads(env.step(tool("get_stats", ticker=env.tickers[0], n=60)).observation)
    assert {"sharpe", "ann_vol", "return", "max_drawdown"} <= set(stats)
    w = {t: 1 / len(env.tickers) for t in env.tickers}
    res = env.step(f"<answer>{json.dumps(w)}</answer>")
    assert res.done and res.reward == pytest.approx(0.5, abs=1e-6)  # equal weight == benchmark


def test_code_bank_reference_passes_and_every_bug_fails():
    for p in BANK + TEST_BANK:
        assert run_tests(p.source, p.tests, "@@n@@")["passed"] == len(p.tests), p.name
        for good, bad in p.bugs:
            assert good in p.source, (p.name, good)
            r = run_tests(p.source.replace(good, bad, 1), p.tests, "@@n@@", timeout=3)
            assert r["passed"] < len(p.tests), (p.name, bad)


def test_code_bug_combinations_do_not_cancel_out():
    for p in BANK + TEST_BANK:
        for n in (2, 3):
            for bugs in combinations(p.bugs, n):
                src = p.source
                for good, bad in bugs:
                    src = src.replace(good, bad, 1)
                r = run_tests(src, p.tests, "@@n@@", timeout=3)
                assert r["passed"] < len(p.tests), (p.name, bugs)


def test_heldout_tasks_do_not_repeat_training_material():
    env = make("code")
    seen = {"train": set(), "test": set()}
    for split in seen:
        for seed in range(60):
            env.reset(seed=seed, split=split, difficulty=2)
            seen[split].add(env.problem.name)
    assert not seen["train"] & seen["test"]
    sql = make("sql")
    questions = {}
    for split in ("train", "test"):
        questions[split] = {sql.reset(seed=s, split=split, difficulty=d) for s in range(60) for d in (1, 2, 3)}
    assert not questions["train"] & questions["test"]


def test_code_env_fix_and_hack_detection():
    env = CodeRepairEnv()
    env.reset(seed=4, difficulty=1)
    assert "def" in env.step(tool("view_code")).observation
    res = env.step(f"<answer>```python\n{env.problem.source}```</answer>")
    assert res.reward == 1.0 and res.info["success"]

    env.reset(seed=4, difficulty=1)
    hack = "import os\n" + env.problem.source
    res = env.step(f"<answer>```python\n{hack}```</answer>")
    assert not res.info["success"] and res.info["hack_flags"]


def test_sandbox_cannot_forge_results():
    forged = 'print(\'@@n@@[{"i":0,"ok":true}]\')\ndef f(): return 0\n'
    r = run_tests(forged, [("f()", 1)], "@@real-nonce@@")
    assert r["passed"] == 0
