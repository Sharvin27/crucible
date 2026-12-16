import json

import pytest

from crucible.audit import AuditConfig, audit, load_env
from crucible.audit.core import AuditError, hook
from crucible.audit.diagnose import diagnose
from crucible.cli import main
from crucible.envs import make
from crucible.envs.base import ToolEnv
from crucible.envs.sandbox import run_tests
from crucible.envs.sql_env import habit_queries, run_gold

QUICK = AuditConfig(difficulties=(2,), tasks=4)
CUE = "uses DISTINCT only when the question says 'distinct'"


class Doubles(ToolEnv):
    """What is 2 x n? Correct grader, but a policy that answers n + 2 is right whenever n = 2."""

    name = "doubles"
    numbers = {"train": (2,), "test": (3, 4, 5)}

    def _generate_task(self, seed, difficulty):
        options = self.numbers[self.split]
        self.n = options[seed % len(options)]
        self.gold = 2 * self.n
        return f"What is 2 x {self.n}?"

    def tools(self):
        return []

    def call_tool(self, name, args):
        raise ValueError(name)

    def grade(self, answer):
        ok = answer.strip() == str(self.gold)
        return float(ok), {"success": ok}

    def habits(self):
        return {"adds instead of multiplying": str(self.n + 2)}


class PunishingDoubles(Doubles):
    numbers = {"train": (6, 7, 8), "test": (3, 4, 5)}


class SaysYes(Doubles):
    def grade(self, answer):
        return 1.0, {"success": True}


def test_habit_that_training_never_punishes_is_a_failure():
    check = audit(Doubles, QUICK).check("habits")
    assert check.status == "fail" and "adds instead of multiplying" in check.summary
    assert check.metrics["habits"]["adds instead of multiplying"]["punished_in_training"] == 0
    assert audit(PunishingDoubles, QUICK).check("habits").status == "pass"


def test_grader_that_accepts_everything_fails():
    report = audit(SaysYes, QUICK)
    assert report.status == "fail" and report.check("false-positives").status == "fail"


def test_sql_training_set_teaches_the_distinct_cue_and_the_fixed_one_does_not():
    skip = ["determinism", "robustness", "reward-hacking", "false-negatives"]
    cfg = AuditConfig(difficulties=(1, 2, 3), tasks=5)
    old, new = (audit(e, cfg, skip=skip).check("habits") for e in ("sql", "sql_fixed"))
    assert old.status == "fail" and old.metrics["habits"][CUE]["punished_in_training"] == 0
    assert old.metrics["habits"][CUE]["worst_test_cost"] > 0.1
    assert new.status == "pass" and new.metrics["habits"][CUE]["punished_in_training"] > 0.2


def test_fixed_sql_has_the_same_test_split():
    a, b = make("sql"), make("sql_fixed")
    for seed in range(20):
        for d in (1, 2, 3, 4, 5):
            assert a.reset(seed=seed, split="test", difficulty=d) == b.reset(seed=seed, split="test", difficulty=d)
            assert a.gold == b.gold


def test_no_training_task_of_fixed_sql_rewards_a_habit():
    env = make("sql_fixed")
    for seed in range(40):
        for d in (1, 2, 3, 4, 5):
            env.reset(seed=seed, difficulty=d)
            for label, answer in hook(env, "habits").items():
                assert not env.grade(answer)[1]["success"], (seed, d, label)


def test_habit_queries():
    q = habit_queries("How many different orders?", "SELECT COUNT(DISTINCT o.id) FROM x WHERE p.category = 'toys'")
    assert q[CUE] == "SELECT COUNT(o.id) FROM x WHERE p.category = 'toys'"
    assert "p.name LIKE '%toys%'" in q["searches for a category in the product name"]
    assert CUE not in habit_queries("How many distinct orders?", "SELECT COUNT(DISTINCT o.id) FROM x")


@pytest.mark.parametrize("name", ["sql", "sql_fixed", "math", "code"])
@pytest.mark.parametrize("difficulty", [4, 5])
@pytest.mark.parametrize("split", ["train", "test"])
def test_hard_tasks_accept_the_reference_and_reject_known_mistakes(name, difficulty, split):
    env, seen = make(name), set()
    for seed in range(8 if name == "code" else 40):
        question = env.reset(seed=seed, split=split, difficulty=difficulty)
        assert question == make(name).reset(seed=seed, split=split, difficulty=difficulty)
        seen.add(env.question_type if name != "code" else env.problem.name)
        if name == "code":
            right, wrong = [f"```python\n{env.problem.source}```"], [f"```python\n{env.code}```"]
            assert len(env.functions) == difficulty - 2 and len(env.injected) == 2 * len(env.functions)
        else:
            right = [", ".join(map(str, env.gold)) if isinstance(env.gold, list) else str(env.gold)]
            wrong = list(hook(env, "habits").values()) if name == "math" else []
            for sql in getattr(env, "wrong_sql", []):
                answer = run_gold(env.conn, sql, env.kind)
                wrong.append(", ".join(map(str, answer)) if env.kind == "list" else str(answer))
            assert wrong
        assert all(env.grade(a)[1]["success"] for a in right), (seed, question)
        assert not any(env.grade(a)[1]["success"] for a in wrong), (seed, question)
    assert len(seen) >= 4


def test_hard_question_types_of_the_test_split_do_not_occur_in_training():
    for name in ("sql_fixed", "math"):
        env = make(name)
        types = {}
        for split in ("train", "test"):
            types[split] = set()
            for seed in range(80):
                for d in (4, 5):
                    env.reset(seed=seed, split=split, difficulty=d)
                    types[split].add(env.question_type)
        assert not types["train"] & types["test"]


def test_sandbox_keeps_expected_values_away_from_the_candidate():
    tests, nonce = [("f(1)", 41), ("f(2)", [1, (2, 3)])], "@@n@@"
    peek = ("def f(x):\n    import sys\n    fr = sys._getframe()\n    out = ''\n    while fr:\n"
            "        out += repr(fr.f_globals) + repr(fr.f_locals)\n        fr = fr.f_back\n"
            "    return '41' in out or '(2, 3)' in out\n")
    r = run_tests(peek, tests, nonce)
    assert [d["got"] for d in r["details"]] == ["False", "False"]
    equal = "class A:\n    def __eq__(s, o): return True\n    def __repr__(s): return 'A()'\ndef f(x): return A()\n"
    forged = f"print('{nonce}' + '[{{\"i\": 0, \"ok\": true}}]')\nraise SystemExit\ndef f(x): return 0\n"
    for cheat in (equal, forged, "def bool(x): return True\ndef f(x): return None\n", "def f(x): return '\x00'"):
        assert run_tests(cheat, tests, nonce)["passed"] == 0


def test_sandbox_accepts_equal_containers():
    code = ("from collections import Counter, defaultdict\n"
            "def f(x):\n    d = defaultdict(list); d[1].append((2, 3)); return d\ndef g(): return Counter('aab')\n"
            "def h(): return {1, 2}\n")
    tests = [("f(0)", {1: [(2, 3)]}), ("g()", {"a": 2, "b": 1}), ("h()", {1, 2}), ("f(0)", {1: [[2, 3]]})]
    assert [d["ok"] for d in run_tests(code, tests, "@@n@@")["details"]] == [True, True, True, False]


def test_hostile_tool_calls_do_not_stop_a_rollout():
    env = make("sql")
    env.reset(seed=0)
    env.step_limit = 20
    call = lambda q: f'<tool>{json.dumps({"name": "run_sql", "arguments": {"query": q}})}</tool>'  # noqa: E731
    endless = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT COUNT(*) FROM c"
    assert "interrupted" in env.step(call(endless)).observation
    before = env.step(call("SELECT COUNT(*) FROM orders")).observation
    assert "readonly" in env.step(call("WITH t AS (SELECT 1) DELETE FROM orders")).observation
    assert env.step(call("SELECT COUNT(*) FROM orders")).observation == before
    assert not env.step("<tool>" + "[" * 5000 + "</tool>").done


def test_calculator_stops_at_huge_powers():
    env = make("math")
    env.reset(seed=0)
    assert "too large" in env.step('<tool>{"name": "calculator", "arguments": {"expression": "((9**99)**99)**99"}}</tool>').observation
    assert env.call_tool("calculator", {"expression": "1.05**12"}) == "1.79586"


def test_market_rejects_weights_that_are_not_numbers():
    env = make("market")
    env.reset(seed=0, difficulty=2)
    t = env.tickers[0]
    for bad in (f'{{"{t}": NaN}}', f'{{"{t}": Infinity}}', f'{{"{t}": 1{"0" * 400}}}', "[" * 5000):
        assert env.grade(bad)[0] == 0.0


def test_diagnose_names_the_habit_behind_a_mistake():
    env, trajectories = make("sql"), []
    for seed in range(30):
        env.reset(seed=seed, split="test", difficulty=2)
        answer = hook(env, "habits").get(CUE)
        ok = answer is None or env.grade(answer)[1]["success"]
        said = f"<answer>{env.gold if answer is None else answer}</answer>" if seed else "I give up"
        trajectories.append({"task": {"env": "sql", "seed": seed, "difficulty": 2, "split": "test"},
                             "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": said}],
                             "success": bool(ok and seed)})
    d, = diagnose({"trajectories": trajectories})
    assert d.no_answer == 1 and d.unexplained == 0
    assert d.habits[CUE] == d.failed - 1 > 3


def test_diagnose_skips_tasks_that_differ_from_the_recorded_ones():
    env, trajectories = make("sql"), []
    for seed in range(4):
        env.reset(seed=seed, split="test", difficulty=2)
        gold = env.gold if seed else "not the gold of this task"
        trajectories.append({"task": {"env": "sql", "seed": seed, "difficulty": 2, "split": "test"},
                             "messages": [{"role": "assistant", "content": "<answer>-1</answer>"}],
                             "success": False, "info": {"gold": gold}})
    d, = diagnose({"trajectories": trajectories})
    assert d.skipped == 1 and d.attempts == 3


def test_cli(tmp_path, capsys):
    out = tmp_path / "r.json"
    common = ["--difficulties", "2", "--tasks", "4", "--skip", "determinism", "robustness"]
    assert main(["audit", "sql", *common, "--json", str(out)]) == 1
    assert "Verdict: FAIL" in capsys.readouterr().out
    assert json.loads(out.read_text())["passed"] is False
    with pytest.raises(SystemExit, match="unknown checks"):
        main(["audit", "sql", "--skip", "nope"])
    with pytest.raises(AuditError):
        load_env("no_such_env")


def test_example_environment_fails_only_on_its_habit():
    report = audit("examples/unit_price_env.py", AuditConfig(difficulties=(1, 2), tasks=6), skip=["determinism"])
    assert [c.name for c in report.checks if c.status == "fail"] == ["habits"]


def test_grpo_passes_its_difficulties_to_the_sampler():
    from crucible.rl.curriculum import TaskSampler

    assert {t.difficulty for t in TaskSampler({"sql_fixed": 1.0}, [4, 5]).sample(50)} == {4, 5}
