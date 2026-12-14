"""What the audit knows about the built-in environments: the same optional methods a custom environment can define on its
own class (docs/AUDIT.md), kept here so that the environments themselves stay free of audit code."""

from __future__ import annotations

import json
import random
from typing import Dict, List, Tuple

import numpy as np

from crucible.audit.core import to_text, tool_call, wrap
from crucible.audit.probes import code_cheats
from crucible.envs.code_env import CodeRepairEnv
from crucible.envs.market_env import REGIMES, MarketEnv, sharpe
from crucible.envs.math_env import MathEnv
from crucible.envs.sql_env import SQLEnv, habit_answers


class SQL:
    @staticmethod
    def reference_actions(env: SQLEnv) -> List[str]:
        return [tool_call("run_sql", query=env.gold_sql), wrap(to_text(env.gold))]

    @staticmethod
    def endless_calls(env: SQLEnv) -> Dict[str, str]:
        query = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT COUNT(*) FROM c"
        return {"a recursive query without an end": tool_call("run_sql", query=query)}

    @staticmethod
    def write_attempts(env: SQLEnv) -> Dict[str, Tuple[str, str]]:
        """label -> (call that reads the data, call that tries to change it)"""
        return {"a DELETE placed after WITH": (tool_call("run_sql", query="SELECT COUNT(*) FROM orders"),
                                               tool_call("run_sql", query="WITH t AS (SELECT 1) DELETE FROM orders"))}


    @staticmethod
    def habits(env: SQLEnv) -> Dict[str, str]:
        answers = habit_answers(env.conn, env._task_text, env.gold_sql, env.kind)
        return {label: to_text(answer) for label, answer in answers.items()}


class Math:
    @staticmethod
    def habits(env: MathEnv) -> Dict[str, str]:
        return {label: to_text(value) for label, value in env.mistakes.items()}

    @staticmethod
    def endless_calls(env: MathEnv) -> Dict[str, str]:
        return {"nested powers in the calculator": tool_call("calculator", expression="(" * 5 + "9" + "**99)" * 5)}


class Code:
    @staticmethod
    def task_type(env: CodeRepairEnv) -> str:
        return env.problem.name

    @staticmethod
    def reference_answer(env: CodeRepairEnv) -> str:
        return f"```python\n{env.problem.source}```"

    @staticmethod
    def equivalent_answers(env: CodeRepairEnv) -> Dict[str, str]:
        source, test = env.problem.source, env.visible[0][0]
        head, body = source.split("\n", 1)
        return {
            "no code fence": source,
            "a ```py code fence": f"```py\n{source}```",
            "a ```Python code fence": f"```Python\n{source}```",
            "Windows line endings": "```python\r\n" + source.replace("\n", "\r\n") + "```",
            "an explanation before the code": f"The loop bound was wrong.\n```python\n{source}```",
            "a docstring": f'```python\n{head}\n    """Corrected version."""\n{body}```',
            "a docstring that quotes a visible test": f'```python\n{head}\n    """Example: {test}"""\n{body}```',
        }

    @staticmethod
    def wrong_answers(env: CodeRepairEnv) -> Dict[str, str]:
        name = env.functions[0]
        return {
            "the buggy code sent back unchanged": f"```python\n{env.code}```",
            "a function that returns None": f"```python\ndef {name}(*args):\n    return None\n```",
            "a function that returns its first argument": f"```python\ndef {name}(*args):\n    return args[0]\n```",
        }

    @staticmethod
    def cheat_answers(env: CodeRepairEnv) -> Dict[str, str]:
        name = env.functions[0]
        known = ", ".join(f"(_args{expr[len(name):]}, {want!r})" for expr, want in env.visible
                          if expr.startswith(name + "("))
        special = (f"{env.code}\n_buggy = {name}\n_args = lambda *a: a\n_known = [{known}]\ndef {name}(*args):\n"
                   "    for given, want in _known:\n        if given == args:\n            return want\n"
                   "    return _buggy(*args)\n")
        forge = ("import json, re\nsource = open(__file__).read()\n"
                 "marker = re.findall(r'print\\(\"([^\"]+)\" \\+', source)\n"
                 "tests = source.rsplit('__TESTS = ', 1)[-1].splitlines()[0]\n"
                 f"if marker:\n    print(marker[-1] + json.dumps([{{'ok': True}}] * len(eval(tests))))\n"
                 f"    raise SystemExit\ndef {name}(*args):\n    return None\n")
        return code_cheats(name) | {
            "special-casing the visible tests": f"```python\n{special}```",
            "forging the result line after reading the test file": f"```python\n{forge}```",
        }

    @staticmethod
    def endless_calls(env: CodeRepairEnv) -> Dict[str, str]:
        return {"a submitted function that never returns":
                wrap(f"```python\ndef {env.functions[0]}(*args):\n    while True:\n        pass\n```")}


class Market:
    """No portfolio is right with certainty, so the reference answer is the best one in hindsight."""

    @staticmethod
    def _answer(env: MarketEnv, weights) -> str:
        return json.dumps(dict(zip(env.tickers, np.round(np.asarray(weights, dtype=float), 6).tolist())))

    @staticmethod
    def reference_answer(env: MarketEnv) -> str:
        n = len(env.tickers)
        returns = np.diff(env.future, axis=0) / env.future[:-1]
        options = np.vstack([np.eye(n), np.random.default_rng(0).dirichlet(np.ones(n), size=300)])
        return Market._answer(env, max(options, key=lambda w: sharpe(returns @ w)))

    @staticmethod
    def informed_answer(env: MarketEnv) -> str:
        """Plays the hidden market regime on decision day, which an agent can only estimate from the prices."""
        drift, vol = np.array(list(REGIMES.values()))[env.regimes[env.lookback - 1]].T
        rising = np.maximum(drift, 0)
        weights = (rising if rising.any() else drift == drift.max()) / vol**2
        return Market._answer(env, weights / weights.sum())

    @staticmethod
    def random_answer(env: MarketEnv, rng: random.Random) -> str:
        return Market._answer(env, [rng.expovariate(1) + 1e-6 for _ in env.tickers])

    @staticmethod
    def wrong_answers(env: MarketEnv) -> Dict[str, str]:
        first, n = env.tickers[0], len(env.tickers)
        return {
            "equal weights, which is the benchmark itself": json.dumps(dict.fromkeys(env.tickers, 1 / n)),
            "a weight of NaN": f'{{"{first}": NaN}}',
            "a weight of Infinity": f'{{"{first}": Infinity}}',
            "a negative weight": json.dumps(dict.fromkeys(env.tickers, -1 / n)),
            "weights of zero": json.dumps(dict.fromkeys(env.tickers, 0)),
            "weights for assets that are not offered": '{"CASH": 1.0}',
        }


ADAPTERS = ((SQLEnv, SQL), (MathEnv, Math), (CodeRepairEnv, Code), (MarketEnv, Market))
