"""Reference baselines so PPO/GRPO numbers have context.

1. Trading env: always-flat / always-long / always-short / random / momentum-sign heuristic, on the same eval seeds
   that `crucible train-ppo --env trading` uses for its greedy eval.
2. Oracle SQL agent (executes the gold query) -> logged as run "oracle-sql-demo" to exercise the trajectory viewer
   and the env-server path. It is an upper-bound reference, NOT a trained model.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np  # noqa: E402

from crucible.envs.classic import make_classic  # noqa: E402
from crucible.rl.rollout import TaskSpec, Trajectory  # noqa: E402


def trading_baselines(episodes: int = 10, seed: int = 10_000):
    env = make_classic("trading", seed=999)
    rng = np.random.default_rng(0)
    policies = {
        "flat": lambda o: 1,
        "long": lambda o: 2,
        "short": lambda o: 0,
        "random": lambda o: int(rng.integers(0, 3)),
        "momentum(sign of 10d return)": lambda o: 2 if o[:10].sum() > 0 else 0,
    }
    out = {}
    for name, pi in policies.items():
        rets = []
        for ep in range(episodes):
            o, done, R = env.reset(seed=seed + ep), False, 0.0
            while not done:
                o, r, done, _ = env.step(pi(o))
                R += r
            rets.append(R)
        out[name] = round(float(np.mean(rets)), 2)
    return out


def oracle_sql_demo(n: int = 12):
    from crucible.envs import make
    from crucible.tracking import Tracker

    tr = Tracker("oracle-sql-demo", {"note": "oracle agent using gold SQL; reference only"}, kind="oracle")
    trajs, succ = [], 0
    for seed in range(n):
        env = make("sql")
        d = 1 + seed % 3
        task = env.reset(seed=seed, split="test", difficulty=d)
        msgs = [{"role": "system", "content": env.system_prompt()}, {"role": "user", "content": task}]
        actions = ['<tool>{"name": "list_tables", "arguments": {}}</tool>',
                   '<tool>' + json.dumps({"name": "run_sql", "arguments": {"query": env.gold_sql}}) + '</tool>']
        gold = ", ".join(map(str, env.gold)) if env.kind == "list" else str(env.gold)
        actions.append(f"<answer>{gold}</answer>")
        t = Trajectory(task=TaskSpec("sql", seed, d, "test"), messages=msgs, prompt_ids=[])
        for a in actions:
            res = env.step(a)
            msgs.append({"role": "assistant", "content": a})
            t.num_turns += 1
            if res.done:
                t.reward, t.success, t.info = res.reward, res.info["success"], res.info
            else:
                msgs.append({"role": "user", "content": "Observation:\n" + res.observation})
        succ += t.success
        trajs.append(t.to_dict())
    tr.log({"eval/sql/success": succ / n}, 0)
    tr.log_trajectories(trajs, 0)
    tr.finish()
    return succ / n


if __name__ == "__main__":
    print("trading baselines (mean episode return, 10 eval seeds):", json.dumps(trading_baselines(), indent=2))
    print("oracle SQL success:", oracle_sql_demo())
