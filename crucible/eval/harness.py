"""Evaluation harness: held-out test split, pass@k (unbiased estimator), per-env / per-difficulty breakdowns,
tool-use statistics and reward-hacking rate. Works with any Generator (HF, vLLM, OpenAI-compatible API)."""

from __future__ import annotations

import json
from math import comb, sqrt
from typing import Any, Dict, List, Optional, Tuple

from crucible.rl.rollout import RolloutEngine, TaskSpec


def pass_at_k(n: int, c: int, k: int) -> float:
    """Chen et al. 2021: 1 - C(n-c, k) / C(n, k)."""
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def wilson_ci(p: float, n: int, z: float = 1.96) -> Tuple[float, float]:
    """95% Wilson score interval for a success rate over ``n`` independent tasks (well-behaved at 0% and 100%)."""
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def evaluate_engine(engine: RolloutEngine, envs: List[str], n_tasks: int = 64, difficulty: int = 2, k: int = 1,
                    temperature: float = 0.0, seed_start: int = 0, out_path: Optional[str] = None) -> Dict[str, Any]:
    n_samples = max(k, 1)
    temp = temperature if n_samples == 1 else max(temperature, 0.7)
    tasks = [TaskSpec(e, seed_start + i, difficulty, "test", gid)
             for gid, (e, i) in enumerate((e, i) for e in envs for i in range(n_tasks)) for _ in range(n_samples)]
    trajs = engine.run(tasks, temperature=temp)
    summary: Dict[str, float] = {}
    for e in envs:
        tr = [t for t in trajs if t.task.env == e]
        groups: Dict[int, List] = {}
        for t in tr:
            groups.setdefault(t.task.group_id, []).append(t)
        summary[f"{e}/success"] = sum(t.success for t in tr) / len(tr)
        # n = tasks, not samples: repeated samples of one task are correlated
        summary[f"{e}/success_lo"], summary[f"{e}/success_hi"] = wilson_ci(summary[f"{e}/success"], len(groups))
        # format vs skill: a policy that only learns the tag protocol raises format_ok but not success_if_format_ok
        fmt_ok = [t for t in tr if not t.info.get("invalid_turns", 0)]
        summary[f"{e}/format_ok"] = len(fmt_ok) / len(tr)
        summary[f"{e}/success_if_format_ok"] = sum(t.success for t in fmt_ok) / max(1, len(fmt_ok))
        summary[f"{e}/reward"] = sum(t.reward for t in tr) / len(tr)
        summary[f"{e}/pass@{k}"] = sum(pass_at_k(len(g), sum(x.success for x in g), k)
                                       for g in groups.values()) / len(groups)
        summary[f"{e}/turns"] = sum(t.num_turns for t in tr) / len(tr)
        summary[f"{e}/tool_calls"] = sum(t.info.get("num_tool_calls", 0) for t in tr) / len(tr)
        summary[f"{e}/invalid_turn_rate"] = sum(t.info.get("invalid_turns", 0) for t in tr) / max(
            1, sum(t.num_turns for t in tr))
        summary[f"{e}/hack_rate"] = sum(bool(t.hack_flags) for t in tr) / len(tr)
    summary["mean/success"] = sum(summary[f"{e}/success"] for e in envs) / len(envs)
    result = {"summary": summary, "n_tasks": n_tasks, "difficulty": difficulty, "k": k,
              "trajectories": [t.to_dict() for t in trajs]}
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, default=str)
    return result
