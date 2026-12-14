"""Adaptive task sampler (learnability-based curriculum).

GRPO only learns from groups with reward variance: tasks that are always solved or never solved yield zero
advantage. We therefore sample (env, difficulty) buckets proportional to ``p * (1 - p)`` where ``p`` is the
EMA success rate - the expected per-group reward variance for a Bernoulli reward - mixed with the user's env
weights and an exploration floor.

``p * (1 - p)`` cannot tell a half-learned task from a coin flip: an env with a noisy outcome (market) stays near p = 0.5
for ever and would take over the batch once the others are solved. ``max_boost`` limits that.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional

from crucible.rl.rollout import TaskSpec


class TaskSampler:
    def __init__(self, env_weights: Dict[str, float], difficulties: List[int] = (1, 2, 3), adaptive: bool = True,
                 ema: float = 0.9, floor: float = 0.05, seed: int = 0, fixed_difficulty: Optional[int] = None,
                 max_boost: float = 2.0):
        self.env_weights = {k: float(v) for k, v in env_weights.items() if v > 0}
        self.difficulties = [fixed_difficulty] if fixed_difficulty else list(difficulties)
        self.adaptive, self.ema, self.floor = adaptive, ema, floor
        self.max_boost = max_boost  # an env gets at most this multiple of its configured share of tasks
        self.rng = random.Random(seed)
        self.success = {(e, d): 0.5 for e in self.env_weights for d in self.difficulties}
        self.counters = {e: seed * 1_000_000 for e in self.env_weights}

    def weights(self) -> Dict[tuple, float]:
        total = sum(self.env_weights.values())
        w = {}
        for (e, d), p in self.success.items():
            learn = p * (1 - p) * 4 if self.adaptive else 1.0  # in [0, 1]
            w[(e, d)] = (self.env_weights[e] / total) * max(learn, self.floor)
        return self._cap(w, {e: v / total for e, v in self.env_weights.items()})

    def _cap(self, w: Dict[tuple, float], base: Dict[str, float]) -> Dict[tuple, float]:
        """Scale down envs above ``max_boost`` x their configured share; the rest keep their relative weights."""
        capped: Dict[str, float] = {}
        while True:
            free = {e: sum(v for (k, _), v in w.items() if k == e) for e in base if e not in capped}
            left = 1.0 - sum(capped.values())
            over = {e: self.max_boost * base[e] for e, v in free.items()
                    if v / sum(free.values()) * left > self.max_boost * base[e] + 1e-12}
            if not over or len(over) == len(free):
                break
            capped.update(over)
        share = {**capped, **{e: v / sum(free.values()) * left for e, v in free.items()}}
        env_sum = {e: sum(v for (k, _), v in w.items() if k == e) for e in base}
        return {(e, d): v / env_sum[e] * share[e] for (e, d), v in w.items()}

    def sample(self, n: int) -> List[TaskSpec]:
        w = self.weights()
        keys = list(w)
        picks = self.rng.choices(keys, weights=[w[k] for k in keys], k=n)
        out = []
        for e, d in picks:
            self.counters[e] += 1
            out.append(TaskSpec(env=e, seed=self.counters[e], difficulty=d))
        return out

    def update(self, env: str, difficulty: int, success_rate: float) -> None:
        key = (env, difficulty)
        if key in self.success:
            self.success[key] = self.ema * self.success[key] + (1 - self.ema) * success_rate

    def state_dict(self) -> Dict[str, Any]:
        return {"success": dict(self.success), "counters": dict(self.counters), "rng": self.rng.getstate()}

    def load_state_dict(self, st: Dict[str, Any]) -> None:
        self.success.update(st["success"])
        self.counters.update(st["counters"])
        self.rng.setstate(st["rng"])

    def state(self) -> Dict[str, float]:
        return {f"curriculum/{e}_d{d}": round(p, 3) for (e, d), p in self.success.items()}
