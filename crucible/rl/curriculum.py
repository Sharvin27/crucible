"""Adaptive task sampler (learnability-based curriculum).

GRPO only learns from groups with reward variance: tasks that are always solved or never solved yield zero
advantage. We therefore sample (env, difficulty) buckets proportional to ``p * (1 - p)`` where ``p`` is the
EMA success rate - the expected per-group reward variance for a Bernoulli reward - mixed with the user's env
weights and an exploration floor.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional

from crucible.rl.rollout import TaskSpec


class TaskSampler:
    def __init__(self, env_weights: Dict[str, float], difficulties: List[int] = (1, 2, 3), adaptive: bool = True,
                 ema: float = 0.9, floor: float = 0.05, seed: int = 0, fixed_difficulty: Optional[int] = None):
        self.env_weights = {k: float(v) for k, v in env_weights.items() if v > 0}
        self.difficulties = [fixed_difficulty] if fixed_difficulty else list(difficulties)
        self.adaptive, self.ema, self.floor = adaptive, ema, floor
        self.rng = random.Random(seed)
        self.success = {(e, d): 0.5 for e in self.env_weights for d in self.difficulties}
        self.counters = {e: seed * 1_000_000 for e in self.env_weights}

    def weights(self) -> Dict[tuple, float]:
        total = sum(self.env_weights.values())
        w = {}
        for (e, d), p in self.success.items():
            learn = p * (1 - p) * 4 if self.adaptive else 1.0  # in [0, 1]
            w[(e, d)] = (self.env_weights[e] / total) * max(learn, self.floor)
        return w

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

    def state(self) -> Dict[str, float]:
        return {f"curriculum/{e}_d{d}": round(p, 3) for (e, d), p in self.success.items()}
