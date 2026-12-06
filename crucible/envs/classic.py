"""Dependency-free classic-control envs (numeric obs, discrete actions) for the from-scratch PPO."""

from __future__ import annotations

import math

import numpy as np


class CartPole:
    """CartPole-v1 dynamics (Barto, Sutton & Anderson 1983), max 500 steps."""

    obs_dim, n_actions = 4, 2

    def __init__(self, seed: int = 0, max_steps: int = 500):
        self.rng = np.random.default_rng(seed)
        self.max_steps = max_steps
        self.g, self.mc, self.mp, self.l, self.f, self.tau = 9.8, 1.0, 0.1, 0.5, 10.0, 0.02

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.s = self.rng.uniform(-0.05, 0.05, size=4)
        self.t = 0
        return self.s.astype(np.float32)

    def step(self, action: int):
        x, xd, th, thd = self.s
        force = self.f if action == 1 else -self.f
        ct, st = math.cos(th), math.sin(th)
        total = self.mc + self.mp
        temp = (force + self.mp * self.l * thd**2 * st) / total
        tha = (self.g * st - ct * temp) / (self.l * (4.0 / 3.0 - self.mp * ct**2 / total))
        xa = temp - self.mp * self.l * tha * ct / total
        x, xd = x + self.tau * xd, xd + self.tau * xa
        th, thd = th + self.tau * thd, thd + self.tau * tha
        self.s = np.array([x, xd, th, thd])
        self.t += 1
        failed = abs(x) > 2.4 or abs(th) > 12 * 2 * math.pi / 360
        done = failed or self.t >= self.max_steps
        return self.s.astype(np.float32), 1.0, done, {"truncated": not failed and done}


def make_classic(name: str, seed: int = 0):
    from crucible.envs.market_env import TradingGymEnv

    if name == "cartpole":
        return CartPole(seed=seed)
    if name == "trading":
        return TradingGymEnv(seed=seed)
    raise KeyError(name)
