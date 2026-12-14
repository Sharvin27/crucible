"""Market environments (financial agents - the EdotEnv / quant-RL niche).

Prices follow a seeded regime-switching process: a hidden Markov chain over {bull, bear, choppy} regimes with
persistent drift + volatility, plus mean-reverting noise. Regimes persist, so momentum/volatility features carry
real (but noisy) signal - the agent can beat buy-and-hold only by actually inferring the regime.

* ``MarketEnv`` ("market"): LLM tool env. Inspect assets, then output portfolio weights. Reward = sigmoid of the
  out-of-sample Sharpe of the chosen portfolio minus the equal-weight benchmark (noisy reward => good test of
  GRPO variance handling).
* ``TradingGymEnv``: numeric vector-obs env with discrete {short, flat, long} actions for classic PPO.
"""

from __future__ import annotations

import json
import math
import random
from typing import Any, Dict, List, Tuple

import numpy as np

from crucible.envs.base import ToolEnv, ToolSpec, register

REGIMES = {  # daily drift, daily vol
    "bull": (0.0015, 0.010),
    "bear": (-0.0015, 0.014),
    "choppy": (0.0, 0.020),
}
TRANSITION = np.array([[0.97, 0.01, 0.02], [0.01, 0.97, 0.02], [0.02, 0.02, 0.96]])


def simulate_prices(rng: np.random.Generator, n_days: int, n_assets: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return (prices [n_days, n_assets], regimes [n_days, n_assets])."""
    names = list(REGIMES)
    prices = np.empty((n_days, n_assets))
    regimes = np.empty((n_days, n_assets), dtype=int)
    for a in range(n_assets):
        r = rng.integers(0, 3)
        p = rng.uniform(20, 300)
        for t in range(n_days):
            r = rng.choice(3, p=TRANSITION[r])
            mu, sigma = REGIMES[names[r]]
            p *= math.exp(mu - 0.5 * sigma**2 + sigma * rng.standard_normal())
            prices[t, a], regimes[t, a] = p, r
    return prices, regimes


def sharpe(returns: np.ndarray) -> float:
    sd = returns.std()
    return float(returns.mean() / sd * math.sqrt(252)) if sd > 1e-12 else 0.0


@register("market")
class MarketEnv(ToolEnv):
    max_turns = 8
    lookback, horizon = 120, 40
    instructions = (
        "You are a portfolio manager. Inspect the assets' recent price history, then allocate capital for the "
        "next 40 trading days. Weights must be non-negative and sum to 1. Final answer format: a JSON object "
        'mapping ticker to weight, e.g. <answer>{"AAA": 0.5, "BBB": 0.5}</answer>.'
    )

    def _generate_task(self, seed: int, difficulty: int) -> str:
        rng = np.random.default_rng(seed)
        n_assets = 2 + min(max(difficulty, 1), 3)  # 3..5 assets
        prices, self.regimes = simulate_prices(rng, self.lookback + self.horizon, n_assets)
        letters = random.Random(seed).sample("ABCDEFGHJKLMNPQRSTUVWXYZ", n_assets)
        self.tickers = [c * 3 for c in letters]
        self.past, self.future = prices[: self.lookback], prices[self.lookback - 1:]
        return f"Assets available: {', '.join(self.tickers)}. Build the portfolio with the best risk-adjusted return."

    def tools(self) -> List[ToolSpec]:
        return [
            ToolSpec("get_prices", "Last n daily closing prices of a ticker (n <= 60).",
                     {"ticker": {"type": "string"}, "n": {"type": "integer"}}),
            ToolSpec("get_stats", "Return, volatility, Sharpe and max drawdown of a ticker over the last n days.",
                     {"ticker": {"type": "string"}, "n": {"type": "integer"}}),
        ]

    def _col(self, ticker: str) -> int:
        if ticker not in self.tickers:
            raise ValueError(f"unknown ticker {ticker!r}")
        return self.tickers.index(ticker)

    def call_tool(self, name: str, args: Dict[str, Any]) -> str:
        col = self._col(str(args.get("ticker", "")))
        n = int(args.get("n", 20))
        n = max(2, min(n, 60 if name == "get_prices" else self.lookback))
        series = self.past[-n:, col]
        if name == "get_prices":
            return ", ".join(f"{p:.2f}" for p in series)
        rets = np.diff(np.log(series))
        dd = float((series / np.maximum.accumulate(series) - 1).min())
        return json.dumps({"return": round(float(series[-1] / series[0] - 1), 4),
                           "ann_vol": round(float(rets.std() * math.sqrt(252)), 4),
                           "sharpe": round(sharpe(rets), 3), "max_drawdown": round(dd, 4)})

    def grade(self, answer: str) -> Tuple[float, Dict[str, Any]]:
        try:
            weights = json.loads(answer)
            w = np.array([float(weights.get(t, 0.0)) for t in self.tickers])
        except (AttributeError, TypeError, ValueError, OverflowError, RecursionError):
            return 0.0, {"success": False, "error": "answer is not a JSON object of weights"}
        if not np.isfinite(w).all() or (w < 0).any() or not 0 < w.sum() < np.inf:
            return 0.0, {"success": False, "error": "weights must be finite and non-negative, with a positive sum"}
        w = w / w.sum()
        rets = np.diff(self.future, axis=0) / self.future[:-1]
        port, bench = rets @ w, rets.mean(axis=1)
        excess = sharpe(port) - sharpe(bench)
        reward = 1.0 / (1.0 + math.exp(-excess))  # in (0, 1); 0.5 == benchmark
        oracle = max(sharpe(rets[:, i]) for i in range(rets.shape[1]))
        return reward, {"success": excess > 1e-9, "excess_sharpe": excess, "oracle_sharpe": oracle,
                        "weights": dict(zip(self.tickers, w.round(4).tolist()))}


class TradingGymEnv:
    """Single-asset trading env with numeric observations for classic RL (PPO).

    obs  = [last ``window`` log-returns (scaled), rolling vol, current position]
    act  = 0 short, 1 flat, 2 long
    rew  = position * next log-return * scale - cost * |position change|
    """

    n_actions = 3

    def __init__(self, window: int = 10, episode_len: int = 200, cost: float = 0.0005, seed: int = 0):
        self.window, self.episode_len, self.cost = window, episode_len, cost
        self.obs_dim = window + 2
        self.rng = np.random.default_rng(seed)

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        prices, _ = simulate_prices(self.rng, self.episode_len + self.window + 2, 1)
        self.logret = np.diff(np.log(prices[:, 0]))
        self.t, self.pos = self.window, 0
        return self._obs()

    def _obs(self) -> np.ndarray:
        r = self.logret[self.t - self.window: self.t]
        return np.concatenate([r * 100, [r.std() * 100, self.pos]]).astype(np.float32)

    def step(self, action: int):
        new_pos = int(action) - 1
        r = self.logret[self.t]
        reward = (new_pos * r - self.cost * abs(new_pos - self.pos)) * 100
        self.pos, self.t = new_pos, self.t + 1
        done = self.t >= self.window + self.episode_len
        return self._obs(), float(reward), done, {}
