"""Proximal Policy Optimization from scratch (Schulman et al. 2017) for vector-obs, discrete-action envs.

Features: synchronous vectorised rollouts, GAE(lambda), advantage normalisation, clipped surrogate,
clipped value loss, entropy bonus, global grad-norm clipping, linear LR annealing, approx-KL early stopping,
time-limit bootstrapping (truncation != termination).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


@dataclass
class PPOConfig:
    env: str = "cartpole"
    num_envs: int = 8
    rollout_steps: int = 256
    total_steps: int = 200_000
    gamma: float = 0.99
    gae_lambda: float = 0.95
    lr: float = 2.5e-4
    epochs: int = 4
    minibatches: int = 4
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    target_kl: Optional[float] = 0.03
    hidden: int = 64
    seed: int = 0
    anneal_lr: bool = True


def layer_init(layer: nn.Linear, std: float = 2**0.5) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.zeros_(layer.bias)
    return layer


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64):
        super().__init__()
        self.actor = nn.Sequential(layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
                                   layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
                                   layer_init(nn.Linear(hidden, n_actions), 0.01))
        self.critic = nn.Sequential(layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
                                    layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
                                    layer_init(nn.Linear(hidden, 1), 1.0))

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def act(self, obs: torch.Tensor, action: Optional[torch.Tensor] = None):
        dist = Categorical(logits=self.actor(obs))
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.value(obs)


def compute_gae(rewards, values, dones, next_value, next_done, gamma, lam):
    """rewards/values/dones: [T, N]. Returns (advantages, returns)."""
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    last = torch.zeros_like(next_value)
    for t in reversed(range(T)):
        nonterminal = 1.0 - (next_done if t == T - 1 else dones[t + 1])
        nv = next_value if t == T - 1 else values[t + 1]
        delta = rewards[t] + gamma * nv * nonterminal - values[t]
        last = delta + gamma * lam * nonterminal * last
        adv[t] = last
    return adv, adv + values


def train_ppo(cfg: PPOConfig, env_fn: Optional[Callable] = None,
              log_fn: Optional[Callable[[Dict, int], None]] = None) -> tuple[ActorCritic, List[float]]:
    from crucible.envs.classic import make_classic

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    env_fn = env_fn or (lambda i: make_classic(cfg.env, seed=cfg.seed * 1000 + i))
    envs = [env_fn(i) for i in range(cfg.num_envs)]
    obs_dim, n_actions = envs[0].obs_dim, envs[0].n_actions
    agent = ActorCritic(obs_dim, n_actions, cfg.hidden)
    opt = torch.optim.Adam(agent.parameters(), lr=cfg.lr, eps=1e-5)

    N, T = cfg.num_envs, cfg.rollout_steps
    obs_buf = torch.zeros(T, N, obs_dim)
    act_buf, logp_buf = torch.zeros(T, N, dtype=torch.long), torch.zeros(T, N)
    rew_buf, done_buf, val_buf = torch.zeros(T, N), torch.zeros(T, N), torch.zeros(T, N)

    obs = torch.tensor(np.stack([e.reset(seed=cfg.seed * 1000 + i) for i, e in enumerate(envs)]))
    done = torch.zeros(N)
    ep_ret, ep_returns = np.zeros(N), []
    n_updates = cfg.total_steps // (N * T)
    global_step, t0 = 0, time.time()

    for update in range(1, n_updates + 1):
        if cfg.anneal_lr:
            opt.param_groups[0]["lr"] = cfg.lr * (1 - (update - 1) / n_updates)
        for t in range(T):
            obs_buf[t], done_buf[t] = obs, done
            with torch.no_grad():
                a, logp, _, v = agent.act(obs)
            act_buf[t], logp_buf[t], val_buf[t] = a, logp, v
            next_obs, rews, dones = [], [], []
            for i, e in enumerate(envs):
                o, r, d, info = e.step(int(a[i]))
                ep_ret[i] += r
                if d and info.get("truncated"):
                    # time-limit truncation: bootstrap from V(s_T) instead of treating as terminal
                    with torch.no_grad():
                        r += cfg.gamma * float(agent.value(torch.tensor(o)[None])[0])
                if d:
                    ep_returns.append(ep_ret[i])
                    ep_ret[i] = 0.0
                    o = e.reset()
                next_obs.append(o)
                rews.append(r)
                dones.append(float(d))
            rew_buf[t] = torch.tensor(rews, dtype=torch.float32)
            obs, done = torch.tensor(np.stack(next_obs)), torch.tensor(dones)
            global_step += N

        with torch.no_grad():
            next_value = agent.value(obs)
        adv, ret = compute_gae(rew_buf, val_buf, done_buf, next_value, done, cfg.gamma, cfg.gae_lambda)

        b_obs, b_act, b_logp = obs_buf.reshape(-1, obs_dim), act_buf.reshape(-1), logp_buf.reshape(-1)
        b_adv, b_ret, b_val = adv.reshape(-1), ret.reshape(-1), val_buf.reshape(-1)
        B, mb = N * T, (N * T) // cfg.minibatches
        clipfracs, approx_kl = [], 0.0
        for _ in range(cfg.epochs):
            perm = torch.randperm(B)
            for s in range(0, B, mb):
                idx = perm[s: s + mb]
                _, newlogp, ent, newv = agent.act(b_obs[idx], b_act[idx])
                logratio = newlogp - b_logp[idx]
                ratio = logratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean().item()  # k3 estimator
                    clipfracs.append(((ratio - 1).abs() > cfg.clip_eps).float().mean().item())
                a = b_adv[idx]
                a = (a - a.mean()) / (a.std() + 1e-8)
                pg_loss = torch.max(-a * ratio, -a * ratio.clamp(1 - cfg.clip_eps, 1 + cfg.clip_eps)).mean()
                v_clipped = b_val[idx] + (newv - b_val[idx]).clamp(-cfg.clip_eps, cfg.clip_eps)
                v_loss = 0.5 * torch.max((newv - b_ret[idx]) ** 2, (v_clipped - b_ret[idx]) ** 2).mean()
                loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * ent.mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                opt.step()
            if cfg.target_kl is not None and approx_kl > cfg.target_kl:
                break

        recent = ep_returns[-20:]
        metrics = {
            "train/episode_return": float(np.mean(recent)) if recent else 0.0,
            "train/approx_kl": approx_kl, "train/clipfrac": float(np.mean(clipfracs)),
            "train/pg_loss": pg_loss.item(), "train/v_loss": v_loss.item(), "train/entropy": ent.mean().item(),
            "perf/sps": global_step / (time.time() - t0), "train/lr": opt.param_groups[0]["lr"],
        }
        if log_fn:
            log_fn(metrics, global_step)
    return agent, ep_returns


def evaluate_ppo(agent: ActorCritic, env, episodes: int = 10, seed: int = 10_000) -> float:
    total = []
    for ep in range(episodes):
        o, done, R = env.reset(seed=seed + ep), False, 0.0
        while not done:
            with torch.no_grad():
                a = agent.actor(torch.tensor(o)[None]).argmax(-1).item()
            o, r, done, _ = env.step(a)
            R += r
        total.append(R)
    return float(np.mean(total))


def config_dict(cfg: PPOConfig) -> Dict:
    return asdict(cfg)
