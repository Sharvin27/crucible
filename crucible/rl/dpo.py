"""Direct Preference Optimization (Rafailov et al. 2023) on preference pairs mined from RL rollouts.

GRPO groups are a free preference dataset: within a group (same task) the best trajectory is "chosen" and the
worst is "rejected". This gives an offline alternative to online RL - useful when env interaction is expensive
(e.g. real browsers / paid APIs) - and is an apples-to-apples comparison point for the write-up.

Loss: -log sigmoid(beta * [(log pi(y_w) - log ref(y_w)) - (log pi(y_l) - log ref(y_l))])
"""

from __future__ import annotations

import os
import random
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

from crucible.rl.common import pad_batch, reference_model, token_logprobs
from crucible.rl.rollout import Trajectory


def mine_pairs(trajs: List[Trajectory], min_margin: float = 0.5) -> List[Dict]:
    groups: Dict[tuple, List[Trajectory]] = {}
    for t in trajs:
        groups.setdefault((t.task.env, t.task.seed, t.task.difficulty), []).append(t)
    pairs = []
    for g in groups.values():
        g = sorted(g, key=lambda t: (t.reward - 0.5 * bool(t.hack_flags), -t.num_policy_tokens))
        lo, hi = g[0], g[-1]
        if hi.reward - lo.reward >= min_margin and not hi.hack_flags:
            pairs.append({"prompt_ids": hi.prompt_ids,
                          "chosen": (hi.completion_ids, hi.loss_mask), "rejected": (lo.completion_ids, lo.loss_mask)})
    return pairs


def dpo_loss(pi_w, pi_l, ref_w, ref_l, beta: float = 0.1, label_smoothing: float = 0.0):
    """Inputs: summed sequence log-probs [B]. Returns (loss, reward_accuracy, margin)."""
    logits = beta * ((pi_w - ref_w) - (pi_l - ref_l))
    loss = -(1 - label_smoothing) * F.logsigmoid(logits) - label_smoothing * F.logsigmoid(-logits)
    return loss.mean(), (logits > 0).float().mean(), logits.mean() / beta


@dataclass
class DPOConfig:
    beta: float = 0.1
    lr: float = 5e-6
    epochs: int = 1
    batch_size: int = 8
    output_dir: str = "runs"
    run_name: Optional[str] = None


def train_dpo(cfg: DPOConfig, model, tokenizer, pairs: List[Dict]) -> str:
    from crucible.tracking import Tracker

    run_name = cfg.run_name or f"dpo-{time.strftime('%m%d-%H%M%S')}"
    tracker = Tracker(run_name, asdict(cfg), cfg.output_dir, kind="dpo")
    device = next(model.parameters()).device
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)

    def seq_logp(batch_pairs, key):
        seqs = [p["prompt_ids"] + p[key][0] for p in batch_pairs]
        masks = [[0] * len(p["prompt_ids"]) + p[key][1] for p in batch_pairs]
        ids, att, lm = pad_batch(seqs, masks, tokenizer.pad_token_id)
        lm = lm[:, 1:].to(device)
        lp, _ = token_logprobs(model, ids.to(device), att.to(device))
        return (lp * lm).sum(1)

    step = 0
    for _ in range(cfg.epochs):
        random.shuffle(pairs)
        for s in range(0, len(pairs), cfg.batch_size):
            b = pairs[s: s + cfg.batch_size]
            with torch.no_grad(), reference_model(model):
                ref_w, ref_l = seq_logp(b, "chosen"), seq_logp(b, "rejected")
            model.train()
            loss, acc, margin = dpo_loss(seq_logp(b, "chosen"), seq_logp(b, "rejected"), ref_w, ref_l, cfg.beta)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            tracker.log({"dpo/loss": loss.item(), "dpo/reward_acc": acc.item(), "dpo/margin": margin.item()}, step)
    out = os.path.join(cfg.output_dir, run_name, "final")
    model.save_pretrained(out)
    tracker.finish()
    return out
