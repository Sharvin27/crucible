"""Learned outcome reward model (Bradley-Terry) + best-of-N reranking (test-time compute).

Verifiable rewards exist at *training* time, but at *inference* time we cannot run the hidden tests / gold SQL.
An ORM trained on rollout pairs lets us sample N candidate trajectories and pick the most likely-correct one -
a cheap way to trade inference compute for accuracy, and the same machinery used for RLHF on unverifiable tasks.
"""

from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class RewardModel(nn.Module):
    """Backbone LM + linear value head on the last non-pad token."""

    def __init__(self, backbone, hidden_size: int):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(hidden_size, 1)
        nn.init.zeros_(self.head.bias)
        nn.init.normal_(self.head.weight, std=1.0 / (hidden_size + 1) ** 0.5)

    @classmethod
    def from_pretrained(cls, name: str, lora_r: int = 16):
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModel

        from crucible.models.policy import _dtype_kwarg

        base = AutoModel.from_pretrained(name, **{_dtype_kwarg(): torch.bfloat16})
        base = get_peft_model(base, LoraConfig(r=lora_r, lora_alpha=2 * lora_r, target_modules=["q_proj", "v_proj"]))
        rm = cls(base, base.config.hidden_size)
        if torch.cuda.is_available():
            rm = rm.cuda()
        rm.head.float()
        return rm

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        last = attention_mask.sum(1) - 1  # right padding
        pooled = h[torch.arange(h.shape[0], device=h.device), last]
        return self.head(pooled.float()).squeeze(-1)


def bt_loss(r_chosen: torch.Tensor, r_rejected: torch.Tensor, margin: float = 0.0):
    """-log sigmoid(r_w - r_l - margin). Returns (loss, accuracy)."""
    d = r_chosen - r_rejected - margin
    return -F.logsigmoid(d).mean(), (d > 0).float().mean()


def best_of_n(scores: Sequence[float], candidates: Sequence) -> List:
    """Return candidates sorted by RM score (desc)."""
    order = sorted(range(len(candidates)), key=lambda i: -scores[i])
    return [candidates[i] for i in order]
