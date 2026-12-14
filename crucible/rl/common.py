"""Shared tensor utilities for LLM training (GRPO / DPO / SFT)."""

from __future__ import annotations

import contextlib
from typing import List, Sequence, Tuple

import torch
import torch.nn.functional as F


def pad_batch(seqs: Sequence[List[int]], masks: Sequence[List[int]], pad_id: int,
              extras: Sequence[Sequence[List[float]]] = ()) -> Tuple[torch.Tensor, ...]:
    """Right-pad token sequences. Returns (input_ids, attention_mask, loss_mask, *extras) as tensors [B, L]."""
    L = max(len(s) for s in seqs)
    B = len(seqs)
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    att = torch.zeros((B, L), dtype=torch.long)
    lm = torch.zeros((B, L), dtype=torch.float32)
    ex = [torch.full((B, L), float("nan")) for _ in extras]
    for i, (s, m) in enumerate(zip(seqs, masks)):
        ids[i, : len(s)] = torch.tensor(s)
        att[i, : len(s)] = 1
        lm[i, : len(m)] = torch.tensor(m, dtype=torch.float32)
        for e, src in zip(ex, extras):
            e[i, : len(src[i])] = torch.tensor(src[i], dtype=torch.float32)
    return (ids, att, lm, *ex)


def selective_log_softmax(logits: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """log_softmax(logits).gather(index) without materialising the full [B, L, V] float32 log-prob tensor."""
    out = []
    for row_logits, row_idx in zip(logits, index):  # loop over batch to bound peak memory
        row_logits = row_logits.float()
        lp = row_logits.gather(-1, row_idx.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(row_logits, dim=-1)
        out.append(lp)
    return torch.stack(out)


def chunked_entropy(logits: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    """Softmax entropy per position, a slice at a time: a full float32 [B, L, V] softmax does not fit on 24 GB cards."""
    flat = logits.reshape(-1, logits.shape[-1])
    out = []
    for s in range(0, flat.shape[0], chunk):
        x = flat[s: s + chunk].float()
        lp = F.log_softmax(x, -1)
        out.append(-(lp.exp() * lp).sum(-1))
    return torch.cat(out).view(logits.shape[:-1])


def token_budget_chunks(lengths: Sequence[int], max_count: int, max_tokens: int = 0) -> List[List[int]]:
    """Split indices 0..n-1 (in order) into micro-batches of at most ``max_count`` sequences and, if ``max_tokens`` > 0,
    at most ``max_tokens`` padded tokens. A single sequence longer than the budget still gets its own micro-batch."""
    chunks: List[List[int]] = []
    cur: List[int] = []
    longest = 0
    for i, n in enumerate(lengths):
        new_longest = max(longest, n)
        if cur and (len(cur) >= max_count or (max_tokens > 0 and new_longest * (len(cur) + 1) > max_tokens)):
            chunks.append(cur)
            cur, new_longest = [], n
        cur.append(i)
        longest = new_longest
    if cur:
        chunks.append(cur)
    return chunks


def token_logprobs(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, temperature: float = 1.0,
                   keep_last: int | None = None, with_entropy: bool = False):
    """Per-token log p(x_t | x_<t) aligned to input positions 1..L-1 (shape [B, L-1]).

    ``keep_last``: only compute logits for the last k positions (HF ``logits_to_keep``) to save memory when the
    prompt is long. Returned tensors are left-filled with zeros for the skipped prefix.
    """
    kwargs = {}
    if keep_last is not None:
        kwargs["logits_to_keep"] = keep_last + 1
    try:
        logits = model(input_ids=input_ids, attention_mask=attention_mask, **kwargs).logits
    except TypeError:  # older transformers
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    logits = logits[:, :-1] / max(temperature, 1e-6)
    L = input_ids.shape[1] - 1
    targets = input_ids[:, -logits.shape[1]:] if logits.shape[1] < L else input_ids[:, 1:]
    lp = selective_log_softmax(logits, targets)
    ent = None
    if with_entropy:
        with torch.no_grad():
            ent = chunked_entropy(logits)
    if lp.shape[1] < L:
        pad = L - lp.shape[1]
        lp = F.pad(lp, (pad, 0))
        if ent is not None:
            ent = F.pad(ent, (pad, 0))
    return lp, ent


@contextlib.contextmanager
def reference_model(model):
    """For a PEFT/LoRA policy, the frozen base *is* the reference model: disable adapters temporarily."""
    if hasattr(model, "disable_adapter"):
        with model.disable_adapter():
            yield model
    else:  # full fine-tune: caller must supply a separate reference model
        raise RuntimeError("reference_model() requires a LoRA policy; pass ref_model for full fine-tuning")


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (x * mask).sum() / mask.sum().clamp_min(1.0)
