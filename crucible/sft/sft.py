"""SFT warm-start via rejection sampling (a.k.a. RFT / expert iteration / STaR).

Pipeline:  teacher (or current policy) -> many rollouts on train tasks -> keep only verified-successful,
hack-free trajectories -> multi-turn SFT with loss only on assistant tokens.

Why: cold-start RL on a 1.5B model wastes compute on format errors. A short SFT phase on verified traces
teaches the tool protocol, then GRPO improves the policy beyond the teacher's data.
"""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Optional

import torch

from crucible.rl.common import pad_batch, token_budget_chunks, token_logprobs
from crucible.rl.rollout import ChatFormatter, RolloutEngine, TaskSpec


def collect_verified(engine: RolloutEngine, env_weights: Dict[str, float], n_tasks: int, samples_per_task: int = 4,
                     difficulties=(1, 2, 3), temperature: float = 0.8, seed: int = 0, out_path: Optional[str] = None,
                     batch_tasks: int = 256) -> List[dict]:
    """Rejection sampling: keep successful, hack-free trajectories (at most one per task to keep diversity).

    With ``out_path``, every batch is appended to the file as it finishes and ``<out_path>.progress`` records how many
    tasks are done, so an interrupted collection (preempted job, dead session) resumes where it stopped."""
    rng = random.Random(seed)
    envs, weights = list(env_weights), list(env_weights.values())
    kept: List[dict] = []
    attempted = 0
    done = 0
    progress = f"{out_path}.progress" if out_path else None
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        if os.path.exists(progress) and os.path.exists(out_path):
            with open(progress, encoding="utf-8") as f:
                done = int(f.read())
            kept = load_jsonl(out_path)
        else:
            open(out_path, "w", encoding="utf-8").close()
    for start in range(0, n_tasks, batch_tasks):
        tasks = []
        for gid in range(start, min(n_tasks, start + batch_tasks)):
            e = rng.choices(envs, weights)[0]
            spec = TaskSpec(e, seed * 1_000_000 + gid, rng.choice(difficulties), "train", gid)
            tasks += [spec] * samples_per_task
        if start < done:  # already collected; the draws above keep the rng stream identical
            continue
        n_before = len(kept)
        trajs = engine.run(tasks, temperature=temperature)
        attempted += len(trajs)
        seen = set()
        for t in trajs:
            if t.success and not t.hack_flags and t.task.group_id not in seen:
                seen.add(t.task.group_id)
                kept.append({"env": t.task.env, "seed": t.task.seed, "difficulty": t.task.difficulty,
                             "messages": t.messages, "reward": t.reward})
        if out_path:
            with open(out_path, "a", encoding="utf-8") as f:
                f.writelines(json.dumps(r) + "\n" for r in kept[n_before:])
            with open(progress, "w", encoding="utf-8") as f:
                f.write(str(start + batch_tasks))
            print(f"{min(n_tasks, start + batch_tasks)}/{n_tasks} tasks, {len(kept)} kept", flush=True)
    print(f"rejection sampling: kept {len(kept)} / {attempted} trajectories")
    return kept


def tokenize_conversation(fmt: ChatFormatter, messages: List[Dict[str, str]]):
    """Token ids + mask with 1s on assistant turns only (built incrementally, same scheme as rollouts)."""
    eos = fmt.tok.eos_token_id
    ids = fmt.prompt_ids(messages[:2])
    mask = [0] * len(ids)
    i = 2
    while i < len(messages):
        m = messages[i]
        assert m["role"] == "assistant", "expected alternating assistant/user after system+task"
        a_ids = fmt.encode(m["content"]) + [eos]
        ids += a_ids
        mask += [1] * len(a_ids)
        if i + 1 < len(messages):
            obs = fmt.observation_ids(messages[:i], m["content"], messages[i + 1]["content"])
            ids += obs
            mask += [0] * len(obs)
        i += 2
    return ids, mask


@dataclass
class SFTConfig:
    model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    data: str = "data/sft.jsonl"
    epochs: int = 2
    lr: float = 1e-4
    batch_size: int = 16
    micro_batch_size: int = 4
    micro_batch_tokens: int = 0  # also cap padded tokens per micro-batch (0 = off)
    max_seq_len: int = 4096
    lora_r: int = 32
    lora_alpha: int = 64
    output_dir: str = "runs"
    run_name: Optional[str] = None
    seed: int = 0


def load_jsonl(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def train_sft(cfg: SFTConfig, model=None, tokenizer=None, records: Optional[Iterable[dict]] = None) -> str:
    from crucible.models.policy import LoRAConfig, load_policy
    from crucible.tracking import Tracker

    torch.manual_seed(cfg.seed)
    if model is None:
        model, tokenizer = load_policy(cfg.model, LoRAConfig(r=cfg.lora_r, alpha=cfg.lora_alpha))
    fmt = ChatFormatter(tokenizer)
    records = list(records) if records is not None else load_jsonl(cfg.data)
    examples = [tokenize_conversation(fmt, r["messages"]) for r in records]
    examples = [(i[: cfg.max_seq_len], m[: cfg.max_seq_len]) for i, m in examples]
    run_name = cfg.run_name or f"sft-{time.strftime('%m%d-%H%M%S')}"
    tracker = Tracker(run_name, asdict(cfg), cfg.output_dir, kind="sft")
    device = next(model.parameters()).device
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)
    total_steps = max(1, cfg.epochs * len(examples) // cfg.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=total_steps, pct_start=0.05)
    step = 0
    model.train()
    for _ in range(cfg.epochs):
        random.shuffle(examples)
        for s in range(0, len(examples) - cfg.batch_size + 1, cfg.batch_size):
            batch = sorted(examples[s: s + cfg.batch_size], key=lambda x: len(x[0]))
            n_tok = float(sum(sum(m[1:]) for _, m in batch))
            opt.zero_grad(set_to_none=True)
            tot = 0.0
            for idx in token_budget_chunks([len(x[0]) for x in batch], cfg.micro_batch_size, cfg.micro_batch_tokens):
                mb = [batch[j] for j in idx]
                ids, att, lm = pad_batch([x[0] for x in mb], [x[1] for x in mb], tokenizer.pad_token_id)
                ids, att, lm = ids.to(device), att.to(device), lm[:, 1:].to(device)
                lp, _ = token_logprobs(model, ids, att)
                loss = -(lp * lm).sum() / n_tok  # token-level NLL normalised over the full batch
                loss.backward()
                tot += loss.item()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step < total_steps - 1:
                sched.step()
            step += 1
            tracker.log({"sft/loss": tot, "sft/grad_norm": float(gn), "sft/lr": sched.get_last_lr()[0]}, step)
    out = os.path.join(cfg.output_dir, run_name, "final")
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    tracker.finish()
    return out
