"""Group Relative Policy Optimization for multi-turn tool-using agents - implemented from scratch.

References: DeepSeekMath (GRPO, 2024), DAPO (clip-higher, token-level loss, dynamic sampling, 2025),
Dr. GRPO (no std / length normalisation bias, 2025), truncated importance sampling for vLLM/trainer mismatch.

One training step:
  1. sample B tasks from the curriculum, replicate each G times (a "group")
  2. roll out all B*G episodes with the current policy (HF or vLLM), multi-turn with env tools
  3. advantage_i = (r_i - mean(r_group)) [/ std(r_group)]   - no value network needed
  4. drop groups with zero reward variance (they carry no gradient signal)
  5. clipped policy-gradient on policy tokens only (+ optional k3 KL to the frozen base model)
"""

from __future__ import annotations

import logging
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import torch

from crucible.rl.common import masked_mean, pad_batch, reference_model, token_budget_chunks, token_logprobs
from crucible.rl.curriculum import TaskSampler
from crucible.rl.rollout import RolloutEngine, TaskSpec, Trajectory

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------------------------------------------
# Pure math (unit-tested without any model)
# ---------------------------------------------------------------------------------------------------------------
def group_advantages(rewards: torch.Tensor, group_size: int, scale: str = "group", eps: float = 1e-6) -> torch.Tensor:
    """rewards: [B*G] ordered group-contiguously. scale: "group" (GRPO std-normalised) | "none" (Dr. GRPO)."""
    r = rewards.view(-1, group_size)
    adv = r - r.mean(dim=1, keepdim=True)
    if scale == "group":
        adv = adv / (r.std(dim=1, keepdim=True) + eps)
    elif scale != "none":
        raise ValueError(scale)
    return adv.view(-1)


def grpo_loss(logp: torch.Tensor, old_logp: torch.Tensor, adv: torch.Tensor, mask: torch.Tensor,
              clip_low: float = 0.2, clip_high: float = 0.28, ref_logp: Optional[torch.Tensor] = None,
              kl_coef: float = 0.0, agg: str = "token-mean", norm_tokens: Optional[float] = None,
              is_weights: Optional[torch.Tensor] = None, const_len: int = 1024):
    """Clipped surrogate. logp/old_logp/mask: [B, T]; adv: [B]. Returns (loss, stats).

    agg: "token-mean" (DAPO: every token weighs equally across the batch), "seq-mean" (original GRPO:
    mean per sequence then over sequences - biases toward short wrong answers), "dr-grpo" (sum / const).
    norm_tokens: denominator for token-mean when using gradient accumulation (total tokens in the optimizer
    step, not in the micro-batch) so micro-batching does not change the objective.
    """
    ratio = torch.exp(logp - old_logp)
    a = adv.unsqueeze(1)
    surr = torch.min(ratio * a, ratio.clamp(1 - clip_low, 1 + clip_high) * a)
    per_tok = -surr
    if is_weights is not None:
        per_tok = per_tok * is_weights
    kl = torch.zeros_like(logp)
    if ref_logp is not None and kl_coef > 0:
        d = ref_logp - logp
        kl = torch.exp(d) - d - 1  # k3 estimator: unbiased, always >= 0
        per_tok = per_tok + kl_coef * kl
    if agg == "token-mean":
        loss = (per_tok * mask).sum() / (norm_tokens if norm_tokens else mask.sum().clamp_min(1))
    elif agg == "seq-mean":
        loss = ((per_tok * mask).sum(1) / mask.sum(1).clamp_min(1)).mean()
    elif agg == "dr-grpo":
        loss = (per_tok * mask).sum() / (mask.shape[0] * const_len)
    else:
        raise ValueError(agg)
    with torch.no_grad():
        clipped = ((ratio < 1 - clip_low) & (a < 0)) | ((ratio > 1 + clip_high) & (a > 0))
        stats = {"clipfrac": masked_mean(clipped.float(), mask).item(), "kl": masked_mean(kl, mask).item(),
                 "ratio_mean": masked_mean(ratio, mask).item()}
    return loss, stats


# ---------------------------------------------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class GRPOConfig:
    model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    init_adapter: Optional[str] = None  # start from an SFT LoRA adapter (SFT -> RL pipeline)
    env_weights: Dict[str, float] = field(default_factory=lambda: {"sql": 1.0})
    difficulty: Optional[int] = None  # None => adaptive curriculum over ``difficulties``
    difficulties: List[int] = field(default_factory=lambda: [1, 2, 3])  # up to 5 for sql, sql_fixed, code and math
    eval_difficulty: int = 2  # used when ``difficulty`` is None
    adaptive_curriculum: bool = True
    steps: int = 300
    tasks_per_step: int = 16
    group_size: int = 8
    max_new_tokens: int = 384
    max_seq_len: int = 4096
    temperature: float = 1.0
    top_p: float = 1.0
    lr: float = 2e-5
    weight_decay: float = 0.0
    warmup_steps: int = 10
    max_grad_norm: float = 1.0
    epochs: int = 1
    minibatches: int = 1  # optimizer steps per rollout batch
    micro_batch_size: int = 4
    micro_batch_tokens: int = 0  # also cap padded tokens per micro-batch (0 = off); bounds peak memory on long episodes
    clip_low: float = 0.2
    clip_high: float = 0.28
    kl_coef: float = 0.0
    loss_agg: str = "token-mean"
    adv_scale: str = "group"
    dynamic_sampling: bool = True
    tis_cap: float = 2.0  # truncated importance sampling cap for vLLM-vs-trainer logprob mismatch
    lora_r: int = 32
    lora_alpha: int = 64
    full_finetune: bool = False
    gradient_checkpointing: bool = True
    attn_impl: Optional[str] = None
    backend: str = "hf"  # "hf" | "vllm"
    vllm_gpu_memory: float = 0.35
    vllm_device: Optional[int] = None  # GPU index for vLLM; None shares the trainer's GPU
    gen_batch_size: int = 64
    eval_every: int = 25
    eval_tasks: int = 64
    save_every: int = 50
    stop_at: Optional[float] = None  # unix time: finish the current step, save "final" and exit (fixed GPU budget)
    log_trajectories: int = 8
    output_dir: str = "runs"
    run_name: Optional[str] = None
    seed: int = 0
    use_wandb: bool = False


class GRPOTrainer:
    def __init__(self, cfg: GRPOConfig, model=None, tokenizer=None, generator=None, tracker=None):
        from crucible.models.policy import HFGenerator, LoRAConfig, load_policy
        from crucible.tracking import Tracker

        self.cfg = cfg
        random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        self.run_name = cfg.run_name or f"grpo-{'-'.join(cfg.env_weights)}-{time.strftime('%m%d-%H%M%S')}"
        if model is None:
            lora = None if cfg.full_finetune else LoRAConfig(r=cfg.lora_r, alpha=cfg.lora_alpha)
            model, tokenizer = load_policy(cfg.model, lora, gradient_checkpointing=cfg.gradient_checkpointing,
                                           attn_impl=cfg.attn_impl, adapter_path=cfg.init_adapter)
        self.model, self.tok = model, tokenizer
        self.device = next(model.parameters()).device
        if generator is None:
            if cfg.backend == "vllm":
                from crucible.models.policy import VLLMGenerator

                generator = VLLMGenerator(cfg.model, tokenizer, cfg.vllm_gpu_memory, cfg.max_seq_len,
                                          max_lora_rank=cfg.lora_r, seed=cfg.seed, device=cfg.vllm_device)
            else:
                generator = HFGenerator(model, tokenizer, batch_size=cfg.gen_batch_size)
        self.gen = generator
        self.engine = RolloutEngine(generator, tokenizer, cfg.max_new_tokens, cfg.max_seq_len)
        self.sampler = TaskSampler(cfg.env_weights, cfg.difficulties, adaptive=cfg.adaptive_curriculum, seed=cfg.seed,
                                   fixed_difficulty=cfg.difficulty)
        params = [p for p in model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.99))
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lambda s: min(1.0, (s + 1) / max(1, cfg.warmup_steps)))
        self.tracker = tracker or Tracker(self.run_name, asdict(cfg), cfg.output_dir, kind="grpo",
                                          use_wandb=cfg.use_wandb)
        self.ckpt_dir = os.path.join(cfg.output_dir, self.run_name, "checkpoints")
        self.step = 0

    # ---- rollouts -----------------------------------------------------------------------------------------
    def collect(self) -> List[Trajectory]:
        tasks = self.sampler.sample(self.cfg.tasks_per_step)
        grouped = [TaskSpec(t.env, t.seed, t.difficulty, "train", gid)
                   for gid, t in enumerate(tasks) for _ in range(self.cfg.group_size)]
        return self.engine.run(grouped, self.cfg.temperature, self.cfg.top_p)

    # ---- one optimisation step over a rollout batch -----------------------------------------------------------
    def update(self, trajs: List[Trajectory]) -> Dict[str, float]:
        cfg = self.cfg
        rewards = torch.tensor([t.reward for t in trajs], dtype=torch.float32)
        adv = group_advantages(rewards, cfg.group_size, cfg.adv_scale)
        keep = list(range(len(trajs)))
        if cfg.dynamic_sampling:
            std = rewards.view(-1, cfg.group_size).std(dim=1)
            keep = [i for i in keep if std[i // cfg.group_size] > 1e-6]
        stats: Dict[str, float] = {"train/kept_frac": len(keep) / len(trajs)}
        if not keep:
            return stats
        keep.sort(key=lambda i: len(trajs[i].prompt_ids) + len(trajs[i].completion_ids))  # length bucketing
        seqs = [trajs[i].prompt_ids + trajs[i].completion_ids for i in keep]
        masks = [[0] * len(trajs[i].prompt_ids) + trajs[i].loss_mask for i in keep]
        genlp = [[float("nan")] * len(trajs[i].prompt_ids) + trajs[i].gen_logprobs for i in keep]
        adv_k = adv[keep]
        chunks = token_budget_chunks([len(s) for s in seqs], cfg.micro_batch_size, cfg.micro_batch_tokens)

        def tensors(idx):
            ids, att, lm, glp = pad_batch([seqs[j] for j in idx], [masks[j] for j in idx], self.tok.pad_token_id,
                                          extras=[[genlp[j] for j in idx]])
            return (ids.to(self.device), att.to(self.device), lm[:, 1:].to(self.device),
                    glp[:, 1:].to(self.device))

        def keep_last(lm):
            nz = lm.nonzero()
            return int(lm.shape[1] - nz[:, 1].min().item()) if len(nz) else None

        # old/ref logprobs (needed when the policy moves within the batch, or for KL / TIS)
        need_old = cfg.epochs * cfg.minibatches > 1 or (cfg.backend == "vllm" and cfg.tis_cap > 0)
        old_lp, ref_lp = {}, {}
        if need_old or cfg.kl_coef > 0:
            self.model.eval()
            with torch.no_grad():
                for c in chunks:
                    ids, att, lm, _ = tensors(c)
                    kl_ = keep_last(lm)
                    if need_old:
                        old_lp[c[0]] = token_logprobs(self.model, ids, att, cfg.temperature, kl_)[0]
                    if cfg.kl_coef > 0:
                        with reference_model(self.model):
                            ref_lp[c[0]] = token_logprobs(self.model, ids, att, cfg.temperature, kl_)[0]
        self.model.train()

        n_opt_chunks = max(1, math.ceil(len(chunks) / cfg.minibatches))
        agg_stats: Dict[str, List[float]] = {}
        for _ in range(cfg.epochs):
            order = chunks[:]
            random.shuffle(order)
            for mb_start in range(0, len(order), n_opt_chunks):
                group = order[mb_start: mb_start + n_opt_chunks]
                norm = float(sum(sum(sum(masks[j][1:]) for j in c) for c in group))
                self.opt.zero_grad(set_to_none=True)
                for c in group:
                    ids, att, lm, glp = tensors(c)
                    lp, ent = token_logprobs(self.model, ids, att, cfg.temperature, keep_last(lm), with_entropy=True)
                    old = old_lp.get(c[0], lp.detach())
                    is_w = None
                    if cfg.tis_cap > 0 and not torch.isnan(glp[lm > 0]).all():
                        # trainer-vs-sampler mismatch: w = min(pi_old / pi_vllm, cap), NaN -> 1
                        w = torch.exp(old - torch.nan_to_num(glp, nan=0.0))
                        w = torch.where(torch.isnan(glp), torch.ones_like(w), w).clamp(max=cfg.tis_cap)
                        is_w = w.detach()
                    loss, st = grpo_loss(lp, old, adv_k[c].to(self.device), lm, cfg.clip_low, cfg.clip_high,
                                         ref_lp.get(c[0]), cfg.kl_coef, cfg.loss_agg, norm_tokens=norm,
                                         is_weights=is_w, const_len=cfg.max_new_tokens)
                    if cfg.loss_agg != "token-mean":
                        loss = loss * len(c) / sum(len(x) for x in group)
                    loss.backward()
                    st["entropy"] = masked_mean(ent, lm).item()
                    st["loss"] = loss.item()
                    for k, v in st.items():
                        agg_stats.setdefault(k, []).append(v)
                gn = torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad],
                                                    cfg.max_grad_norm)
                agg_stats.setdefault("grad_norm", []).append(float(gn))
                self.opt.step()
        self.sched.step()
        stats.update({f"train/{k}": sum(v) / len(v) for k, v in agg_stats.items()})
        stats["train/lr"] = self.sched.get_last_lr()[0]
        return stats

    # ---- evaluation ----------------------------------------------------------------------------------------
    def evaluate(self) -> Dict[str, float]:
        from crucible.eval.harness import evaluate_engine

        diff = self.cfg.difficulty or self.cfg.eval_difficulty
        res = evaluate_engine(self.engine, list(self.cfg.env_weights), n_tasks=self.cfg.eval_tasks,
                              difficulty=diff, k=1, temperature=0.0)
        return {f"eval/{k}": v for k, v in res["summary"].items()}

    def save(self, tag: str) -> str:
        path = os.path.join(self.ckpt_dir, tag)
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)
        torch.save({"step": self.step, "opt": self.opt.state_dict(), "sched": self.sched.state_dict(),
                    "sampler": self.sampler.state_dict()},
                   os.path.join(path, "trainer_state.pt"))
        return path

    def maybe_resume(self) -> int:
        """Continue from this run's newest step_* checkpoint (a Slurm requeue keeps the job id, so the run name and
        checkpoint dir are the same). Returns the step to continue after (0 = fresh start)."""
        import glob
        import re

        states = sorted(glob.glob(os.path.join(self.ckpt_dir, "step_*", "trainer_state.pt")),
                        key=lambda p: int(re.search(r"step_(\d+)", p).group(1)))
        if not states or self.cfg.full_finetune:
            return 0
        from peft import load_peft_weights, set_peft_model_state_dict

        path = os.path.dirname(states[-1])
        set_peft_model_state_dict(self.model, load_peft_weights(path, device=str(self.device)))
        st = torch.load(states[-1], map_location=self.device, weights_only=False)
        self.opt.load_state_dict(st["opt"])
        self.sched.load_state_dict(st["sched"])
        if "sampler" in st:  # without this a resumed run replays the same task seeds and forgets the curriculum
            self.sampler.load_state_dict(st["sampler"])
        log.info("resumed from %s (step %d)", path, st["step"])
        return int(st["step"])

    # ---- main loop -----------------------------------------------------------------------------------------
    def train(self) -> None:
        cfg = self.cfg
        start = self.maybe_resume()
        if cfg.backend == "vllm":  # vLLM starts from base weights; push the (possibly SFT-initialised) adapter
            self.gen.sync_weights(self.model, os.path.join(self.ckpt_dir, "_live"))
        if cfg.eval_every and start == 0:
            self.tracker.log(self.evaluate(), 0)
        for self.step in range(start + 1, cfg.steps + 1):
            t0 = time.time()
            self.model.eval()
            trajs = self.collect()
            t_roll = time.time() - t0
            stats = self.update(trajs)
            t_train = time.time() - t0 - t_roll
            if cfg.backend == "vllm":
                self.gen.sync_weights(self.model, os.path.join(self.ckpt_dir, "_live"))
            stats.update(self.rollout_metrics(trajs))
            stats.update({"perf/rollout_s": t_roll, "perf/train_s": t_train,
                          "perf/tokens_per_s": sum(len(t.completion_ids) for t in trajs) / max(t_roll, 1e-6)})
            stats.update(self.sampler.state())
            if cfg.eval_every and self.step % cfg.eval_every == 0:
                stats.update(self.evaluate())
            self.tracker.log(stats, self.step)
            if cfg.log_trajectories:
                self.tracker.log_trajectories([t.to_dict() for t in trajs[: cfg.log_trajectories]], self.step)
            if cfg.save_every and self.step % cfg.save_every == 0:
                self.save(f"step_{self.step}")
            log.info("step %d reward=%.3f success=%.3f kept=%.2f", self.step, stats["rollout/reward"],
                     stats["rollout/success"], stats.get("train/kept_frac", 0))
            if cfg.stop_at and time.time() >= cfg.stop_at:
                log.info("stop_at reached after step %d", self.step)
                break
        self.save("final")
        self.tracker.finish()

    def rollout_metrics(self, trajs: List[Trajectory]) -> Dict[str, float]:
        n = len(trajs)
        by_bucket: Dict[tuple, List[float]] = {}
        for t in trajs:
            by_bucket.setdefault((t.task.env, t.task.difficulty), []).append(float(t.success))
        for (e, d), xs in by_bucket.items():
            self.sampler.update(e, d, sum(xs) / len(xs))
        out = {
            "rollout/reward": sum(t.reward for t in trajs) / n,
            "rollout/success": sum(t.success for t in trajs) / n,
            "rollout/turns": sum(t.num_turns for t in trajs) / n,
            "rollout/policy_tokens": sum(t.num_policy_tokens for t in trajs) / n,
            "rollout/hack_rate": sum(bool(t.hack_flags) for t in trajs) / n,
            "rollout/truncated": sum(bool(t.info.get("truncated")) for t in trajs) / n,
            "rollout/invalid_turns": sum(t.info.get("invalid_turns", 0) for t in trajs) / n,
        }
        for e in {t.task.env for t in trajs}:
            xs = [t for t in trajs if t.task.env == e]
            out[f"rollout/{e}_success"] = sum(t.success for t in xs) / len(xs)
        return out
