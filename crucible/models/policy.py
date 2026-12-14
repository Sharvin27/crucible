"""Policy loading + generation backends (HF transformers or vLLM).

Generators work on *token ids* rather than strings, so the exact tokens the policy sampled are the tokens we
train on (no re-tokenisation drift - a subtle, common source of off-policy bias in LLM RL).
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence

STOP_STRINGS = ("</tool>", "</answer>")


@dataclass
class GenOutput:
    ids: List[int]
    text: str
    logprobs: Optional[List[float]] = None  # behaviour-policy logprobs (vLLM) for importance correction
    finished: bool = True  # False if hit max_new_tokens without a stop


@dataclass
class LoRAConfig:
    enabled: bool = True
    r: int = 32
    alpha: int = 64
    dropout: float = 0.0
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])


def _dtype_kwarg() -> str:
    """transformers >= 4.56 renamed ``torch_dtype`` to ``dtype`` (the old name is removed in v5)."""
    import transformers

    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return "dtype" if (major, minor) >= (4, 56) else "torch_dtype"


# Qwen3.5 is a hybrid: three of every four layers use gated linear attention instead of q/k/v/o projections.
LINEAR_ATTN_TARGETS = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")


def lora_targets(model, targets: Sequence[str]) -> List[str]:
    """``targets`` plus the linear-attention projections when the model has such layers."""
    linear = {n.rsplit(".", 1)[-1] for n, _ in model.named_modules() if ".linear_attn." in n}
    return list(targets) + [t for t in LINEAR_ATTN_TARGETS if t in linear and t not in targets]


def load_policy(model_name: str, lora: Optional[LoRAConfig] = None, dtype: str = "bfloat16",
                gradient_checkpointing: bool = True, attn_impl: Optional[str] = None, adapter_path: str | None = None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    kwargs: dict[str, Any] = {_dtype_kwarg(): getattr(torch, dtype)}
    if attn_impl:
        kwargs["attn_implementation"] = attn_impl  # e.g. "flash_attention_2" on A100
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if torch.cuda.is_available():
        model = model.cuda()
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=True)
    elif lora is not None and lora.enabled:
        from peft import LoraConfig as PeftLoraConfig
        from peft import get_peft_model

        if gradient_checkpointing:
            model.enable_input_require_grads()
        model = get_peft_model(model, PeftLoraConfig(
            r=lora.r, lora_alpha=lora.alpha, lora_dropout=lora.dropout,
            target_modules=lora_targets(model, lora.target_modules), task_type="CAUSAL_LM"))
    return model, tok


def truncate_at_stop(ids: List[int], tokenizer, stops: Sequence[str] = STOP_STRINGS) -> tuple[List[int], bool]:
    """Cut ``ids`` right after the first stop string. Binary search keeps decode calls O(log n)."""
    full = tokenizer.decode(ids, skip_special_tokens=False)
    if not any(s in full for s in stops):
        return ids, False
    lo, hi = 1, len(ids)
    while lo < hi:
        mid = (lo + hi) // 2
        if any(s in tokenizer.decode(ids[:mid], skip_special_tokens=False) for s in stops):
            hi = mid
        else:
            lo = mid + 1
    return ids[:lo], True


def _restore_stop(ids: List[int], lps: List[float], stop_reason, tokenizer) -> tuple[List[int], List[float]]:
    """Newer vLLM trims the matched stop string's tokens from ``token_ids`` even with include_stop_str_in_output.
    The env parser needs the closing tag, so re-append whatever part of the stop string is missing. Those few
    tokens get NaN behaviour logprobs (TIS treats NaN as weight 1)."""
    if not isinstance(stop_reason, str) or not stop_reason:
        return ids, lps
    text = tokenizer.decode(ids, skip_special_tokens=False)
    if text.endswith(stop_reason):
        return ids, lps
    k = next((n for n in range(len(stop_reason) - 1, 0, -1) if text.endswith(stop_reason[:n])), 0)
    extra = tokenizer(stop_reason[k:], add_special_tokens=False)["input_ids"]
    if lps:
        lps = lps + [float("nan")] * len(extra)
    return ids + extra, lps


class Generator:
    """Interface: batch of prompt token-id lists -> GenOutputs (stop strings honoured, eos appended)."""

    def generate(self, prompts: List[List[int]], max_new_tokens: int, temperature: float = 1.0,
                 top_p: float = 1.0) -> List[GenOutput]:
        raise NotImplementedError

    def sync_weights(self, model, adapter_dir: Optional[str] = None) -> None:
        """Make the generator use the latest policy weights."""


class HFGenerator(Generator):
    def __init__(self, model, tokenizer, batch_size: int = 32):
        self.model, self.tok, self.batch_size = model, tokenizer, batch_size

    def generate(self, prompts, max_new_tokens, temperature=1.0, top_p=1.0):
        import torch

        outs: List[GenOutput] = []
        eos, pad = self.tok.eos_token_id, self.tok.pad_token_id
        device = next(self.model.parameters()).device
        was_training = self.model.training
        self.model.eval()
        use_cache = getattr(self.model.config, "use_cache", True)
        self.model.config.use_cache = True
        for s in range(0, len(prompts), self.batch_size):
            chunk = prompts[s: s + self.batch_size]
            L = max(len(p) for p in chunk)
            ids = torch.full((len(chunk), L), pad, dtype=torch.long)
            att = torch.zeros((len(chunk), L), dtype=torch.long)
            for i, p in enumerate(chunk):  # left padding for decoder-only generation
                ids[i, L - len(p):] = torch.tensor(p)
                att[i, L - len(p):] = 1
            gen_kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=pad, eos_token_id=eos)
            if temperature > 0:
                gen_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
            else:
                gen_kwargs.update(do_sample=False)
            with torch.no_grad():
                seq = self.model.generate(input_ids=ids.to(device), attention_mask=att.to(device), **gen_kwargs)
            for row in seq[:, L:].tolist():
                if eos in row:
                    row = row[: row.index(eos)]
                row = [t for t in row if t != pad]
                row, stopped = truncate_at_stop(row, self.tok)
                finished = stopped or len(row) < max_new_tokens
                outs.append(GenOutput(ids=row + [eos], text=self.tok.decode(row, skip_special_tokens=True),
                                      finished=finished))
        self.model.config.use_cache = use_cache
        if was_training:
            self.model.train()
        return outs


@contextmanager
def visible_gpu(index: Optional[int]):
    """Processes started inside see only GPU ``index`` (counted among the GPUs this process may use). vLLM runs its engine
    in a child process, so this puts the generator on its own card while the trainer keeps cuda:0."""
    if index is None:
        yield
        return
    old = os.environ.get("CUDA_VISIBLE_DEVICES")
    ids = old.split(",") if old else None
    if ids is not None and index >= len(ids):
        raise ValueError(f"vllm_device={index} but only GPUs {old} are visible")
    os.environ["CUDA_VISIBLE_DEVICES"] = ids[index] if ids else str(index)
    try:
        yield
    finally:
        if old is None:
            del os.environ["CUDA_VISIBLE_DEVICES"]
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = old


class VLLMGenerator(Generator):
    """vLLM rollout engine. LoRA weights are hot-swapped each step via a new LoRARequest (no reload)."""

    def __init__(self, model_name: str, tokenizer, gpu_memory_utilization: float = 0.35, max_model_len: int = 4096,
                 max_lora_rank: int = 64, enable_lora: bool = True, seed: int = 0,
                 device: Optional[int] = None):
        from transformers import AutoConfig
        from vllm import LLM

        self.tok = tokenizer
        self.enable_lora = enable_lora
        if enable_lora and AutoConfig.from_pretrained(model_name).model_type == "qwen3_5":
            # vLLM names this vision-language wrapper's layers differently from our text-only PEFT adapters, so a LoRA
            # swap would not reach them.
            raise ValueError(f"{model_name} includes a vision tower; convert it first with scripts/text_only.py")
        with visible_gpu(device):
            self.llm = LLM(model=model_name, gpu_memory_utilization=gpu_memory_utilization, max_model_len=max_model_len,
                           enable_lora=enable_lora, max_lora_rank=max_lora_rank, seed=seed, enable_prefix_caching=True)
        self.lora_request = None
        self._lora_id = 0

    def sync_weights(self, model, adapter_dir: Optional[str] = None) -> None:
        if not self.enable_lora:
            raise NotImplementedError("full-parameter sync to vLLM: use NCCL weight broadcast (see docs/ARCHITECTURE)")
        from vllm.lora.request import LoRARequest

        assert adapter_dir is not None
        model.save_pretrained(adapter_dir)
        self._lora_id += 1
        self.lora_request = LoRARequest(f"policy_{self._lora_id}", self._lora_id, os.path.abspath(adapter_dir))

    def generate(self, prompts, max_new_tokens, temperature=1.0, top_p=1.0):
        from vllm import SamplingParams

        try:
            from vllm.inputs import TokensPrompt
        except ImportError:  # older vLLM
            TokensPrompt = lambda prompt_token_ids: {"prompt_token_ids": prompt_token_ids}  # noqa: E731
        sp = SamplingParams(max_tokens=max_new_tokens, temperature=temperature, top_p=top_p,
                            stop=list(STOP_STRINGS), include_stop_str_in_output=True, logprobs=0)
        res = self.llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], sp,
                                lora_request=self.lora_request, use_tqdm=False)
        eos = self.tok.eos_token_id
        outs = []
        for r in res:
            o = r.outputs[0]
            ids = list(o.token_ids)
            if ids and ids[-1] == eos:
                ids = ids[:-1]
            lps = [next(iter(d.values())).logprob for d in (o.logprobs or [])][: len(ids)]
            ids, lps = _restore_stop(ids, lps, o.stop_reason, self.tok)
            outs.append(GenOutput(ids=ids + [eos], text=self.tok.decode(ids, skip_special_tokens=True),
                                  logprobs=(lps + [float("nan")]) if lps else None, finished=o.finish_reason == "stop"))
        return outs
