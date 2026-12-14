"""Check that a student model works end to end before spending GPU hours on it.

Measures trainer speed and memory, then verifies that a trained LoRA adapter reaches vLLM: the logprobs vLLM reports for
its own samples must match the trainer's logprobs for the same tokens, with and without the adapter.

  python runpod/probe_model.py --model Qwen/Qwen3.5-2B --data data/teacher32b.jsonl
"""

import argparse
import os
import time

import torch

from crucible.models.policy import LoRAConfig, VLLMGenerator, load_policy
from crucible.rl.common import pad_batch, token_budget_chunks, token_logprobs
from crucible.rl.rollout import ChatFormatter
from crucible.sft.sft import load_jsonl, tokenize_conversation


def gap(model, prompts, outs, device):
    """Mean |trainer logprob - vLLM logprob| over sampled tokens."""
    diffs = []
    model.eval()
    for p, o in zip(prompts, outs):
        ids = torch.tensor([p + o.ids], device=device)
        with torch.no_grad():
            lp = token_logprobs(model, ids, torch.ones_like(ids))[0][0, len(p) - 1:].float().cpu()
        g = torch.tensor(o.logprobs)
        ok = ~torch.isnan(g)
        diffs.append((lp[ok] - g[ok]).abs())
    return torch.cat(diffs).mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--data", default="data/teacher32b.jsonl")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--vllm-memory", type=float, default=0.35)
    ap.add_argument("--vllm-device", type=int, default=None, help="GPU index for vLLM (default: the trainer's GPU)")
    ap.add_argument("--micro-batch-tokens", type=int, default=6144)
    a = ap.parse_args()

    model, tok = load_policy(a.model, LoRAConfig(r=64, alpha=128))
    device = next(model.parameters()).device
    fmt = ChatFormatter(tok)
    ex = [tokenize_conversation(fmt, r["messages"]) for r in load_jsonl(a.data)[: 32 * a.steps]]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    model.train()
    t0 = time.time()
    n = 0
    for s in range(a.steps):
        batch = sorted(ex[s * 32: (s + 1) * 32], key=lambda x: len(x[0]))
        if not batch:
            break
        norm = float(sum(sum(m[1:]) for _, m in batch))
        tot = 0.0
        for idx in token_budget_chunks([len(x[0]) for x in batch], 8, a.micro_batch_tokens):
            ids, att, lm = pad_batch([batch[j][0] for j in idx], [batch[j][1] for j in idx], tok.pad_token_id)
            lp, _ = token_logprobs(model, ids.to(device), att.to(device))
            loss = -(lp * lm[:, 1:].to(device)).sum() / norm
            loss.backward()
            tot += loss.item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        n += sum(len(x[0]) for x in batch)
        print(f"step {s + 1} loss {tot:.3f} tokens/s {n / (time.time() - t0):.0f}", flush=True)
    print(f"PEAK_TRAIN_GB {torch.cuda.max_memory_allocated() / 2**30:.1f}", flush=True)
    torch.cuda.empty_cache()

    gen = VLLMGenerator(a.model, tok, gpu_memory_utilization=a.vllm_memory, max_model_len=4096, max_lora_rank=64,
                        device=a.vllm_device)
    prompts = [fmt.prompt_ids(r["messages"][:2]) for r in load_jsonl(a.data)[-16:]]
    base = gen.generate(prompts, 128, temperature=1.0)
    with model.disable_adapter():
        g0 = gap(model, prompts, base, device)
    g_wrong = gap(model, prompts, base, device)
    gen.sync_weights(model, os.path.join("runs", "probe", "adapter"))
    tuned = gen.generate(prompts, 128, temperature=1.0)
    g1 = gap(model, prompts, tuned, device)
    print("SAMPLE", repr(tuned[0].text[:300]))
    print(f"GAP base {g0:.4f} | adapter {g1:.4f} | adapter vs base samples (should be large) {g_wrong:.4f}")
    print("PROBE", "OK" if g1 < 0.1 and g_wrong > 2 * max(g0, g1) else "FAILED", flush=True)


if __name__ == "__main__":
    main()
