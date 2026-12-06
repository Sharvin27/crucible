"""End-to-end smoke test of the real HF + LoRA GRPO path on CPU in ~1 minute.

Builds a tiny *randomly initialised* Qwen2 model with the real Qwen tokenizer + chat template, then runs two GRPO
steps (multi-turn rollouts, advantages, KL to frozen base via adapter-disable, LoRA update, checkpoint).
Rewards will be ~0 (random weights); we force-inject one successful trajectory per group to exercise the update.
"""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM  # noqa: E402

from crucible.rl.grpo import GRPOConfig, GRPOTrainer  # noqa: E402


def main():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192,
                      tie_word_embeddings=True)
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(cfg)
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                                             task_type="CAUSAL_LM"))
    out = tempfile.mkdtemp(prefix="crucible_smoke_")
    gcfg = GRPOConfig(model="tiny", env_weights={"math": 1.0, "sql": 1.0}, steps=2, tasks_per_step=2, group_size=3,
                      max_new_tokens=24, max_seq_len=4096, micro_batch_size=2, kl_coef=0.01, epochs=2,
                      eval_every=0, save_every=1, output_dir=out, run_name="smoke", log_trajectories=2)
    trainer = GRPOTrainer(gcfg, model=model, tokenizer=tok)
    for step in range(1, 3):
        trajs = trainer.collect()
        for g in range(0, len(trajs), gcfg.group_size):  # inject reward variance
            trajs[g].reward, trajs[g].success = 1.0, True
        before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        stats = trainer.update(trajs)
        changed = sum(not torch.equal(before[n], p) for n, p in model.named_parameters() if p.requires_grad)
        stats.update(trainer.rollout_metrics(trajs))
        print(f"step {step}: " + ", ".join(f"{k}={v:.4f}" for k, v in sorted(stats.items())))
        assert changed > 0, "LoRA params did not change"
        assert stats["train/kept_frac"] == 1.0
        assert all(len(t.completion_ids) == len(t.loss_mask) for t in trajs)
    print("checkpoint:", trainer.save("final"))
    print("SMOKE OK")


if __name__ == "__main__":
    main()
