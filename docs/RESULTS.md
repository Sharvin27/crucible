# Results & experiment log

Every number here is reproducible from a command in this file. Pending rows need the A100 (`hpc/pipeline.sh`).
Do not fill them in by hand. Paste the `summary` block from `results/*.json`.

## 1. Classic RL (CPU, measured)

| Run | Command | Greedy eval |
|---|---|---|
| PPO CartPole seed 0 | `crucible train-ppo --env cartpole --steps 150000 --seed 0` | **487.4** / 500 |
| PPO CartPole seed 1 | `... --seed 1` | **455.3** / 500 |
| PPO Trading seed 0 | `crucible train-ppo --env trading --steps 400000` | **14.9** |

Trading baselines (`python scripts/baselines.py`, same 10 eval seeds, return in % log-return units):

| Policy | Return |
|---|---|
| PPO (learned) | **14.9** |
| Always long (buy & hold) | 9.6 |
| Momentum sign (10d) | 0.3 |
| Flat | 0.0 |
| Always short | -9.7 |
| Random | -11.0 |

Caveat: this is 10 episodes from a single seed. Before quoting it, run 5 seeds and report mean ± std.

## 2. LLM agents (A100, pending)

Base model: Qwen2.5-1.5B-Instruct, LoRA r=64. Eval: 200 held-out test tasks per env, difficulty 2.

| Model | SQL | Code | Math | Market (beat EW) | Mean | Hack rate |
|---|---|---|---|---|---|---|
| Base (greedy) | | | | | | |
| + SFT (teacher RFT) | | | | | | |
| + SFT + GRPO | | | | | | |
| GRPO only (no SFT) | | | | | | |
| DPO on GRPO pairs | | | | | | |
| Teacher (Qwen2.5-32B-AWQ) | | | | | | |

pass@8 (T=0.8) for the same rows: `results/*_pass8.json`.

## 3. Ablations to run (one A100-day each)

| Ablation | Config | Question |
|---|---|---|
| Dr. GRPO vs GRPO | `configs/grpo_ablation_drgrpo.yaml` | Does std/length normalisation bias response length? |
| Clip-higher 0.28 vs 0.2 | `--set clip_high=0.2` | Does entropy collapse sooner? (watch `train/entropy`) |
| Dynamic sampling off | `--set dynamic_sampling=false` | Sample efficiency per GPU-hour |
| Curriculum off | `--set adaptive_curriculum=false` | Success on difficulty 3 |
| KL 0 vs 1e-3 | `--set kl_coef=0.001` | Stability vs final reward |
| Group size 4 / 8 / 16 | `--set group_size=16 tasks_per_step=16` | Same rollout budget: variance vs diversity |
| HF vs vLLM backend | `configs/grpo_mix_vllm.yaml` | Rollout tokens/s and wall-clock to target reward |

## 4. What to plot for the write-up

`rollout/success` and `eval/mean/success` vs step; `train/entropy` (collapse?); `rollout/policy_tokens` (length drift);
`rollout/hack_rate`; `train/kept_frac` (fraction of informative groups); `curriculum/*` (difficulty shifting over time).
