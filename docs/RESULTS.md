# Results & experiment log

Scores come from the `summary` block of the evaluation files that `crucible eval` writes. Empty experiments are listed as
open and not filled in by hand.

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

## 2. LLM agents (A100, December 2026)

Qwen3.5-2B and Qwen3.5-9B, LoRA r=64. SFT on verified solutions of a 32B teacher, then 38 GRPO steps of 64 tasks x 8
attempts. Test: 200 held-out tasks per environment, difficulty 2. Success in percent.

**Eight sampled tries per task (temperature 0.8), average success.** The steadier of the two tests.

| Model | SQL | Code | Math | Market | Mean |
|---|---|---|---|---|---|
| 2B SFT | 79.9 | 53.6 | 88.1 | 58.4 | 70.0 |
| 2B SFT + GRPO, seed 0 | 97.9 | 77.3 | 99.6 | 57.6 | 83.1 |
| 2B SFT + GRPO, seed 1 | 81.1 | 78.4 | 99.7 | 58.1 | 79.3 |
| 2B SFT + GRPO, mean of two seeds | 89.5 | 77.9 | 99.6 | 57.8 | 81.2 |
| 2B SFT + Dr. GRPO | 83.8 | 86.9 | 98.9 | 58.8 | 82.1 |
| 2B GRPO without SFT | 94.1 | 67.6 | 94.0 | 45.9 | 75.4 |
| 9B SFT | 89.5 | 84.0 | 86.9 | 59.1 | 79.9 |
| **9B SFT + GRPO** | 94.4 | 93.3 | 99.6 | 59.6 | **86.7** |

**One greedy try per task.**

| Model | SQL | Code | Math | Market | Mean |
|---|---|---|---|---|---|
| 2B base | 0.0 | 8.5 | 44.5 | 2.5 | 13.9 |
| 2B SFT | 100 | 46.5 | 84.0 | 58.0 | 72.1 |
| 2B SFT + GRPO, seed 0 | 100 | 78.0 | 99.5 | 58.5 | 84.0 |
| 2B SFT + GRPO, seed 1 | 77.5 | 74.0 | 99.5 | 57.5 | 77.1 |
| 2B SFT + Dr. GRPO | 78.5 | 85.5 | 98.5 | 60.0 | 80.6 |
| 2B GRPO without SFT | 97.0 | 70.5 | 95.0 | 45.5 | 77.0 |
| 9B base | 98.5 | 65.5 | 62.0 | 32.0 | 64.5 |
| 9B SFT | 91.5 | 90.5 | 87.0 | 59.0 | 82.0 |
| 9B SFT + GRPO | 91.5 | 92.0 | 100 | 59.0 | 85.6 |

**Format or skill?** A model can gain points only by learning to close its tags and give an answer. Success is the share of
attempts that end in an answer times the share of those answers that are right. With 8 tries per task, averaged over the
four environments:

| Step | Attempts that end in an answer | Gain in success | From answering more often | From being right more often |
|---|---|---|---|---|
| 2B SFT to GRPO, seed 0 | 94.5 to 98.6 | +13.1 | +3.0 | +10.1 |
| 2B SFT to GRPO, seed 1 | 94.5 to 99.1 | +9.3 | +3.3 | +6.0 |
| 9B SFT to GRPO | 99.1 to 100 | +6.9 | +0.7 | +6.2 |

So most of the GRPO gain is skill. Going from the base model to SFT is different: the 2B base model never gave a SQL answer,
and the 9B base model was right on all 197 SQL tasks it answered.

How far to trust this:

- One training run per row, two for 2B SFT + GRPO. Those two differ by 22 points on greedy SQL, so a gap of a few points
  between two single runs (GRPO against Dr. GRPO, for example) means nothing yet.
- With 200 tasks, one greedy score has a 95% interval of up to 7 points either way. The means over 8 tries are tighter:
  2B SFT 68.2-71.8, GRPO 81.2-84.9 (seed 0) and 77.2-81.4 (seed 1); 9B SFT 77.9-81.9, GRPO 85.0-88.6. These intervals come
  from resampling the test tasks. They do not cover the difference between training runs.
- Seed 0 is the checkpoint at step 38 of a longer run. It was stopped at step 51 because the 64-task score fell from 81.2
  (step 25) to 77.7 (step 50): the sampler had moved to the market tasks, where nothing more could be learned. The sampler
  now limits each environment to twice its configured share. The 9B run used that limit, the 2B runs did not.
- Market is mostly luck: random portfolios succeed on 50% of these tasks, the best informed strategy on 65.5%.
- SQL, code: test question types and functions never occur in training. Math and market at difficulty 1-3: other numbers,
  same kinds of question.
- Why SQL went down in two runs: [HABITS.md](HABITS.md).
- **Repaired tasks (3 seeds per arm, December 15):** the habit appeared in 170 of 1,560 relevant attempts after training on
  the original tasks and in none after training on `sql_fixed`; SQL 95.7% against 99.8%, other environments unchanged
  within the spread between seeds. Table: [HABITS.md](HABITS.md#result-15-december-2026).
- **Patched Spider (3 seeds per arm, December 15):** on repaired Spider test questions, answers equal to a wrong method's
  fell from 242 to 192 of 4,800. Every original seed was above every repaired seed, as predicted. Spider success went
  from 68.9% to 74.5% (8 tries) and BIRD from 33.2% to 35.1%, within the spread between seeds. As a share of failed
  attempts the arms overlap. Table: [HABITS.md](HABITS.md#result-of-the-spider-experiment-15-december-2026).

Hardware: one A100 40 GB per 2B run (about 1.1 hours), two for the 9B run (2 hours; trainer on one, vLLM on the other).

## 3. Open experiments

| Ablation | Config | Question |
|---|---|---|
| Harder tasks | `--set difficulties=[2,3,4,5] max_new_tokens=1024` | The 9B solved almost all training tasks of difficulty 1-3 by step 38 |
| More seeds for Dr. GRPO and 9B GRPO | `--set seed=1` | Are the differences above larger than the spread between seeds? |
| Clip-higher 0.28 vs 0.2 | `--set clip_high=0.2` | Does entropy collapse sooner? (watch `train/entropy`) |
| Dynamic sampling off | `--set dynamic_sampling=false` | Sample efficiency per GPU-hour |
| Curriculum off | `--set adaptive_curriculum=false` | Success on difficulty 3 |
| KL 0 vs 1e-3 | `--set kl_coef=0.001` | Stability vs final reward |
| Group size 4 / 8 / 16 | `--set group_size=16 tasks_per_step=16` | Same rollout budget: variance vs diversity |
| HF vs vLLM backend | `configs/grpo_mix_vllm.yaml` | Rollout tokens/s and wall-clock to target reward |

## 4. What to plot for the write-up

`rollout/success` and `eval/mean/success` vs step; `train/entropy` (collapse?); `rollout/policy_tokens` (length drift);
`rollout/hack_rate`; `train/kept_frac` (fraction of informative groups); `curriculum/*` (difficulty shifting over time).
