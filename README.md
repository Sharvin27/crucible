# Crucible

**RL environments for LLM agents, an audit that finds what they teach by accident, and a post-training stack written from
scratch.**

Crucible is an open take on the products that YC-backed startups such as HUD (W25), Polymath (W26), EdotEnv (S26),
AfterQuery and Sepal AI sell to frontier labs. It procedurally generates verifiable, multi-turn, tool-using
environments, serves them over HTTP, and includes the full training loop that uses them:
SFT → GRPO (online RL) → DPO (offline RL) → evaluation.

![Habits page of the dashboard](docs/img/habits.png)

## The finding

A grader can be right about every single answer, and training can still teach a wrong method. Two of our four 2B
reinforcement learning runs got much worse at one kind of SQL question. All 88 wrong SQL answers of those two runs are exactly
what you get when you forget `DISTINCT`. The training tasks needed `DISTINCT` only when the question contained that word, so
the shortcut "use it when the question says so" earned full reward on every task.

Crucible now checks for this before any GPU time is spent:

```bash
crucible audit sql                     # runs cheats and wrong methods over the tasks, no model needed
crucible audit path/to/your_env.py     # works for your own environment
crucible diagnose results/eval.json    # names the wrong method behind a model's mistakes
```

| Habit | Training tasks that punish it: `sql` | `sql_fixed` |
|---|---|---|
| uses DISTINCT only when the question says 'distinct' | **0%** | 43% |

We wrote the prediction down, then trained three seeds on each task set (Qwen3.5-2B, same start, 38 GRPO steps):

| Trained on | Attempts with the habit, where it gives a wrong answer | SQL success |
|---|---|---|
| `sql` (original tasks) | 170 of 1,560 (seeds: 1.5%, 22.7%, 8.5%) | 95.7% |
| `sql_fixed` (repaired) | **0 of 1,560** (all seeds) | 99.8% |

Code, math and market did not clearly change. Details and limits: [`docs/HABITS.md`](docs/HABITS.md). The same audit found
five ways to cheat our own code grader (fixed; no model had used them).

**Public data has the same problem.** `crucible audit-sql` plays eleven wrong SQL methods over every question of Spider and
BIRD dev. On the shipped databases, 32% of Spider train questions pay at least one wrong method that a valid database would
punish. A boundary mistake (`>` for `>=`) is paid in 47% of the cases where it matters, a missing `DISTINCT` in 27%. The
right answer is empty for 4% of the main Spider train questions and for 84% of the 1,659 extra ones (`train_others`), so a
query that finds nothing earns full reward there. Each paid question gets
a small database patch that makes the wrong method fail. Details, the BIRD numbers and the prior work: [`docs/PUBLIC_SQL.md`](docs/PUBLIC_SQL.md).

We trained three seeds on Spider as shipped and three on the patched Spider, with a written prediction. On repaired Spider
test questions, answers equal to a wrong method's fell from 242 to 192 of 4,800 attempts. Every seed trained on the
original data had more than any seed trained on the repaired data. Spider success rose from 68.9% to 74.5%. BIRD did not
clearly change (33.2% against 35.1%). The arms do not differ in the share of *mistakes* that match a wrong method, so the
patches may just reduce mistakes in general: [`docs/HABITS.md`](docs/HABITS.md#result-of-the-spider-experiment-15-december-2026).

## Why this project

As of 2025-26, labs improve agents mostly with **reinforcement learning on verifiable environments**. The environments
are the bottleneck, and a whole startup category formed around building them. This repo covers both sides:

| Layer | What's here | Where |
|---|---|---|
| **Environments** | Procedurally generated, deterministic, verifiable envs: SQL analyst (and a repaired version), code repair, math+calculator, portfolio management. Unlimited train tasks, a held-out test split, 5 difficulty levels (3 for portfolio) | `crucible/envs/` |
| **Env server** | FastAPI env sessions (`reset`/`step` over HTTP), TTL/GC, API keys, a remote env client so any trainer anywhere can roll out | `crucible/server/`, `crucible/envs/remote.py` |
| **Audit** | 11 checks for any environment: cheats, false positives, lucky guesses, unpunished wrong methods, train/test overlap, hangs. Plus a diagnosis of a trained model's mistakes | `crucible/audit/`, [`docs/AUDIT.md`](docs/AUDIT.md) |
| **Reward integrity** | Execution-based verifiers, hidden tests, a sandbox that never sees the expected values, and a reward-hacking detector logged as a metric | `crucible/rewards/`, `crucible/envs/sandbox.py` |
| **Online RL** | **GRPO written from scratch**: multi-turn rollouts, exact token masks, DAPO clip-higher, token-level loss, dynamic sampling, Dr. GRPO ablation, k3 KL to a frozen base (LoRA adapter-disable trick), truncated IS for vLLM/trainer logprob mismatch | `crucible/rl/grpo.py`, `rollout.py` |
| **Classic RL** | **PPO from scratch** (GAE, clipped value loss, KL early stop, time-limit bootstrapping) on CartPole and a regime-switching trading env | `crucible/rl/ppo.py` |
| **Curriculum** | Learnability sampler (`p(1-p)` over env×difficulty buckets) | `crucible/rl/curriculum.py` |
| **SFT / distillation** | Rejection-sampling fine-tuning on verified teacher traces (vLLM-served 32B teacher on the A100) | `crucible/sft/sft.py` |
| **Offline RL / RLHF** | DPO on preference pairs mined from GRPO groups; Bradley-Terry reward model + best-of-N | `crucible/rl/dpo.py`, `reward_model.py` |
| **Inference** | HF and **vLLM** backends with LoRA hot-swap; OpenAI-compatible teacher client | `crucible/models/` |
| **Eval** | Held-out split, unbiased pass@k, per-env tool-use and hack-rate breakdowns | `crucible/eval/harness.py` |
| **MLOps** | Tracker (JSONL + server + W&B), live WebSocket metric streaming, a job launcher, Docker/Postgres, CI | `crucible/tracking.py`, `Dockerfile`, `.github/` |
| **Frontend** | React + TS dashboard: scores with intervals, two models on the same task, habits, training runs, play any env as a human, launch jobs | `web/` |
| **HPC** | Slurm + Singularity pipeline for NYU HPC A100s with job dependencies | `hpc/` |

## Quickstart (CPU, about 5 minutes)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[server,dev]"
pytest                                                 # envs, sandbox, audit, GRPO/PPO/DPO math, rollouts, API

crucible list-envs
crucible play sql --seed 3 --difficulty 2              # act as the agent yourself
crucible audit sql                                     # fails on purpose: see "The finding"

crucible serve --port 8080 &                           # API + dashboard (after `cd web && npm i && npm run build`)
CRUCIBLE_SERVER=http://localhost:8080 crucible train-ppo --env cartpole --steps 150000
python scripts/baselines.py                            # reference baselines + oracle demo run
pip install -e ".[llm]" && python scripts/smoke_grpo.py   # full HF+LoRA GRPO path on a tiny random model
```

Dashboard dev server: `cd web && npm install && CRUCIBLE_API=http://localhost:8080 npm run dev`.

## GPU training (NYU HPC A100)

See [`hpc/README.md`](hpc/README.md). One command submits the whole dependency chain:

```bash
bash hpc/setup_env.sh        # once
bash hpc/pipeline.sh         # baseline eval -> teacher traces -> SFT -> GRPO -> final eval (+ Dr.GRPO ablation)
```

## The agent protocol

```
system: <env instructions + tool list>
user:   How many orders were placed in 2023 by customers who live in Denver?
asst:   <tool>{"name": "list_tables", "arguments": {}}</tool>
user:   Observation: customers, order_items, orders, products
asst:   <tool>{"name": "run_sql", "arguments": {"query": "SELECT COUNT(*) FROM orders o JOIN ..."}}</tool>
user:   Observation: COUNT(*)\n7
asst:   <answer>7</answer>                                   -> reward 1.0 (execution-verified)
```

Only the tokens the policy sampled are trained on (`loss_mask`). Observations stay in context but get no loss.

## Results

Held-out tasks, 200 per environment, 8 sampled tries each, average success in percent:

| Model | SQL | Code | Math | Market | Mean |
|---|---|---|---|---|---|
| Qwen3.5-2B + SFT | 79.9 | 53.6 | 88.1 | 58.4 | 70.0 |
| Qwen3.5-2B + SFT + GRPO (mean of 2 seeds) | 89.5 | 77.9 | 99.6 | 57.8 | 81.2 |
| Qwen3.5-9B + SFT | 89.5 | 84.0 | 86.9 | 59.1 | 79.9 |
| **Qwen3.5-9B + SFT + GRPO** (1 run) | 94.4 | 93.3 | 99.6 | 59.6 | **86.7** |

Market is mostly luck (random portfolios: 50%, best informed strategy: 65.5%). All models, greedy scores and how far to trust
them: [`docs/RESULTS.md`](docs/RESULTS.md). Classic RL and sanity checks:

| Experiment | Result |
|---|---|
| PPO CartPole, 150k steps, greedy eval (max 500) | **487.4** (seed 0), **455.3** (seed 1) |
| PPO Trading env, 400k steps, greedy eval return | **14.9** vs buy-and-hold 9.6, momentum 0.3, flat 0.0, random -11.0 |
| Oracle SQL agent (sanity check for the verifier) | 100% on held-out tasks |

## Docs

- [`docs/HABITS.md`](docs/HABITS.md): what a correct grader can still teach, the planned experiment, related work
- [`docs/AUDIT.md`](docs/AUDIT.md): audit your own environment
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): system design, data flow, scaling plan
- [`docs/RESULTS.md`](docs/RESULTS.md): experiment log and ablation plan
- [`docs/INTERVIEW.md`](docs/INTERVIEW.md): design decisions and trade-offs, written up for discussion
