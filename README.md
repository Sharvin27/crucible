# Crucible

**RL environments-as-a-service + a from-scratch post-training stack for LLM agents.**

Crucible is an open take on the products that YC-backed startups such as HUD (W25), Polymath (W26), EdotEnv (S26),
AfterQuery and Sepal AI sell to frontier labs. It procedurally generates verifiable, multi-turn, tool-using
environments, serves them over HTTP, and includes the full training loop that uses them:
SFT → GRPO (online RL) → DPO (offline RL) → evaluation.

![dashboard](docs/img/dashboard_runs.png)

## Why this project

As of 2025-26, labs improve agents mostly with **reinforcement learning on verifiable environments**. The environments
are the bottleneck, and a whole startup category formed around building them. This repo covers both sides:

| Layer | What's here | Where |
|---|---|---|
| **Environments** | 4 procedurally generated, deterministic, verifiable envs: SQL analyst, code repair, math+calculator, portfolio management. Unlimited train tasks, a disjoint held-out test split, and difficulty levels | `crucible/envs/` |
| **Env server** | FastAPI env sessions (`reset`/`step` over HTTP), TTL/GC, API keys, a remote env client so any trainer anywhere can roll out | `crucible/server/`, `crucible/envs/remote.py` |
| **Reward integrity** | Execution-based verifiers, a nonce-protected sandbox, hidden tests, and a reward-hacking detector logged as a metric | `crucible/rewards/`, `crucible/envs/sandbox.py` |
| **Online RL** | **GRPO written from scratch**: multi-turn rollouts, exact token masks, DAPO clip-higher, token-level loss, dynamic sampling, Dr. GRPO ablation, k3 KL to a frozen base (LoRA adapter-disable trick), truncated IS for vLLM/trainer logprob mismatch | `crucible/rl/grpo.py`, `rollout.py` |
| **Classic RL** | **PPO from scratch** (GAE, clipped value loss, KL early stop, time-limit bootstrapping) on CartPole and a regime-switching trading env | `crucible/rl/ppo.py` |
| **Curriculum** | Learnability sampler (`p(1-p)` over env×difficulty buckets) | `crucible/rl/curriculum.py` |
| **SFT / distillation** | Rejection-sampling fine-tuning on verified teacher traces (vLLM-served 32B teacher on the A100) | `crucible/sft/sft.py` |
| **Offline RL / RLHF** | DPO on preference pairs mined from GRPO groups; Bradley-Terry reward model + best-of-N | `crucible/rl/dpo.py`, `reward_model.py` |
| **Inference** | HF and **vLLM** backends with LoRA hot-swap; OpenAI-compatible teacher client | `crucible/models/` |
| **Eval** | Held-out split, unbiased pass@k, per-env tool-use and hack-rate breakdowns | `crucible/eval/harness.py` |
| **MLOps** | Tracker (JSONL + server + W&B), live WebSocket metric streaming, a job launcher, Docker/Postgres, CI | `crucible/tracking.py`, `Dockerfile`, `.github/` |
| **Frontend** | React + TS dashboard: compare runs, view trajectories, play any env as a human, launch jobs | `web/` |
| **HPC** | Slurm + Singularity pipeline for NYU HPC A100s with job dependencies | `hpc/` |

## Quickstart (CPU, about 5 minutes)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[server,dev]"
pytest                                                 # 30 tests: envs, sandbox, GRPO/PPO/DPO math, rollouts, API

crucible list-envs
crucible play sql --seed 3 --difficulty 2              # act as the agent yourself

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

The numbers below were measured in this repo. A100 results are filled in by `hpc/pipeline.sh`. See [`docs/RESULTS.md`](docs/RESULTS.md).

| Experiment | Result |
|---|---|
| PPO CartPole, 150k steps, greedy eval (max 500) | **487.4** (seed 0), **455.3** (seed 1) |
| PPO Trading env, 400k steps, greedy eval return | **14.9** vs buy-and-hold 9.6, momentum 0.3, flat 0.0, random -11.0 |
| Oracle SQL agent (sanity check for the verifier) | 100% on held-out tasks |
| GRPO Qwen2.5-1.5B on SQL / multi-env | *pending A100 run* (`hpc/pipeline.sh`) |

## Docs

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): system design, data flow, scaling plan
- [`docs/RESULTS.md`](docs/RESULTS.md): experiment log and ablation plan
- [`docs/INTERVIEW.md`](docs/INTERVIEW.md): design decisions and trade-offs, written up for discussion
