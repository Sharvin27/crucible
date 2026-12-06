# Interview notes

## 30-second pitch

> "Crucible is an RL-environment platform for LLM agents, the product category startups like HUD and Polymath sell
> to labs. It generates verifiable, multi-turn tool-use tasks (SQL analytics, code repair, math, portfolio
> allocation) and serves them over an API. I wrote the training stack from scratch to use them: PPO, GRPO with the
> DAPO and Dr. GRPO fixes, rejection-sampling SFT, DPO and a reward model. I trained Qwen on an A100 at NYU with
> vLLM rollouts, plus a React dashboard for tracking runs and inspecting trajectories."

## Questions you should be ready for

**Why GRPO and not PPO for the LLM?** PPO needs a value model the size of the policy, and value estimates on sparse,
end-of-episode rewards are poor. GRPO uses the group mean as a Monte Carlo baseline: no critic, half the memory.
I still implemented PPO + GAE for the classic envs to show the difference.

**What is the loss exactly?** Per token: `-min(r·A, clip(r, 1-ε_low, 1+ε_high)·A)` (+ `β·k3-KL`), where
`r = π/π_old` and `A` is the group-normalised trajectory reward, applied only to policy tokens. Aggregation is
token-mean over the whole optimizer batch, so micro-batching doesn't change the objective (there is a unit test).

**Why clip-higher?** A symmetric clip caps how much a low-probability token can be up-weighted, which speeds up
entropy collapse. With ε_high = 0.28 rare good actions can grow (DAPO).

**Why token-mean and not seq-mean?** Seq-mean gives each token in a long sequence less weight. Wrong answers that
ramble then get penalised less per token, and response length drifts. Dr. GRPO also removes std normalisation,
which up-weights groups that are nearly all-correct or all-wrong.

**How do you know the policy isn't hacking the reward?** Hidden tests, a nonce-protected sandbox, AST checks and
`rollout/hack_rate` on the dashboard. Example: the SQL env flags "answered without querying" as a guess rather
than a verified solution.

**Multi-turn masking pitfalls?** (1) Re-tokenising decoded text changes the token ids. (2) Training on
observation tokens teaches the model to hallucinate tool outputs. (3) A missing EOS means the model never learns to
stop. All three are handled in `rollout.py` and tested in `test_multiturn_rollout_token_masks`.

**vLLM vs trainer logprobs?** They differ (bf16 kernels, sampling). Treat vLLM as the behaviour policy and apply
truncated importance sampling with `min(π_old/π_vllm, 2)`.

**How would you scale it?** Async rollouts with bounded staleness, env servers behind a load balancer, FSDP for full
fine-tuning, NCCL weight sync, microVM sandboxes. See `ARCHITECTURE.md`.

**What would you do differently / what failed?** Fill this in with real observations from the A100 runs, for
example "entropy collapsed by step 120 without clip-higher" or "SFT warm start halved steps-to-50%". Real failure
stories carry more weight in an interview than anything else in this document.

## Job requirements this project covers

- LLM fine-tuning: LoRA SFT, RL (GRPO), preference optimisation (DPO), reward modelling
- Classic RL: PPO, GAE, vectorised envs, numeric environments
- Evaluation: held-out splits, pass@k, contamination-safe procedural tasks, ablations
- Inference: vLLM, LoRA hot-swap, batching, KV-cache-aware generation
- Systems: FastAPI, SQLAlchemy/Postgres, WebSockets, Docker, CI, Slurm/HPC, sandboxing
- Frontend: React + TypeScript dashboard with live charts
- Safety: reward hacking, sandbox escape, API auth
