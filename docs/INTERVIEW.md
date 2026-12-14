# Interview notes

## 30-second pitch

> "Crucible is an RL-environment platform for LLM agents, the product category startups like HUD and Polymath sell
> to labs. It generates verifiable, multi-turn tool-use tasks (SQL analytics, code repair, math, portfolio
> allocation) and serves them over an API. I wrote the training stack from scratch to use them: PPO, GRPO with the
> DAPO and Dr. GRPO fixes, rejection-sampling SFT, DPO and a reward model. I trained Qwen3.5 2B and 9B on A100s at NYU;
> the 9B went from 80% to 87% on held-out tasks with GRPO. Two of my runs got worse at SQL although the grader was
> correct. I traced that to a shortcut the training tasks never punished, and built an audit that finds such shortcuts
> before training."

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

**How do you know the policy isn't hacking the reward?** At first I did not. My own audit found five ways to pass the
code grader without solving the task, such as returning an object that equals everything. I moved the expected values out
of the process that runs the model's code and graded all saved answers again: no code score changed. On top of that there
are hidden tests, AST checks and `rollout/hack_rate`.

**Your grader was correct and the model still got worse. How?** Training asked for `COUNT(DISTINCT ...)` only in questions
with the word "distinct". "Use DISTINCT when the question says so" earns full reward there and fails on "how many different
orders". All 45 wrong SQL answers of one run and all 43 of another are exactly the count without DISTINCT. The other runs
did not show it. See `HABITS.md`, including what is not proven yet.

**What is new about that?** Others test graders, or repair them and retrain. I have not found work that runs known wrong
methods over the training tasks of a correct grader before training. I would say "I have not found", not "nobody has".

**Multi-turn masking pitfalls?** (1) Re-tokenising decoded text changes the token ids. (2) Training on
observation tokens teaches the model to hallucinate tool outputs. (3) A missing EOS means the model never learns to
stop. All three are handled in `rollout.py` and tested in `test_multiturn_rollout_token_masks`.

**vLLM vs trainer logprobs?** They differ (bf16 kernels, sampling). Treat vLLM as the behaviour policy and apply
truncated importance sampling with `min(π_old/π_vllm, 2)`.

**How would you scale it?** Async rollouts with bounded staleness, env servers behind a load balancer, FSDP for full
fine-tuning, NCCL weight sync, microVM sandboxes. See `ARCHITECTURE.md`.

**What failed?**
- The curriculum weights tasks by `p(1-p)`. Once the other environments were solved, it moved to the market tasks, which stay
  near 50% because they are mostly luck. Entropy fell from about 0.23 to 0.02 and the score dropped. Now each environment is
  limited to twice its configured share.
- Two seeds of the same config gave 100% and 77.5% on SQL. One run per variant is not enough to rank GRPO and Dr. GRPO.
- I first explained the 9B's SQL mistakes with the missing DISTINCT, without checking. They have another cause: it looks for
  the category in the product name.
- The 9B solved almost all training tasks after 38 steps. The tasks were too easy, so there are now levels 4 and 5.

## Job requirements this project covers

- LLM fine-tuning: LoRA SFT, RL (GRPO), preference optimisation (DPO), reward modelling
- Classic RL: PPO, GAE, vectorised envs, numeric environments
- Evaluation: held-out splits, pass@k, contamination-safe procedural tasks, ablations
- Inference: vLLM, LoRA hot-swap, batching, KV-cache-aware generation
- Systems: FastAPI, SQLAlchemy/Postgres, WebSockets, Docker, CI, Slurm/HPC, sandboxing
- Frontend: React + TypeScript dashboard with live charts
- Safety: reward hacking, sandbox escape, API auth
