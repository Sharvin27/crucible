# Architecture

```
                    ┌────────────────────────── Crucible API (FastAPI) ──────────────────────────┐
  React dashboard ──┤  /api/envs/*/sessions  /api/sessions/*/step   (envs-as-a-service)        │
  (runs, traj       │  /api/runs  /metrics  /trajectories  /ws/runs/{id}  (tracking, live)       │
   viewer, play,    │  /api/jobs  (subprocess launcher)                                          │
   jobs)            └───────────────┬───────────────────────────────┬────────────────────────────┘
                                    │ SQLAlchemy (SQLite / Postgres)│ RemoteEnv (HTTP)
                                    ▼                               ▼
 ┌──────────────────────────────── Trainer process (A100) ─────────────────────────────────────────┐
 │ TaskSampler (curriculum) ─► RolloutEngine ──► Generator (HF generate | vLLM + LoRA hot-swap)    │
 │                               │   ▲  token ids in / token ids out (no re-tokenisation)          │
 │                               ▼   │                                                             │
 │                       Env.step(text) ── tools: sqlite / sandboxed python / calculator / market  │
 │                               │                                                                 │
 │            Trajectory{prompt_ids, completion_ids, loss_mask, gen_logprobs, reward, hack_flags}  │
 │                               ▼                                                                 │
 │   group advantages ─► dynamic sampling ─► GRPO loss (clip-higher, token-mean, KL k3, TIS) ─► LoRA│
 │                               │                                                                 │
 │                     Tracker ─► JSONL + Crucible server + W&B;   checkpoints ─► vLLM sync        │
 └─────────────────────────────────────────────────────────────────────────────────────────────────┘
```

## Key design decisions

**Token-exact multi-turn trajectories.** Generators take and return token ids. Each episode is a single growing
sequence, and observation tokens are computed as the chat-template delta between conversation states
(`ChatFormatter.observation_ids`). If you re-tokenise decoded text instead, the trained tokens can differ from the
sampled ones, which silently makes "on-policy" RL off-policy.

**Deterministic, procedurally generated envs.** A task is a pure function of `(seed, split, difficulty)`. The train
split is unbounded, so the policy does not memorise tasks. The test split uses other seeds and, for SQL, code and the hard
math problems, other question types and functions. Runs are reproducible, which helps debugging.

**Verifiable rewards plus hacking detection.** Rewards come from execution, never from an LLM judge. The code env
grades on hidden tests. Model code can read and change everything in the process it runs in, so that process only gets the
expressions to evaluate. The expected values stay in the parent, which does the comparison.
AST checks flag forbidden imports, special-casing of test inputs, hard-coded outputs and `__eq__` overrides.
`rollout/hack_rate` is a first-class training metric.

**Audit before training.** `crucible audit` plays scripted junk, cheats and wrong methods against an environment. A grader
that is right on every task is not enough: the set of tasks must also punish the wrong methods. See
[`HABITS.md`](HABITS.md) and [`AUDIT.md`](AUDIT.md).

**LoRA as a free reference model.** With LoRA, `model.disable_adapter()` gives the frozen base policy for the KL
term. You don't need a second copy of the model in GPU memory.

**vLLM rollout / trainer split.** vLLM generates with the latest LoRA (saved and loaded as a new `LoRARequest` each
step). vLLM and trainer logprobs differ numerically (different kernels), so we keep vLLM's sampling logprobs and
apply truncated importance sampling `min(pi_old/pi_vllm, C)`.

**Curriculum.** GRPO gets no gradient from groups that are all-correct or all-wrong. The sampler weights
env×difficulty buckets by the Bernoulli variance `p(1-p)` of their EMA success rate. Dynamic sampling then drops
any zero-variance groups that remain.

## Scaling plan (beyond one A100)

| Bottleneck | Next step |
|---|---|
| Rollout throughput | Async off-policy rollouts: vLLM workers stay N steps ahead and TIS corrects the staleness |
| Env throughput | Horizontally scaled env servers behind a load balancer (envs are CPU-bound; sessions are sticky by id) |
| Sandbox isolation | gVisor / Firecracker microVMs per code-env worker instead of rlimits |
| Full fine-tuning | FSDP2 trainer + NCCL weight broadcast to vLLM instead of LoRA hot-swap |
| Long-horizon tasks | Context folding / summarisation between turns; turn-level credit assignment |
| Tracking DB | Postgres (already supported) + metric downsampling for long runs |
