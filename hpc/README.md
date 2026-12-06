# Running on NYU HPC (A100)

Paths assume NYU's standard Singularity + overlay workflow. On the Torch cluster you may need `#SBATCH --account=...`.
Check the partitions and GPU names (`sinfo`) and adjust `--gres` if needed.

```bash
# on a login node
git clone <your-fork> ~/crucible && cd ~/crucible
bash hpc/setup_env.sh                       # ~15 min, once: miniforge + conda env (vllm, torch, peft) on $SCRATCH
export HF_TOKEN=...                         # optional, for gated models
sbatch hpc/eval.sbatch Qwen/Qwen2.5-1.5B-Instruct "" base   # sanity check: baseline numbers, ~30 min
bash hpc/pipeline.sh                        # full chain with dependencies
squeue -u $USER; tail -f logs/crucible-grpo-*.out
```

Configs are sized for `c12m85-a100-1` (12 vCPU, 85 GB RAM, 1x A100-40GB). Set account and partition once
(in `~/.bashrc`); the sbatch scripts and `pipeline.sh` pick them up from these env vars:

```bash
export SBATCH_ACCOUNT=<your_account> SBATCH_PARTITION=c12m85-a100-1
```

Budget on 1x A100-40GB:

| Stage | Wall-clock |
|---|---|
| Baseline eval (4 envs × 200 tasks, greedy + pass@8) | ~0.5 h |
| Teacher traces (32B-AWQ, 3k tasks × 4 samples) | ~3-5 h |
| SFT (2 epochs) | ~1 h |
| GRPO 300 steps (HF backend) | ~8-10 h |
| GRPO 400 steps multi-env (vLLM backend) | ~10-12 h |

Live dashboard from your laptop: run `crucible serve --port 8765` locally, then
`ssh -R 8765:localhost:8765 <login-node>`, and set `export CRUCIBLE_SERVER=http://localhost:8765` in the sbatch
script. Compute nodes often can't reach the login node, so W&B (`use_wandb: true`) is the reliable fallback.
`runs/<name>/metrics.jsonl` is always written either way.

Copy results back: `rsync -av greene:~/crucible/results/ results/` and `rsync -av greene:~/crucible/runs/ runs/`.
