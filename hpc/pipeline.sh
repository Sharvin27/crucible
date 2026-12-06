#!/bin/bash
# Full pipeline with Slurm job dependencies:  bash hpc/pipeline.sh
#   baseline eval -> teacher traces -> SFT -> GRPO -> final eval (+ Dr.GRPO ablation in parallel)
set -euo pipefail
cd "$(dirname "$0")/.."
B=$(sbatch --parsable hpc/eval.sbatch Qwen/Qwen2.5-1.5B-Instruct "" base)
T=$(sbatch --parsable hpc/collect_teacher.sbatch)
S=$(sbatch --parsable --dependency=afterok:$T hpc/train_sft.sbatch)
G=$(sbatch --parsable --dependency=afterok:$S hpc/train_grpo.sbatch configs/grpo_sql.yaml \
     "init_adapter=\$(ls -d runs/sft-*/final | tail -1)" run_name=grpo-sql-main)
A=$(sbatch --parsable hpc/train_grpo.sbatch configs/grpo_ablation_drgrpo.yaml)
E=$(sbatch --parsable --dependency=afterok:$G hpc/eval.sbatch Qwen/Qwen2.5-1.5B-Instruct runs/grpo-sql-main/checkpoints/final grpo)
echo "submitted: base=$B teacher=$T sft=$S grpo=$G ablation=$A eval=$E"
