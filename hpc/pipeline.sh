#!/bin/bash
# Full pipeline with Slurm job dependencies:  bash hpc/pipeline.sh
#   baseline eval | teacher traces -> SFT -> {GRPO main, Dr.GRPO ablation} -> evals
# Both GRPO runs start from the same SFT adapter (base Qwen-1.5B scores ~0 on SQL, so GRPO from base gets no signal)
# and checkpoint every 25 steps; a requeued job resumes from its newest checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
SFT='init_adapter=$(ls -d runs/sft-*/final | tail -1)'
B=$(sbatch --parsable hpc/eval.sbatch Qwen/Qwen2.5-1.5B-Instruct "" base)
T=$(sbatch --parsable hpc/collect_teacher.sbatch)
S=$(sbatch --parsable --dependency=afterok:$T hpc/train_sft.sbatch)
G=$(sbatch --parsable --dependency=afterok:$S hpc/train_grpo.sbatch configs/grpo_sql.yaml \
     "$SFT" run_name=grpo-sql-main save_every=25)
A=$(sbatch --parsable --dependency=afterok:$S hpc/train_grpo.sbatch configs/grpo_ablation_drgrpo.yaml \
     "$SFT" run_name=grpo-sql-drgrpo save_every=25)
E=$(sbatch --parsable --dependency=afterok:$G hpc/eval.sbatch Qwen/Qwen2.5-1.5B-Instruct runs/grpo-sql-main/checkpoints/final grpo)
EA=$(sbatch --parsable --dependency=afterok:$A hpc/eval.sbatch Qwen/Qwen2.5-1.5B-Instruct runs/grpo-sql-drgrpo/checkpoints/final drgrpo)
echo "submitted: base=$B teacher=$T sft=$S grpo=$G ablation=$A eval=$E eval_ablation=$EA" | tee -a logs/submitted.txt
