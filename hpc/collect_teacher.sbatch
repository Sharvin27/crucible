#!/bin/bash
#SBATCH --job-name=crucible-teacher
#SBATCH --cpus-per-task=16
#SBATCH --mem=96GB
#SBATCH --gres=gpu:a100:1
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# Serves a large open teacher with vLLM on the same A100, then rejection-samples verified traces.
set -euo pipefail
mkdir -p logs data
source hpc/common.sh
TEACHER=${TEACHER:-Qwen/Qwen2.5-32B-Instruct-AWQ}
in_env "vllm serve $TEACHER --port 8000 --max-model-len 8192 --gpu-memory-utilization 0.9 > logs/vllm-$SLURM_JOB_ID.log 2>&1 &
  until curl -sf localhost:8000/v1/models > /dev/null; do sleep 10; done
  TEACHER_BASE_URL=http://localhost:8000/v1 TEACHER_MODEL=$TEACHER \
  crucible collect-sft --config configs/sft_distill.yaml --set data=data/sft_teacher.jsonl \
    --teacher Qwen/Qwen2.5-1.5B-Instruct --backend api --n-tasks ${N_TASKS:-3000} --samples 4"
