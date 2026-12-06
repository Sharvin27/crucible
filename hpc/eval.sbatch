#!/bin/bash
#SBATCH --job-name=crucible-eval
#SBATCH --cpus-per-task=8
#SBATCH --mem=48GB
#SBATCH --gres=gpu:a100:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# Usage: sbatch hpc/eval.sbatch <model> [adapter_dir] [tag]
set -euo pipefail
mkdir -p logs results
source hpc/common.sh
MODEL=${1:-Qwen/Qwen2.5-1.5B-Instruct}; ADAPTER=${2:-}; TAG=${3:-base}
ARGS="--model $MODEL --backend vllm --envs sql,code,math,market --n 200 --difficulty 2"
[ -n "$ADAPTER" ] && ARGS="$ARGS --adapter $ADAPTER"
in_env "crucible eval $ARGS --k 1 --out results/${TAG}_greedy.json && \
        crucible eval $ARGS --k 8 --temperature 0.8 --out results/${TAG}_pass8.json"
