#!/bin/bash
#SBATCH --job-name=crucible-eval
#SBATCH --gpus-per-node=1
## same request as OOD Jupyter (heavier --mem/--cpus requests never finished booting on burst); the partition gives the whole node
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
