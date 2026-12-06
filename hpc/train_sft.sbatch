#!/bin/bash
#SBATCH --job-name=crucible-sft
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --gres=gpu:a100:1
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
mkdir -p logs
source hpc/common.sh
in_env "crucible train-sft --config ${1:-configs/sft_distill.yaml}"
