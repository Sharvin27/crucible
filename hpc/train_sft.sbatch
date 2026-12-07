#!/bin/bash
#SBATCH --job-name=crucible-sft
#SBATCH --gpus-per-node=1
## same request as OOD Jupyter (heavier --mem/--cpus requests never finished booting on burst); the partition gives the whole node
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
mkdir -p logs
source hpc/common.sh
in_env "crucible train-sft --config ${1:-configs/sft_distill.yaml}"
