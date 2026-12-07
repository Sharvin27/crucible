#!/bin/bash
#SBATCH --job-name=crucible-grpo
#SBATCH --gpus-per-node=1
## same request as OOD Jupyter (heavier --mem/--cpus requests never finished booting on burst); the partition gives the whole node
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
## Account/partition come from env: export SBATCH_ACCOUNT=<acct> SBATCH_PARTITION=c12m85-a100-1
# Usage: sbatch hpc/train_grpo.sbatch configs/grpo_sql.yaml [key=value ...]
set -euo pipefail
mkdir -p logs
source hpc/common.sh
CONFIG=${1:-configs/grpo_sql.yaml}; shift || true
nvidia-smi
# Optional: stream metrics to a Crucible server you run elsewhere (e.g. laptop via ssh -R tunnel):
#   export CRUCIBLE_SERVER=http://localhost:8080
in_env "crucible train-grpo --config $CONFIG --set run_name=${SLURM_JOB_NAME}-${SLURM_JOB_ID} $*"
