#!/bin/bash
#SBATCH --job-name=crucible-grpo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96GB
#SBATCH --gres=gpu:a100:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
## On Torch you may also need:  #SBATCH --account=<your_account>   (check `sacctmgr show assoc user=$USER`)
# Usage: sbatch hpc/train_grpo.sbatch configs/grpo_sql.yaml [key=value ...]
set -euo pipefail
mkdir -p logs
source hpc/common.sh
CONFIG=${1:-configs/grpo_sql.yaml}; shift || true
nvidia-smi
# Optional: stream metrics to a Crucible server you run elsewhere (e.g. laptop via ssh -R tunnel):
#   export CRUCIBLE_SERVER=http://localhost:8080
in_env "crucible train-grpo --config $CONFIG --set run_name=${SLURM_JOB_NAME}-${SLURM_JOB_ID} $*"
