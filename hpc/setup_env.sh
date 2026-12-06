#!/bin/bash
# One-time setup on NYU HPC (works on Jupyter/OOD nodes and burst GPU nodes; no root, no container needed).
# Usage (from the repo root):  bash hpc/setup_env.sh
# Installs Miniforge + a "crucible" conda env under $SCRATCH (home quota is too small for CUDA wheels).
set -euo pipefail
SCRATCH=${SCRATCH:-/scratch/$USER}
REPO=$(cd "$(dirname "$0")/.." && pwd)
MF=$SCRATCH/miniforge3
export PIP_CACHE_DIR=$SCRATCH/pip_cache
mkdir -p "$SCRATCH/hf_cache" "$PIP_CACHE_DIR"

if [ ! -d "$MF" ]; then
  wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O "$SCRATCH/mf.sh"
  bash "$SCRATCH/mf.sh" -b -p "$MF" && rm "$SCRATCH/mf.sh"
fi
source "$MF/etc/profile.d/conda.sh"
[ -d "$MF/envs/crucible" ] || conda create -y -n crucible python=3.11
conda activate crucible
pip install -U pip
pip install vllm                     # brings a matching CUDA build of torch + transformers
pip install "peft>=0.12" accelerate datasets wandb
pip install -e "$REPO[server,dev]"
python - <<'PY'
import torch, transformers, vllm
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU on this node")
print("transformers", transformers.__version__, "| vllm", vllm.__version__)
PY
echo "OK. Activate later with: source hpc/activate.sh"
