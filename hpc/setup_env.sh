#!/bin/bash
# One-time setup on NYU HPC (Greene / Torch). Run from a login node:  bash hpc/setup_env.sh
# Creates a Singularity overlay with a conda env containing Crucible + CUDA wheels, under $SCRATCH.
set -euo pipefail
: "${SCRATCH:?SCRATCH must be set}"
ENV_DIR=$SCRATCH/crucible_env
OVERLAY=$ENV_DIR/overlay-25GB-500K.ext3
SIF=${CRUCIBLE_SIF:-/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif}
mkdir -p "$ENV_DIR" "$SCRATCH/hf_cache"

if [ ! -f "$OVERLAY" ]; then
  cp /scratch/work/public/overlay-fs-ext3/overlay-25GB-500K.ext3.gz "$ENV_DIR/"
  gunzip "$OVERLAY.gz"
fi

singularity exec --overlay "$OVERLAY":rw "$SIF" /bin/bash <<'INNER'
set -euo pipefail
if [ ! -d /ext3/miniforge3 ]; then
  wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/mf.sh
  bash /tmp/mf.sh -b -p /ext3/miniforge3
fi
cat > /ext3/env.sh <<'ENVSH'
#!/bin/bash
source /ext3/miniforge3/etc/profile.d/conda.sh
conda activate crucible
export HF_HOME=$SCRATCH/hf_cache
export TOKENIZERS_PARALLELISM=false
ENVSH
source /ext3/miniforge3/etc/profile.d/conda.sh
conda create -y -n crucible python=3.11 || true
conda activate crucible
pip install -U pip
pip install "vllm>=0.6" "transformers>=4.45" "peft>=0.12" accelerate datasets wandb
pip install flash-attn --no-build-isolation || echo "flash-attn build failed; set attn_impl: sdpa"
pip install -e "$HOME/crucible[server,dev]"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
INNER
echo "Environment ready: $OVERLAY"
