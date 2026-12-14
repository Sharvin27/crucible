#!/bin/bash
# One-time pod setup (CUDA 13 host). Usage, from the repo root: bash runpod/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || pip install -q uv
export UV_CACHE_DIR=/workspace/uv_cache   # container disk is small and wiped on restart
[ -d /workspace/venv ] || uv venv --python 3.11 /workspace/venv
source runpod/env.sh
uv pip install "vllm==0.34.*" "peft>=0.12" accelerate datasets   # vLLM brings its matching torch + transformers
uv pip install -e ".[server,dev]"
python -c "import torch, vllm, transformers as t; print(torch.__version__, vllm.__version__, t.__version__, torch.cuda.device_count(), 'GPUs')"
