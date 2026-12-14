# source runpod/env.sh
source /workspace/venv/bin/activate
export UV_CACHE_DIR=/workspace/uv_cache HF_HOME=/workspace/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
