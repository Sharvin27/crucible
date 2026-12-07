# source hpc/activate.sh   -> activates the crucible env with caches on scratch
SCRATCH=${SCRATCH:-/scratch/$USER}
source "$SCRATCH/miniforge3/etc/profile.d/conda.sh"
conda activate crucible
export HF_HOME=$SCRATCH/hf_cache PIP_CACHE_DIR=$SCRATCH/pip_cache TOKENIZERS_PARALLELISM=false
# keep vLLM / torch.compile / triton / flashinfer caches off the small home quota
export XDG_CACHE_HOME=$SCRATCH/.cache VLLM_CACHE_ROOT=$SCRATCH/.cache/vllm TRITON_CACHE_DIR=$SCRATCH/.cache/triton
