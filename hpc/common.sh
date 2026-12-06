# Sourced by the sbatch scripts. Runs a command inside the Crucible overlay with GPU support.
ENV_DIR=$SCRATCH/crucible_env
OVERLAY=$ENV_DIR/overlay-25GB-500K.ext3
SIF=${CRUCIBLE_SIF:-/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif}
in_env() {
  singularity exec --nv --overlay "$OVERLAY":ro "$SIF" /bin/bash -c "source /ext3/env.sh && cd $HOME/crucible && $*"
}
