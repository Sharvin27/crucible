# Sourced by the sbatch scripts: run a command in the crucible conda env from the repo root.
REPO=${CRUCIBLE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}
in_env() {
  bash -c "cd $REPO && source hpc/activate.sh && $*"
}
