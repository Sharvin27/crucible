#!/bin/bash
# Phase A on a single RTX 4090, one stage after another, most important run first.
# Usage: nohup bash runpod/phase_a_1gpu.sh > logs/phase_a.log 2>&1 &
# Each GRPO run has its own time budget (hours). Finished stages are skipped on a re-run; an interrupted GRPO run
# resumes from its newest checkpoint. Compare runs of different length at the same step, not at their last step.
# SMOKE=1 runs every stage at toy size into runs_smoke/.
set -euo pipefail
cd "$(dirname "$0")/.."
export TEACHER=${TEACHER:-Qwen/Qwen2.5-14B-Instruct-AWQ} TEACHER_TP=1   # 32B-AWQ leaves no room for KV cache on 24 GB
source runpod/lib.sh

stage eval_base 0 evals base
stage teacher 0 teacher
SFT=$RUNS/sft-teacher/final
stage sft 0 crucible train-sft --config configs/runpod_sft_1p5b.yaml --set data=$DATA output_dir=$RUNS run_name=sft-teacher $SFT_EXTRA
stage eval_sft 0 evals sft $SFT

run() {  # run <hours> <tag> <run_name> [overrides]: the time budget starts when the run first starts
  local hours=$1 tag=$2 name=$3; shift 3
  [ -e "$DONE/stop_$tag" ] || python -c "import time; print(int(time.time() + $hours * 3600))" > "$DONE/stop_$tag"
  export STOP_AT=$(cat "$DONE/stop_$tag")
  stage "grpo_$tag" 0 grpo "$name" "$@" && stage "eval_$tag" 0 evals "grpo_$tag" "$RUNS/$name/checkpoints/final"
}
rc=0
run "${H_MAIN:-8}" main grpo-main init_adapter=$SFT || rc=1
run "${H_DRGRPO:-4}" drgrpo grpo-drgrpo init_adapter=$SFT loss_agg=dr-grpo adv_scale=none clip_high=0.2 || rc=1
run "${H_SEED1:-4}" seed1 grpo-seed1 init_adapter=$SFT seed=1 || rc=1
run "${H_NOSFT:-3}" nosft grpo-nosft || rc=1
echo "$(date -u +%T) phase A finished rc=$rc"; exit $rc
