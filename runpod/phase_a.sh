#!/bin/bash
# Phase A on 4x RTX 4090: base eval + teacher traces -> SFT -> 4 GRPO runs (one per GPU) -> final evals.
# Usage: TRAIN_HOURS=4 nohup bash runpod/phase_a.sh > logs/phase_a.log 2>&1 &
# Finished stages leave a marker in runs/.done, so re-running the script continues where it stopped.
# SMOKE=1 runs every stage at toy size (about 10 minutes) into runs_smoke/.
cd "$(dirname "$0")/.."
export TEACHER=${TEACHER:-Qwen/Qwen2.5-32B-Instruct-AWQ} TEACHER_TP=2
TRAIN_HOURS=${TRAIN_HOURS:-4}
set -euo pipefail
source runpod/lib.sh

stage teacher 0,1 teacher & T=$!
stage eval_base 2 evals base & B=$!
# The no-SFT run needs no teacher data, so it starts now. It gets the same training hours as the others.
[ -e "$DONE/stop_nosft" ] || awk "BEGIN{srand(); print srand() + int($TRAIN_HOURS*3600)}" > "$DONE/stop_nosft"
( export STOP_AT=$(cat "$DONE/stop_nosft"); stage grpo_nosft 3 grpo grpo-nosft && stage eval_nosft 3 evals grpo_nosft $RUNS/grpo-nosft/checkpoints/final ) & N=$!
wait $T; wait $B || true

SFT=$RUNS/sft-teacher/final
stage sft 0 crucible train-sft --config configs/runpod_sft_1p5b.yaml --set data=$DATA output_dir=$RUNS run_name=sft-teacher $SFT_EXTRA
[ -e "$DONE/stop_main" ] || awk "BEGIN{srand(); print srand() + int($TRAIN_HOURS*3600)}" > "$DONE/stop_main"
export STOP_AT=$(cat "$DONE/stop_main")
run() {  # run <gpu> <tag> <run_name> [overrides]
  local gpu=$1 tag=$2 name=$3; shift 3
  stage "grpo_$tag" "$gpu" grpo "$name" init_adapter=$SFT "$@" && stage "eval_$tag" "$gpu" evals "grpo_$tag" "$RUNS/$name/checkpoints/final"
}
stage eval_sft 0 evals sft $SFT
run 0 main grpo-main & P0=$!
run 1 seed1 grpo-seed1 seed=1 & P1=$!
run 2 drgrpo grpo-drgrpo loss_agg=dr-grpo adv_scale=none clip_high=0.2 & P2=$!
rc=0; for p in $P0 $P1 $P2 $N; do wait $p || rc=1; done
echo "$(date -u +%T) phase A finished rc=$rc"; exit $rc
