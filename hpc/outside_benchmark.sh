#!/bin/bash
# Outside benchmark: the base, SFT and GRPO models at 2B and 9B, none of which saw Spider or BIRD in training, on
# 200 Spider test questions (shipped databases) and 200 BIRD dev questions; one greedy try and 8 sampled tries each.
# Runs in the clone that holds the Spider and BIRD data (hpc/spider_prep.sh). One worker per GPU; re-running skips
# finished evaluations.
#
#   CRUCIBLE_SQL_DIR=$PWD/data GPUS="0 1" SESSION_END=$(date -d '+3 hours' +%s) bash hpc/outside_benchmark.sh
set -u
S=${SCRATCH:-/scratch/$USER}; END=${SESSION_END:?}; GPUS=${GPUS:-0}; PY=${PY:-python}; : ${CRUCIBLE_SQL_DIR:?}
M2=${M2:-models/qwen3.5-2b-text}; M9=${M9:-$S/models/qwen3.5-9b-text}
SFT2=${SFT2:-$S/crucible_rp/runs/sft-2b/final}; GRPO2=${GRPO2:-$S/crucible_rp/runs/grpo-2b-main/checkpoints/step_38}
SFT9=${SFT9:-$S/crucible_9b/runs/sft-9b/final}; GRPO9=${GRPO9:-$S/crucible_9b/runs/grpo-9b-main/checkpoints/final}
D=runs/.outside; mkdir -p $D results logs; rm -rf $D/*.claim
say() { echo "$(date -u +%T) $*"; }

# name:model:adapter ("-" = none); the 9B jobs come first so the long ones are not left for the end
JOBS="9b_grpo:$M9:$GRPO9 9b_sft:$M9:$SFT9 9b_base:$M9:- 2b_grpo:$M2:$GRPO2 2b_sft:$M2:$SFT2 2b_base:$M2:-"

job() { # job <name> <model> <adapter> <gpu>
  local name=$1 model=$2 adapter=$3 k tag more=()
  [ $adapter != - ] && more=(--adapter $adapter)
  for k in 1:greedy:0 8:pass8:0.8; do
    tag=${k#*:}; tag=${tag%:*}
    [ -e $D/$name.$tag ] && continue
    [ $(date +%s) -gt $((END-900)) ] && { say "no time left for $name $tag"; return 1; }
    say "GPU $4: eval $name $tag"
    CUDA_VISIBLE_DEVICES=$4 $PY -m crucible.cli eval --model $model "${more[@]}" --backend vllm --envs spider,bird \
      --n 200 --max-seq-len 8192 --difficulty 2 --k ${k%%:*} --temperature ${k##*:} \
      --out results/outside_qwen35_${name}_$tag.json >> logs/outside_$name.log 2>&1 || return 1
    touch $D/$name.$tag
  done
  say "GPU $4: finished $name"
}

worker() {
  local j
  for j in $JOBS; do
    local name=${j%%:*} rest=${j#*:}
    [ -e $D/$name.pass8 ] && continue
    mkdir $D/$name.claim 2>/dev/null || continue  # mkdir is atomic: one worker gets the job
    job $name ${rest%%:*} ${rest#*:} $1 || say "GPU $1: $name is not complete, see logs/outside_$name.log"
  done
}

for g in $GPUS; do worker $g & done
wait
say "all done"
