#!/bin/bash
# Does repairing the training tasks stop GRPO from keeping a wrong habit? (docs/HABITS.md)
# 2 training sets x 3 seeds, Qwen3.5-2B, all from the same SFT adapter. Each job trains 38 steps and then runs both evals.
# Workers take jobs from one list, so no GPU waits while work is left. Safe to run again: finished stages are skipped and
# an interrupted training run continues from its last checkpoint.
#
#   SFT=runs/sft-2b/final GPUS="0 1" SESSION_END=$(date -d '+5 hours' +%s) bash hpc/habits_experiment.sh
#
# DATA=spider runs the same comparison on public questions (docs/PUBLIC_SQL.md): spider against spider_fixed. It needs
# CRUCIBLE_SQL_DIR, and both arms are tested on the repaired Spider test questions and on BIRD.
set -u
cd "$(dirname "$0")/.." || exit 1
MODEL=${MODEL:-models/qwen3.5-2b-text}; SFT=${SFT:?path of the SFT adapter}; GPUS=${GPUS:-0}; END=${SESSION_END:?}
STEPS=${STEPS:-38}; PY=${PY:-python}; D=runs/.habits; JOBS=${JOBS:-"fixed:0 plain:0 fixed:1 plain:1 fixed:2 plain:2"}
DATA=${DATA:-crucible}; TAG=; SEQ=4096; ENVS=sql,code,math,market
[ $DATA = spider ] && { TAG=spider-; SEQ=8192; ENVS=spider_fixed,bird; : ${CRUCIBLE_SQL_DIR:?}; }
mkdir -p $D results logs
rm -rf $D/*.claim  # left behind by a session that was cut off
say() { echo "$(date -u +%T) $*"; }

job() { # job <arm> <seed> <gpu>
  local arm=$1 seed=$2 name=habits-2b-$TAG$1-s$2 cfg=configs/grpo_qwen35_2b.yaml
  local out=results/qwen35_2b_grpo_${TAG/-/_}${arm}_seed$2 adapter=runs/$name/checkpoints/final
  local more=()
  export CUDA_VISIBLE_DEVICES=$3
  [ $arm = fixed ] && cfg=configs/grpo_qwen35_2b_fixed.yaml
  [ $DATA = spider ] && { more=("env_weights={spider: 1.0}"); [ $arm = fixed ] && more=("env_weights={spider_fixed: 1.0}"); }
  if [ ! -e $D/$name.trained ]; then
    say "GPU $3: train $name"
    $PY -m crucible.cli train-grpo --config $cfg --set run_name=$name seed=$seed steps=$STEPS init_adapter=$SFT \
      model=$MODEL save_every=5 eval_every=0 stop_at=$((END-600)) "${more[@]}" >> logs/$name.log 2>&1 || return 1
    # stop_at also ends a run cleanly, so check that it really got to the last step
    tail -1 runs/$name/metrics.jsonl | grep -q "\"step\": $STEPS\b" || { say "$name stopped early"; return 1; }
    touch $D/$name.trained
  fi
  local k
  for k in 1:greedy:0 8:pass8:0.8; do
    local tag=${k#*:}; tag=${tag%:*}
    [ -e $D/$name.$tag ] && continue
    [ $(date +%s) -gt $((END-900)) ] && { say "no time left for $name $tag"; return 1; }
    say "GPU $3: eval $name $tag"
    $PY -m crucible.cli eval --model $MODEL --adapter $adapter --backend vllm --envs $ENVS --n 200 \
      --max-seq-len $SEQ --difficulty 2 --k ${k%%:*} --temperature ${k##*:} --out ${out}_$tag.json >> logs/$name.log 2>&1 || return 1
    touch $D/$name.$tag
  done
  say "GPU $3: finished $name"
}

worker() {
  local j
  for j in $JOBS; do
    [ -e $D/habits-2b-$TAG${j%:*}-s${j#*:}.pass8 ] && continue
    mkdir $D/${j/:/-}.claim 2>/dev/null || continue  # mkdir is atomic: one worker gets the job
    job ${j%:*} ${j#*:} $1 || say "GPU $1: ${j} is not complete, see logs/habits-2b-$TAG${j%:*}-s${j#*:}.log"
  done
}

for g in $GPUS; do worker $g & done
wait
files=$(ls results/qwen35_2b_grpo_${TAG/-/_}{plain,fixed}_seed*_pass8.json 2>/dev/null)
[ -n "$files" ] && $PY -m crucible.cli diagnose $files --json runs/habits_experiment_$DATA.json
