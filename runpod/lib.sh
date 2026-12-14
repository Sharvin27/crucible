# Shared stages for the Phase A pipelines; sourced by phase_a.sh (4 GPUs) and phase_a_1gpu.sh.
set -euo pipefail
source runpod/env.sh
M=Qwen/Qwen2.5-1.5B-Instruct
TEACHER=${TEACHER:?set TEACHER to a Hugging Face model id}
if [ "${SMOKE:-0}" = 1 ]; then
  RUNS=runs_smoke; RES=results/smoke; DATA=data/smoke.jsonl; N_TASKS=64; EVAL_N=8; MIN_TRACES=1
  EXTRA="steps=3 tasks_per_step=8 eval_every=2 eval_tasks=4 save_every=1"; SFT_EXTRA="batch_size=8"
else
  RUNS=runs; RES=results; DATA=data/sft_teacher.jsonl; N_TASKS=${N_TASKS:-4000}; EVAL_N=200; MIN_TRACES=1000
  EXTRA="${GRPO_EXTRA:-}"; SFT_EXTRA=""
fi
DONE=$RUNS/.done
mkdir -p "$DONE" "$RES" data logs
TAG=""; [ "$RUNS" = runs_smoke ] && TAG=smoke-

stage() {  # stage <name> <gpus> <command...>: skip if done, log to logs/<name>.log
  local name=$1 gpus=$2; shift 2
  [ -e "$DONE/$name" ] && { echo "skip $name"; return 0; }
  echo "$(date -u +%T) start $name (gpu $gpus)"
  CUDA_VISIBLE_DEVICES=$gpus "$@" > "logs/$TAG$name.log" 2>&1 || { echo "$(date -u +%T) FAILED $name"; return 1; }
  touch "$DONE/$name"; echo "$(date -u +%T) done $name"
}
evals() {  # evals <tag> [adapter]
  local a=(--model $M --backend vllm --n $EVAL_N --difficulty 2); [ -n "${2:-}" ] && a+=(--adapter "$2")
  crucible eval "${a[@]}" --k 1 --out "$RES/$1_greedy.json" || return 1
  crucible eval "${a[@]}" --k 8 --temperature 0.8 --out "$RES/$1_pass8.json"
}
teacher() {
  vllm serve "$TEACHER" --port 8000 --tensor-parallel-size "${TEACHER_TP:-1}" --max-model-len 6144 --gpu-memory-utilization 0.92 \
    > "logs/${TAG}vllm_teacher.log" 2>&1 &
  local pid=$!
  trap "kill $pid 2>/dev/null; wait $pid 2>/dev/null; trap - RETURN" RETURN  # frees the GPU(s) before SFT
  until curl -sf localhost:8000/v1/models > /dev/null; do kill -0 $pid || return 1; sleep 5; done
  export TEACHER_BASE_URL=http://localhost:8000/v1 TEACHER_MODEL=$TEACHER TEACHER_CONCURRENCY=96
  crucible eval --model $M --backend api --n $EVAL_N --difficulty 2 --out "$RES/teacher_greedy.json" || return 1
  # seed block 7 is used by no GRPO run (they use seeds 0 and 1)
  crucible collect-sft --config configs/runpod_sft_1p5b.yaml --set data=$DATA --teacher $M --backend api \
    --seed 7 --n-tasks "$N_TASKS" --samples 2 || return 1
  [ "$(wc -l < $DATA)" -ge "$MIN_TRACES" ] || { echo "too few verified traces"; return 1; }
}
grpo() {  # grpo <run_name> [key=value ...]
  local name=$1; shift
  crucible train-grpo --config configs/runpod_grpo_1p5b.yaml --set run_name=$name output_dir=$RUNS stop_at=$STOP_AT $EXTRA "$@"
}
export -f evals teacher grpo
export M TEACHER RUNS RES DATA N_TASKS EVAL_N MIN_TRACES EXTRA TAG
