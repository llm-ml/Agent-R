#!/usr/bin/env bash
# End-to-end Agent-R pipeline. Inputs must already be prepared.
# Usage: DS=Industrial NGPU=8 bash scripts/run_pipeline.sh [first_stage] [last_stage]
# Optional argument groups are whitespace-separated; quote executable paths separately.
set -euo pipefail
DS="${DS:?set DS, e.g. DS=Industrial}"
FIRST="${1:-1}"
LAST="${2:-8}"
NGPU="${NGPU:-8}"
PY_LLM="${PY_LLM:-python}"
PY_RECBOLE="${PY_RECBOLE:-python}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export AGENTR_METHOD_CONFIG="${AGENTR_METHOD_CONFIG:-$ROOT/configs/method.yaml}"
export PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false
RB=$ROOT/pipeline/route_bank/scripts
PL=$ROOT/pipeline/planning/scripts
CA=$ROOT/pipeline/candidate_adaptation/scripts
RR=$ROOT/pipeline/residual_ranker/scripts
CFG=$ROOT/configs/$(echo "$DS" | tr '[:upper:]' '[:lower:]').yaml
[ -f "$CFG" ] || { echo "Unsupported dataset configuration: $CFG (see README.md)" >&2; exit 1; }
TAG="${TAG:-res_${DS}}"
RECBOLE_DATA_PATH="${RECBOLE_DATA_PATH:-$ROOT/data/recbole}"

read -r -a EXEC_OPTS <<< "${EXEC_ARGS:-}"
read -r -a TRAIN_OPTS <<< "${TRAIN_ARGS:-}"
read -r -a RECBOLE_OPTS <<< "${RECBOLE_ARGS:-}"
read -r -a SEMANTIC_OPTS <<< "${SEMANTIC_ARGS:-}"
read -r -a AUX_OPTS <<< "${AUX_ARGS:-}"
read -r -a MEMORY_OPTS <<< "${MEMORY_ARGS:-}"
read -r -a PLANNER_OPTS <<< "${PLANNER_ARGS:-}"
read -r -a SPLIT_OPTS <<< "${SPLIT_ARGS:-}"
read -r -a EVAL_OPTS <<< "${EVAL_ARGS:-}"
read -r -a BANK_OPTS <<< "${BANK_ARGS:-}"

[[ "$NGPU" =~ ^[1-9][0-9]*$ ]] || { echo "NGPU must be positive" >&2; exit 1; }
[[ "$FIRST" =~ ^[1-8]$ ]] || { echo "first_stage must be between 1 and 8" >&2; exit 1; }
[[ "$LAST" =~ ^[1-8]$ ]] || { echo "last_stage must be between 1 and 8" >&2; exit 1; }
[ "$FIRST" -le "$LAST" ] || { echo "first_stage must not exceed last_stage" >&2; exit 1; }
[ "$#" -le 2 ] || { echo "Usage: run_pipeline.sh [first_stage] [last_stage]" >&2; exit 1; }
run () { [ "$1" -ge "$FIRST" ] && [ "$1" -le "$LAST" ]; }
say () { echo "[$DS] $*"; }
# Wait for every background task and propagate failures before starting dependent stages.
wait_tasks () {
  local pid status=0
  for pid in "$@"; do
    wait "$pid" || status=1
  done
  return "$status"
}

if [ ! -f "$ROOT/data/$DS/interaction.csv" ]; then
  tar -C "$ROOT/data" -xzf "$ROOT/data/$DS.tar.gz"
fi

if run 1; then
  for suffix in inter train.inter valid.inter test.inter; do
    input="$RECBOLE_DATA_PATH/$DS/$DS.$suffix"
    [ -f "$input" ] || { echo "Missing prepared input: $input (see README.md)" >&2; exit 1; }
  done
  say "stage 1: route bank"
  pids=()
  CUDA_VISIBLE_DEVICES=0 "$PY_RECBOLE" "$RB/recbole_producer.py" --ds "$DS" --model NCL --tool ncl --gpu 0 --data_path "$RECBOLE_DATA_PATH" ${RECBOLE_OPTS[@]+"${RECBOLE_OPTS[@]}"} &
  pids+=("$!")
  CUDA_VISIBLE_DEVICES=$((1 % NGPU)) "$PY_RECBOLE" "$RB/recbole_producer.py" --ds "$DS" --model DiffRec --tool diffrec --gpu 0 --data_path "$RECBOLE_DATA_PATH" ${RECBOLE_OPTS[@]+"${RECBOLE_OPTS[@]}"} &
  pids+=("$!")
  CUDA_VISIBLE_DEVICES=$((2 % NGPU)) "$PY_LLM" "$RB/build_semantic_route.py" --ds "$DS" --gpu 0 ${SEMANTIC_OPTS[@]+"${SEMANTIC_OPTS[@]}"} &
  pids+=("$!")
  CUDA_VISIBLE_DEVICES=$((3 % NGPU)) "$PY_LLM" "$RB/build_aux_routes.py" --ds "$DS" --gpu 0 ${AUX_OPTS[@]+"${AUX_OPTS[@]}"} &
  pids+=("$!")
  wait_tasks "${pids[@]}"
  "$PY_RECBOLE" "$RB/assemble_route_cache.py" --ds "$DS" ${BANK_OPTS[@]+"${BANK_OPTS[@]}"}
fi

if run 2; then
  say "stage 2: Memory Agent"
  "$PY_LLM" scripts/build_llm_user_memory.py --dataset-config "$CFG" ${MEMORY_OPTS[@]+"${MEMORY_OPTS[@]}"}
fi

if run 3; then
  say "stage 3: Planning Agent"
  "$PY_RECBOLE" "$PL/run_offline.py" --dataset "$DS" ${EXEC_OPTS[@]+"${EXEC_OPTS[@]}"}
  "$PY_RECBOLE" "$PL/stage_planner_build.py" --dataset "$DS" ${EXEC_OPTS[@]+"${EXEC_OPTS[@]}"}
  pids=()
  for ((g = 0; g < NGPU; g++)); do
    CUDA_VISIBLE_DEVICES=$g SHARD=$g NSHARDS=$NGPU "$PY_LLM" "$PL/stage_planner_llm.py" \
      --ctx "$ROOT/pipeline/planning/artifacts/planner_ctx_${DS}.pkl" \
      --out "$ROOT/pipeline/planning/artifacts/planner_delta_${DS}" --split both ${PLANNER_OPTS[@]+"${PLANNER_OPTS[@]}"} &
    pids+=("$!")
  done
  wait_tasks "${pids[@]}"
fi

if run 4; then
  say "stage 4: candidate adaptation"
  "$PY_RECBOLE" "$CA/stage1_build_planner.py" --dataset "$DS" ${EXEC_OPTS[@]+"${EXEC_OPTS[@]}"}
fi

if run 5; then
  say "stage 5: ranker data"
  "$PY_RECBOLE" "$RR/build_splits.py" --ds "$DS" ${SPLIT_OPTS[@]+"${SPLIT_OPTS[@]}"}
  "$PY_RECBOLE" "$RR/build_residual_data.py" --ds "$DS"
fi

if run 6; then
  say "stage 6: Residual Ranking Agent training"
  "$PY_LLM" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$NGPU" \
    "$RR/train_residual.py" --ds "$DS" --tag "$TAG" ${TRAIN_OPTS[@]+"${TRAIN_OPTS[@]}"}
fi

if run 7; then
  say "stage 7: dev selection"
  shopt -s nullglob
  checkpoints=("$RR/../checkpoints/$TAG"/step_*)
  [ "${#checkpoints[@]}" -gt 0 ] || { echo "No checkpoints found for $TAG" >&2; exit 1; }
  for ckpt in "${checkpoints[@]}"; do
    step="${ckpt##*/step_}"
    CUDA_VISIBLE_DEVICES=0 "$PY_LLM" "$RR/eval_residual.py" --ds "$DS" --ckpt "$ckpt" \
      --tag "${TAG}_s${step}_dev" --split dev ${EVAL_OPTS[@]+"${EVAL_OPTS[@]}"}
  done
fi

if run 8; then
  say "stage 8: test evaluation"
  selected=$("$PY_RECBOLE" "$RR/select_dev.py" --prefix "${TAG}_s")
  # The selected checkpoint path may contain spaces; the two trailing fields are scalar options.
  SEL_ALPHA="${selected##* }"
  selected="${selected% *}"
  SEL_PRIOR="${selected##* }"
  SEL_CK="${selected% *}"
  "$PY_RECBOLE" "$RR/build_test_data.py" --ds "$DS"
  CUDA_VISIBLE_DEVICES=0 "$PY_LLM" "$RR/eval_residual.py" --ds "$DS" --ckpt "$SEL_CK" \
    --tag "${TAG}_test" --split test ${EVAL_OPTS[@]+"${EVAL_OPTS[@]}"} --fixed_prior "$SEL_PRIOR" --fixed_alpha "$SEL_ALPHA"
  "$PY_RECBOLE" "$RR/evaluate_fulltest.py" --ds "$DS" --tag "${TAG}_test" --prior "$SEL_PRIOR" --alpha "$SEL_ALPHA"
fi
say "done"
