#!/bin/bash
# Run inference and evaluate the generated outputs.
# Cases: both, stage1, stage2-from-stage1, stage2-from-gt, single_stage.
# Set MODEL, DATA_FILE, INPUT_COL, prompt versions, and adapter paths as needed.
# Example: MODEL=google/gemma-2-9b-it STAGE1_LORA=results/train/stage1/google_gemma-2-9b-it/900 STAGE1_TAG=lora900 ./scripts/run.sh stage1
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

MODEL="${MODEL:-google/gemma-2-9b-it}"; DATA_FILE="${DATA_FILE:-data/test_guided.csv}"; INPUT_COL="${INPUT_COL:-oph_record}"
STAGE1_VER="${STAGE1_VER:-stage1}"; STAGE2_VER="${STAGE2_VER:-stage2_guided}"; SINGLE_STAGE_VER="${SINGLE_STAGE_VER:-single_stage_compact}"; STAGE1_LORA="${STAGE1_LORA:-}"; STAGE2_LORA="${STAGE2_LORA:-}"
STAGE1_TAG="${STAGE1_TAG:-}"; STAGE1_DIR="$STAGE1_VER${STAGE1_TAG:+_$STAGE1_TAG}"; END_INDEX="${END_INDEX:-}"; SKIP_EVAL="${SKIP_EVAL:-0}"
PY="${PY:-python}"

# Prediction file locations.
STAGE1_PRED="results/stage1/$MODEL/$STAGE1_DIR/predictions.csv"
STAGE2_FROM_STAGE1_PRED="results/stage2/$MODEL/$STAGE2_VER/from_stage1-${MODEL//\//_}-$STAGE1_DIR/predictions.csv"
STAGE2_FROM_GT_PRED="results/stage2/$MODEL/$STAGE2_VER/from_gt_json/predictions.csv"

extra_args=()
[[ -n "$STAGE1_LORA" ]] && extra_args+=(--stage1_lora_path "$STAGE1_LORA")
[[ -n "$STAGE1_TAG" ]] && extra_args+=(--stage1_run_tag "$STAGE1_TAG")
[[ -n "$STAGE2_LORA" ]] && extra_args+=(--stage2_lora_path "$STAGE2_LORA")
[[ -n "$END_INDEX" ]] && extra_args+=(--end_index "$END_INDEX")

# Use the test files as references, or DATA_FILE if none are present.
score() {
    [[ "$SKIP_EVAL" == "1" ]] && return 0
    local ref=(); compgen -G "data/test_*.csv" > /dev/null || ref=(--gt_data "$DATA_FILE")
    "$PY" evaluate.py --stage "$1" --predictions "$2" ${ref[@]+"${ref[@]}"}
}

case "${1:-}" in
  both)
    shift
    "$PY" run.py --data_file "$DATA_FILE" --input_col "$INPUT_COL" --stage1_model "$MODEL" --stage1_prompt_version "$STAGE1_VER" \
        --stage2_model "$MODEL" --stage2_prompt_version "$STAGE2_VER" --stage2_input chain "${extra_args[@]}" "$@"
    score 1 "$STAGE1_PRED"; score 2 "$STAGE2_FROM_STAGE1_PRED" ;;
  stage1)
    shift
    "$PY" run.py --data_file "$DATA_FILE" --input_col "$INPUT_COL" --stage1_model "$MODEL" --stage1_prompt_version "$STAGE1_VER" "${extra_args[@]}" "$@"
    score 1 "$STAGE1_PRED" ;;
  stage2-from-stage1)
    shift
    [[ -f "$STAGE1_PRED" ]] || { echo "(!) $STAGE1_PRED not found: run './scripts/run.sh stage1' first." >&2; exit 1; }
    "$PY" run.py --stage2_model "$MODEL" --stage2_prompt_version "$STAGE2_VER" --stage2_input "$STAGE1_PRED" "${extra_args[@]}" "$@"
    score 2 "$STAGE2_FROM_STAGE1_PRED" ;;
  stage2-from-gt)
    shift
    "$PY" run.py --data_file "$DATA_FILE" --stage2_model "$MODEL" --stage2_prompt_version "$STAGE2_VER" --stage2_input gt_json "${extra_args[@]}" "$@"
    score 2 "$STAGE2_FROM_GT_PRED" ;;
  single_stage)
    shift
    "$PY" run.py --data_file "$DATA_FILE" --input_col "$INPUT_COL" --single_stage_model "$MODEL" --single_stage_prompt_version "$SINGLE_STAGE_VER" --max_model_len 8192 "$@"
    score 2 "results/single_stage/${MODEL//\//_}/$SINGLE_STAGE_VER/predictions.csv" ;;
  *) sed -n '2,11p' "$0"; exit 1 ;;
esac
