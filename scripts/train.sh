#!/bin/bash
# Fine-tune the Stage 1 extractor with LoRA.
# Usage: ./scripts/train.sh <hf_model_id> <train_size>
# Output: results/train/stage1/<model>/<train_size>
# Training options can be set with environment variables (see train.py).
# Gemma and MedGemma require HF_TOKEN.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
MODEL="${1:?usage: ./scripts/train.sh <hf_model_id> <train_size>}"; SIZE="${2:?train_size is required}"
OUT="results/train/stage1/${MODEL//\//_}/$SIZE"
[[ -f "$OUT/training_manifest.json" ]] && grep -q '"status": "complete"' "$OUT/training_manifest.json" && { echo "(skip) $OUT is complete"; exit 0; }
rm -rf "$OUT"      # train.py requires an empty output directory
"${PY:-python}" train.py --data_file "${DATA_FILE:-data/train.csv}" --output_path "$OUT" --model_name_or_path "$MODEL" \
    --prompt_version "${PROMPT_VERSION:-stage1}" --train_size "$SIZE" --epochs "${EPOCHS:-3}" --learning_rate "${LEARNING_RATE:-2e-4}" \
    --batch_size "${BATCH_SIZE:-1}" --gradient_accumulation_steps "${GRAD_ACCUM:-8}" --lora_r "${LORA_R:-16}" --lora_alpha "${LORA_ALPHA:-32}" \
    --max_length "${MAX_LENGTH:-4096}" --dtype "${DTYPE:-bfloat16}" --seed "${SEED:-777}" ${DROP_OVERLONG:+--drop_overlong} ${EXTRA_TRAIN_ARGS:-} --trust_remote_code
