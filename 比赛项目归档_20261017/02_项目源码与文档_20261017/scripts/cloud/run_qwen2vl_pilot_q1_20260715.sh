#!/usr/bin/env bash
set -euo pipefail

PYTHON=/usr/local/miniconda3/bin/python3.13
TRAIN_SCRIPT=/root/scripts/qwen2vl_lora_train_v2.py
OUTPUT_DIR=/root/runs/qwen2vl_pilot_q1_no_neftune_20260715
EXIT_CODE_FILE=/root/runs/qwen2vl_pilot_q1_no_neftune_20260715.exit_code

if [[ -e "$OUTPUT_DIR" || -e "$EXIT_CODE_FILE" ]]; then
    echo "Q1 output or exit-code file already exists; refusing to overwrite." >&2
    exit 2
fi

set +e
"$PYTHON" -u "$TRAIN_SCRIPT" \
    --manifest /root/data/qwen_pilot_100_seed20260715/manifest.jsonl \
    --images-dir /root/data/images \
    --output-dir "$OUTPUT_DIR" \
    --model /root/hf_cache/qwen2vl_2b \
    --cache-dir /root/hf_cache \
    --epochs 2 \
    --batch-size 1 \
    --grad-accum 4 \
    --lr 2e-5 \
    --seed 20260715 \
    --lora-rank 16 \
    --lora-alpha 32 \
    --max-pixels 100352 \
    --use-4bit \
    --neftune-noise-alpha 0 \
    --eval-manifest /root/data/blind_val_v1/manifest.csv \
    --eval-images-dir /root/data/blind_val_v1/images \
    --eval-filter-split dev \
    --eval-every-epochs 1 \
    --early-stop-patience 1 \
    --early-stop-min-delta 0.003 \
    --collapse-min-positive-rate 0.05 \
    --collapse-max-positive-rate 0.95
code=$?
set -e

printf '%s\n' "$code" > "$EXIT_CODE_FILE"
exit "$code"
