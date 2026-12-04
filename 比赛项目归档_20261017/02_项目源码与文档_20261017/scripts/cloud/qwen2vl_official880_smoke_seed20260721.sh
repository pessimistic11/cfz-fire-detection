#!/usr/bin/env bash
# qwen2vl_official880_smoke_seed20260721.sh
# 20-step single-stream smoke for the upcoming 880 dual-seed long run.
# Verifies --source-root wiring, 4-bit QLoRA VRAM, and a clean exit before
# we commit to the full 2-epoch dual-seed run.
#
# Run as: bash /root/scripts/qwen2vl_official880_smoke_seed20260721.sh

set -euo pipefail
RUN_ID=qwen2vl_official880_smoke_seed20260721
PY=/usr/local/miniconda3/bin/python3.13
TRAIN_SCRIPT=/root/scripts/qwen2vl_lora_train_v2.py
MANIFEST=/root/data/qwen_official880_seed20260721/manifest.jsonl
EVAL_MANIFEST=/root/data/fire_yolo_val/manifest.csv
IMAGES_DIR=/root/data/images
OUTPUT_DIR=/root/runs/$RUN_ID
EXIT_CODE_FILE=/root/runs/$RUN_ID.exit_code
LOG=/root/runs/$RUN_ID.log
PID_FILE=/root/runs/$RUN_ID.pid

# Refuse to overwrite a prior run (defensive)
test ! -e "$OUTPUT_DIR" || { echo "REFUSE_EXISTING_OUTPUT_DIR=$OUTPUT_DIR" >&2; exit 12; }
test ! -e "$EXIT_CODE_FILE" || { echo "REFUSE_EXISTING_EXIT_CODE" >&2; exit 12; }
test ! -e "$PID_FILE" || { echo "REFUSE_EXISTING_PID_FILE" >&2; exit 12; }
test ! -e "$LOG" || { echo "REFUSE_EXISTING_LOG" >&2; exit 12; }

for path in "$PY" "$TRAIN_SCRIPT" "$MANIFEST" "$EVAL_MANIFEST"; do
  test -e "$path" || { echo "MISSING_REQUIRED_PATH=$path" >&2; exit 10; }
done
test -d "$IMAGES_DIR" || { echo "MISSING_IMAGES_DIR=$IMAGES_DIR" >&2; exit 11; }

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd /root
nohup "$PY" -u "$TRAIN_SCRIPT" \
    --manifest "$MANIFEST" \
    --images-dir "$IMAGES_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --model /root/hf_cache/qwen2vl_2b \
    --cache-dir /root/hf_cache \
    --epochs 3 \
    --max-steps 20 \
    --batch-size 1 \
    --grad-accum 4 \
    --lr 2e-5 \
    --seed 20260721 \
    --lora-rank 16 \
    --lora-alpha 32 \
    --max-pixels 51200 \
    --use-4bit \
    --neftune-noise-alpha 0 \
    --eval-every-epochs 999 \
    --early-stop-patience 99 \
    --early-stop-min-delta 0.003 \
    --collapse-min-positive-rate 0.05 \
    --collapse-max-positive-rate 0.95 \
    > "$LOG" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" > "$PID_FILE"
echo "LAUNCHED_PID=$pid RUN_ID=$RUN_ID"
