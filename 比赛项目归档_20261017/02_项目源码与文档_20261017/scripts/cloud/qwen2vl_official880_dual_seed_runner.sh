#!/usr/bin/env bash
# qwen2vl_official880_dual_seed_runner.sh
# 880 dual-seed long-run runner template — wraps seed-specific launch logic.
# Use by setting SEED and RUN_ID env vars, then invoke as:
#   SEED=20260721 RUN_ID=qwen2vl_official880_seed20260721 bash qwen2vl_official880_dual_seed_runner.sh
#
# Changes vs smoke runner:
# - max_steps=0 (full training); epochs=2 (PLAN §2)
# - launcher wrapped in setsid bash so SSH channel close cannot kill launchpad
# - eval enabled (--eval-every-epochs 1, --early-stop-patience 1)
# - exit_code written by inner nohup launcher sub-shell

set -euo pipefail
SEED="${SEED:?SEED env var required}"
RUN_ID="${RUN_ID:?RUN_ID env var required}"

PY=/usr/local/miniconda3/bin/python3.13
TRAIN_SCRIPT=/root/scripts/qwen2vl_lora_train_v2.py
MANIFEST=/root/data/qwen_official880_seed${SEED}/manifest.jsonl
EVAL_MANIFEST=/root/data/fire_yolo_val/manifest.csv
IMAGES_DIR=/root/data/images
OUTPUT_DIR=/root/runs/$RUN_ID
EXIT_CODE_FILE=/root/runs/$RUN_ID.exit_code
LOG=/root/runs/$RUN_ID.log
PID_FILE=/root/runs/$RUN_ID.pid
LAUNCHER_PID_FILE=/root/runs/$RUN_ID.launcher.pid

# Defensive existence checks
test ! -e "$OUTPUT_DIR"       || { echo "REFUSE_EXISTING_OUTPUT_DIR=$OUTPUT_DIR" >&2; exit 12; }
test ! -e "$EXIT_CODE_FILE"   || { echo "REFUSE_EXISTING_EXIT_CODE" >&2; exit 12; }
test ! -e "$PID_FILE"         || { echo "REFUSE_EXISTING_PID_FILE" >&2; exit 12; }
test ! -e "$LOG"              || { echo "REFUSE_EXISTING_LOG" >&2; exit 12; }
test ! -e "$LAUNCHER_PID_FILE" || { echo "REFUSE_EXISTING_LAUNCHER_PID" >&2; exit 12; }

# Required paths
for path in "$PY" "$TRAIN_SCRIPT" "$MANIFEST" "$EVAL_MANIFEST"; do
  test -e "$path" || { echo "MISSING_REQUIRED_PATH=$path" >&2; exit 10; }
done
test -d "$IMAGES_DIR" || { echo "MISSING_IMAGES_DIR=$IMAGES_DIR" >&2; exit 11; }

# Use setsid to detach from session so SSH channel close cannot kill us.
# The inner nohup+& gives us a sub-PID we can write to PID_FILE.
setsid bash -c "
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nohup $PY -u $TRAIN_SCRIPT \
    --manifest $MANIFEST \
    --images-dir $IMAGES_DIR \
    --output-dir $OUTPUT_DIR \
    --model /root/hf_cache/qwen2vl_2b \
    --cache-dir /root/hf_cache \
    --epochs 2 \
    --max-steps 0 \
    --batch-size 1 \
    --grad-accum 4 \
    --lr 2e-5 \
    --seed $SEED \
    --lora-rank 16 \
    --lora-alpha 32 \
    --max-pixels 51200 \
    --use-4bit \
    --neftune-noise-alpha 0 \
    --eval-manifest $EVAL_MANIFEST \
    --eval-images-dir $IMAGES_DIR \
    --eval-filter-split val \
    --eval-every-epochs 1 \
    --early-stop-patience 1 \
    --early-stop-min-delta 0.003 \
    --collapse-min-positive-rate 0.05 \
    --collapse-max-positive-rate 0.95 \
    > $LOG 2>&1 < /dev/null &
inner_pid=\$!
printf '%s\n' \"\$inner_pid\" > $PID_FILE
wait \"\$inner_pid\"
echo \$? > $EXIT_CODE_FILE
" > "$LOG.launcher.out" 2>&1 < /dev/null &
launcher_pid=$!
printf '%s\n' "$launcher_pid" > "$LAUNCHER_PID_FILE"
echo "LAUNCHED_LAUNCHER_PID=$launcher_pid INNER_PID_FILE=$PID_FILE RUN_ID=$RUN_ID SEED=$SEED"
