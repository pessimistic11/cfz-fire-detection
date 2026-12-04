#!/usr/bin/env bash
# Launch one frozen Qwen mixed_pilot_v1 seed. Use MAX_STEPS=20 for smoke,
# then MAX_STEPS=0 for the full two-epoch run in a new RUN_ID.
set -euo pipefail

SEED="${SEED:?SEED env var required}"
RUN_ID="${RUN_ID:?RUN_ID env var required}"
MAX_STEPS="${MAX_STEPS:-0}"

PY=/usr/local/miniconda3/bin/python3.13
TRAIN_SCRIPT=/root/fire_project/scripts/qwen2vl_lora_train_v2.py
MANIFEST=/root/fire_project/data/training/qwen_mixed_pilot_v1_20260813/manifest.jsonl
OFFICIAL_ROOT=/root/data/fire_yolo/images/train
INDOOR_ROOT=/root/data/indoor_v2_20260810/train
EVAL_MANIFEST=/root/fire_project/data/derived/fire_yolo_val/manifest.csv
EVAL_IMAGES=/root/data/fire_yolo/images/val
MODEL=/root/hf_cache/qwen2vl_2b
OUTPUT_DIR=/root/runs/$RUN_ID
LOG=/root/runs/$RUN_ID.log
PID_FILE=/root/runs/$RUN_ID.pid
EXIT_CODE_FILE=/root/runs/$RUN_ID.exit_code

mkdir -p /root/runs

for path in "$PY" "$TRAIN_SCRIPT" "$MANIFEST" "$EVAL_MANIFEST" "$MODEL"; do
  test -e "$path" || { echo "MISSING_REQUIRED_PATH=$path" >&2; exit 10; }
done
for path in "$OFFICIAL_ROOT" "$INDOOR_ROOT" "$EVAL_IMAGES"; do
  test -d "$path" || { echo "MISSING_REQUIRED_DIR=$path" >&2; exit 11; }
done
for path in "$OUTPUT_DIR" "$LOG" "$PID_FILE" "$EXIT_CODE_FILE"; do
  test ! -e "$path" || { echo "REFUSE_EXISTING_PATH=$path" >&2; exit 12; }
done

cd /root/fire_project
"$PY" -m scripts.qwen_multisource_precheck \
  --manifest "$MANIFEST" \
  --source-root official_train="$OFFICIAL_ROOT" \
  --source-root indoor="$INDOOR_ROOT" \
  --json > "/root/runs/$RUN_ID.precheck.json"

setsid bash -c "
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nohup $PY -u $TRAIN_SCRIPT \\
  --manifest $MANIFEST \\
  --source-root official_train=$OFFICIAL_ROOT \\
  --source-root indoor=$INDOOR_ROOT \\
  --output-dir $OUTPUT_DIR \\
  --model $MODEL --cache-dir /root/hf_cache \\
  --epochs 2 --max-steps $MAX_STEPS \\
  --batch-size 1 --grad-accum 4 --lr 2e-5 --seed $SEED \\
  --lora-rank 16 --lora-alpha 32 --max-pixels 51200 \\
  --use-4bit --neftune-noise-alpha 0 \\
  --eval-manifest $EVAL_MANIFEST --eval-images-dir $EVAL_IMAGES \\
  --eval-filter-split val --eval-every-epochs 1 \\
  --early-stop-patience 1 --early-stop-min-delta 0.003 \\
  --collapse-min-positive-rate 0.05 --collapse-max-positive-rate 0.95 \\
  > $LOG 2>&1 < /dev/null &
pid=\$!
printf '%s\n' \"\$pid\" > $PID_FILE
wait \"\$pid\"
code=\$?
printf '%s\n' \"\$code\" > $EXIT_CODE_FILE
exit \"\$code\"
" > "$LOG.launcher.out" 2>&1 < /dev/null &

echo "LAUNCHED RUN_ID=$RUN_ID SEED=$SEED MAX_STEPS=$MAX_STEPS PID_FILE=$PID_FILE"
