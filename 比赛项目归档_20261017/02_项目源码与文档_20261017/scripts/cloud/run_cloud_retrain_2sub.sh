#!/usr/bin/env bash
# G3 wrapper: override PROJECT_DIR + use yolo CLI (arg=value syntax).
# Mirrors scripts/cloud/run_yolo11n_seed_single.sh but writes to /root/runs
# and invokes /usr/local/miniconda3/bin/yolo directly (the ultralytics CLI
# wrapper installed alongside ultralytics 8.4.78; 'python -m ultralytics'
# does NOT work because the package has no __main__.py).
set -euo pipefail
ROOT_SEED="${1:?seed required}"
DATASET_TAG="${2:-fire_yolo}"
YOLO_BIN="${YOLO_BIN:-/usr/local/miniconda3/bin/yolo}"
BASE_MODEL="${BASE_MODEL_PATH:-/root/yolo_dl/yolo11n.pt}"
DATA_DIR="/root/data/yolo_retrain_20260722/${DATASET_TAG}/data.yaml"

case "${ROOT_SEED}" in
  20260626) EPOCHS=50; LR0=0.01; COS_LR=""; SEED_ARG="seed=0" ;;
  *)        EPOCHS=80; LR0=0.003; COS_LR="cos_lr=True"; SEED_ARG="seed=${ROOT_SEED}" ;;
esac

NAME="yolo11n_img640_seed${ROOT_SEED}_lr003"
PROJECT_DIR="/root/runs"

test -f "$DATA_DIR" || { echo "MISSING_DATA_YAML=$DATA_DIR" >&2; exit 11; }
test -f "$BASE_MODEL" || { echo "MISSING_BASE_MODEL=$BASE_MODEL" >&2; exit 12; }
test -x "$YOLO_BIN" || { echo "MISSING_YOLO_BIN=$YOLO_BIN" >&2; exit 13; }

"$YOLO_BIN" detect train \
    data="$DATA_DIR" \
    model="$BASE_MODEL" \
    project="$PROJECT_DIR" \
    name="$NAME" \
    epochs="$EPOCHS" \
    batch=16 \
    imgsz=640 \
    lr0="$LR0" \
    lrf=0.01 \
    patience=20 \
    workers=0 \
    device="0" \
    exist_ok=True \
    amp=True \
    deterministic=True \
    $COS_LR \
    $SEED_ARG