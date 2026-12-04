#!/usr/bin/env bash
# Single driver that can re-train any of the 7 YOLO sub-models and emit
# byte-identical best.pt + args.yaml, given fixed random seed + data dir
# + Ultralytics version. Drives on ROOT_SEED + DATASET_TAG env vars.
#
# Usage:
#   ROOT_SEED=20260626 DATASET_TAG=fire_yolo \
#       RUN_TAG=baseline \
#       python_env=/usr/local/miniconda3/bin/python3.13 \
#       bash scripts/cloud/run_yolo11n_seed_single.sh
#
# This is an INSTRUCTIVE driver — it produces the 7 best.pt candidates
# tested by scripts/repro_check_yolo.py. It does NOT guarantee the exact
# training trajectory on heterogeneous hardware; ultralytics + CUDA +
# cudnn combinations re-order determinism in practice. Use the SHA
# fingerprint in scripts/yolo_repro_db.py as the byte-identical target.

set -euo pipefail

ROOT_SEED="${ROOT_SEED:?ROOT_SEED env required (e.g. 20260626)}"
DATASET_TAG="${DATASET_TAG:?DATASET_TAG env required (e.g. fire_yolo)}"
PYTHON="${python_env:-/usr/local/miniconda3/bin/python3.13}"

# Base model: must match the recorded SHA in
# scripts/yolo_repro_db.py::BASE_MODEL_PATH.
BASE_MODEL="${BASE_MODEL_PATH:-/root/yolo_dl/yolo11n.pt}"

# Imgsz is 640 for the 6 multi-seed runs; baseline run is also 640.
# Epochs differ: baseline=50, others=80.
case "${ROOT_SEED}" in
  20260626) EPOCHS=50; LR0=0.01; COS_LR=""; SEED_ARG="--seed 0" ;;
  *)        EPOCHS=80; LR0=0.003; COS_LR="--cos-lr"; SEED_ARG="--seed ${ROOT_SEED}" ;;
esac

# Data dir absolute path. Recorded per RUN in yolo_repro_db.py.
DATA_DIR="/root/data/yolo_retrain_20260722/${DATASET_TAG}/data.yaml"
test -f "$DATA_DIR" || { echo "MISSING_DATA_YAML=$DATA_DIR" >&2; exit 11; }

NAME="yolo11n_img640_seed${ROOT_SEED}_lr003"
[ "${ROOT_SEED}" = "20260626" ] && NAME="yolo11n_baseline_seed20260626"

PROJECT_DIR="F:/AI/fire_project/runs"
mkdir -p "$PROJECT_DIR"

"$PYTHON" -m ultralytics yolo detect train \
    --data "$DATA_DIR" \
    --model "$BASE_MODEL" \
    --project "$PROJECT_DIR" \
    --name "$NAME" \
    --epochs "$EPOCHS" \
    --batch 16 \
    --imgsz 640 \
    --lr0 "$LR0" \
    --lrf 0.01 \
    --patience 20 \
    --workers 0 \
    --device "0" \
    --exist-ok \
    --amp \
    --deterministic \
    $COS_LR \
    $SEED_ARG
