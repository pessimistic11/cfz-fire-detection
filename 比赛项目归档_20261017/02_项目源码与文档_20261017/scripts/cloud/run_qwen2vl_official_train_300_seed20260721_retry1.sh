#!/usr/bin/env bash
set -euo pipefail

MODE=${1:-run}
[[ "$MODE" == "run" || "$MODE" == "--preflight-only" ]] || {
    echo "USAGE: $0 [--preflight-only]" >&2
    exit 2
}
RUN_ID=${RUN_ID:-qwen2vl_official_train_300_seed20260721_retry1}

PYTHON=/usr/local/miniconda3/bin/python3.13
TRAIN_SCRIPT=/root/scripts/qwen2vl_lora_train_v2.py
MANIFEST=/root/data/qwen_pilot_300_official_train_seed20260721/manifest.jsonl
IMAGES_DIR=/root/data/images
EVAL_MANIFEST=/root/data/fire_yolo_val/manifest.csv
OUTPUT_DIR=/root/runs/$RUN_ID
EXIT_CODE_FILE=/root/runs/$RUN_ID.exit_code

for path in "$PYTHON" "$TRAIN_SCRIPT" "$MANIFEST" "$EVAL_MANIFEST"; do
    [[ -e "$path" ]] || { echo "MISSING_REQUIRED_PATH=$path" >&2; exit 10; }
done
[[ -d "$IMAGES_DIR" ]] || { echo "MISSING_IMAGES_DIR=$IMAGES_DIR" >&2; exit 11; }
[[ ! -e "$OUTPUT_DIR" && ! -e "$EXIT_CODE_FILE" ]] || {
    echo "REFUSE_EXISTING_OUTPUT_OR_EXIT_CODE" >&2
    exit 12
}

"$PYTHON" - "$MANIFEST" "$EVAL_MANIFEST" "$IMAGES_DIR" <<'PY'
import csv
import json
import sys
from pathlib import Path

train_path, eval_path, images_dir = map(Path, sys.argv[1:])
train = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines() if line]
with eval_path.open(encoding="utf-8-sig", newline="") as handle:
    evaluation = list(csv.DictReader(handle))
train_names = {row["file_name"] for row in train}
eval_names = {row["file_name"] for row in evaluation}
if len(train) != 300 or sum(int(row["label"]) == 1 for row in train) != 150:
    raise SystemExit("INVALID_TRAIN_MANIFEST_BALANCE")
if len(evaluation) != 220 or train_names & eval_names:
    raise SystemExit("INVALID_EVAL_MANIFEST_OR_OVERLAP")
missing = [name for name in train_names | eval_names if not (images_dir / name).is_file()]
if missing:
    raise SystemExit(f"MISSING_IMAGES={len(missing)} first={missing[0]}")
PY

if [[ "$MODE" == "--preflight-only" ]]; then
    echo "PREFLIGHT_OK"
    exit 0
fi

cd /root
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
set +e
"$PYTHON" -u "$TRAIN_SCRIPT" \
    --manifest "$MANIFEST" \
    --images-dir "$IMAGES_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --model /root/hf_cache/qwen2vl_2b \
    --cache-dir /root/hf_cache \
    --epochs 2 \
    --batch-size 1 \
    --grad-accum 4 \
    --lr 2e-5 \
    --seed 20260721 \
    --lora-rank 16 \
    --lora-alpha 32 \
    --max-pixels 51200 \
    --use-4bit \
    --neftune-noise-alpha 0 \
    --eval-manifest "$EVAL_MANIFEST" \
    --eval-images-dir "$IMAGES_DIR" \
    --eval-filter-split val \
    --eval-every-epochs 1 \
    --early-stop-patience 1 \
    --early-stop-min-delta 0.003 \
    --collapse-min-positive-rate 0.05 \
    --collapse-max-positive-rate 0.95
code=$?
set -e

printf '%s\n' "$code" > "$EXIT_CODE_FILE"
exit "$code"
