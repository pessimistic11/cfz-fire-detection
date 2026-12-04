#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK_ROOT="${WORK_ROOT:-/root/work}"
RUN_ROOT="${RUN_ROOT:-${WORK_ROOT}/runs/qwen2vl_ascend910b_smoke_$(date +%Y%m%d_%H%M%S)}"
MODEL_PATH="${QWEN_MODEL_PATH:-}"

mkdir -p "${RUN_ROOT}"

if [[ -z "${MODEL_PATH}" ]]; then
  for candidate in \
    "${WORK_ROOT}/models/Qwen2-VL-2B-Instruct" \
    /root/hf_cache/models--Qwen--Qwen2-VL-2B-Instruct/snapshots/* \
    /root/.cache/huggingface/hub/models--Qwen--Qwen2-VL-2B-Instruct/snapshots/*
  do
    if [[ -f "${candidate}/config.json" ]] && compgen -G "${candidate}/*.safetensors" >/dev/null; then
      MODEL_PATH="${candidate}"
      break
    fi
  done
fi

if [[ -z "${MODEL_PATH}" ]]; then
  echo "[FATAL] Qwen2-VL-2B-Instruct was not found locally." >&2
  echo "Set QWEN_MODEL_PATH to a complete local model directory, then rerun." >&2
  exit 2
fi

python -u "${BUNDLE_ROOT}/scripts/cloud/ascend910b_env_probe.py" \
  --work-dir "${WORK_ROOT}" \
  --model "${MODEL_PATH}" \
  --output "${RUN_ROOT}/env_probe.json" \
  --strict

npu-smi info > "${RUN_ROOT}/npu_smi_before.txt" 2>&1 || true

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

python -u "${BUNDLE_ROOT}/scripts/qwen2vl_lora_train_npu_smoke.py" \
  --manifest "${BUNDLE_ROOT}/data/npu_smoke/smoke_manifest.jsonl" \
  --images-dir "${BUNDLE_ROOT}/data/npu_smoke/images" \
  --output-dir "${RUN_ROOT}/train" \
  --model "${MODEL_PATH}" \
  --cache-dir "$(dirname "${MODEL_PATH}")" \
  --device auto \
  --loop manual \
  --epochs 1 \
  --batch-size 1 \
  --lr 2e-5 \
  --lora-rank 16 \
  --lora-alpha 32 \
  --max-pixels 51200 \
  --max-samples 2 \
  2>&1 | tee "${RUN_ROOT}/smoke.log"

npu-smi info > "${RUN_ROOT}/npu_smi_after.txt" 2>&1 || true

test -f "${RUN_ROOT}/train/train_complete.json"
test -f "${RUN_ROOT}/train/adapter/adapter_config.json"

echo "[PASS] Ascend 910B Qwen2-VL forward/backward/save smoke completed."
echo "[PASS] Artifacts: ${RUN_ROOT}"
