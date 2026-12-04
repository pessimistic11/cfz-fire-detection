#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${BUNDLE_ROOT}"
export TORCH_HOME="${BUNDLE_ROOT}/artifacts/torch_cache"
export PYTHONUNBUFFERED=1

python - <<'PY'
import hashlib
import pathlib
import torch
import torchvision

weight = pathlib.Path("artifacts/torch_cache/hub/checkpoints/mobilenet_v3_small-047dcff4.pth")
if not weight.is_file():
    raise SystemExit(f"missing bundled ImageNet weight: {weight}")
print({
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "cuda": torch.cuda.is_available(),
    "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "pretrained_sha256": hashlib.sha256(weight.read_bytes()).hexdigest(),
})
if not torch.cuda.is_available():
    raise SystemExit("CUDA is required for the formal B5 cloud run")
PY

python -m pip install -r requirements-b5-reviewer.txt

OUTPUT_DIR="runs/school_selection_20260826/stage5/formal_4090"
if [[ -e "${OUTPUT_DIR}" ]]; then
  echo "Refusing to overwrite existing formal output: ${OUTPUT_DIR}" >&2
  exit 2
fi

python -m scripts.school_selection.train_b5_reviewer \
  --device cuda \
  --output-dir "${OUTPUT_DIR}"

tar -czf b5_formal_4090_results.tar.gz \
  "${OUTPUT_DIR}" \
  configs/school_selection_20260826/b5_candidate_reviewer.json

sha256sum b5_formal_4090_results.tar.gz
echo "B5 formal five-fold training completed. Download b5_formal_4090_results.tar.gz"
