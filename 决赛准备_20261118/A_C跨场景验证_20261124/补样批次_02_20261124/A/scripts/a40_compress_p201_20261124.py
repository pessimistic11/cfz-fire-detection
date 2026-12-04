"""A40: apply the frozen highlight-compression rule to P201 only, then re-score.

Scope, per the reviewer's instruction:
  * the 0.90 score gate and the 98% low-chroma gate are evaluated on the ORIGINAL
    image only (P201: 0.973241 and 1.000000 -> entry granted);
  * after entry, the compressed image is re-scored over the full 21 views and the
    fire decision is taken at 0.55;
  * no other image is touched, and no second pass is made over any batch.

The tone map and the low-chroma measure are imported from the frozen rule module
a20_highlight_rule_20261124.py so this run cannot drift from the accepted rule.

The original image is also re-scored here and compared bit-for-bit with the batch
cache. That doubles as proof that this script's 21-view loop reproduces the frozen
package scorer on this machine.
"""
import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

BATCH_ROOT = Path("F:/AI/决赛准备_20261118/A_C跨场景验证_20261124/补样批次_02_20261124")
DATA = BATCH_ROOT / "数据" / "探查01"
CACHE = BATCH_ROOT / "A" / "探查01" / "A_基础缓存_20261124.jsonl"
OUT = BATCH_ROOT / "A" / "P201_压光_01"
PACKAGE = Path("F:/AI/决赛准备_20261118/打榜最高版候选_20261124/提交材料_20261118")
RULE = Path("F:/AI/决赛准备_20261118/三路免训练实验_20261124/A_高光压缩/scripts/"
            "a20_highlight_rule_20261124.py")
T_PURE = 0.55
T_TRIGGER = 0.90
LOW_CHROMA_MIN = 0.98
TARGET = "P201"


def sha256_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in
            Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def load_rule():
    spec = importlib.util.spec_from_file_location("frozen_highlight_rule", RULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("tonemap", "low_chroma_fraction", "gray_u8"):
        if not hasattr(module, name):
            raise SystemExit(f"rule module lost {name}")
    return module


def score_views(engine, image, preprocess, view_boxes, torch):
    boxes = view_boxes(*image.size)
    logits = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(boxes), 8):
            pixels = torch.from_numpy(
                np.stack([preprocess(image, box) for box in boxes[start:start + 8]])).cuda()
            logits.extend(engine.model(pixels).float().cpu().tolist())
    if len(logits) != 21 or not all(math.isfinite(value) for value in logits):
        raise ValueError("bad view scores")
    maximum = max(logits)
    p = (1 / (1 + math.exp(-maximum)) if maximum >= 0
         else math.exp(maximum) / (1 + math.exp(maximum)))
    return {"boxes": [list(box) for box in boxes], "logits": logits,
            "max_logit": maximum, "argmax_index": logits.index(maximum), "score": p}


def main():
    rule = load_rule()
    sys.path.insert(0, str(PACKAGE / "01-代码"))
    from visual_inference_20261118 import VisualInference, preprocess, view_boxes
    import torch

    cache_row = next(row for row in read_jsonl(CACHE) if row["image_id"] == TARGET)
    source = DATA / cache_row["path"]
    if sha256_file(source) != cache_row["image_sha256"]:
        raise SystemExit("P201 changed since the batch cache was written")

    with Image.open(source, formats=["JPEG", "PNG"]) as handle:
        original = ImageOps.exif_transpose(handle).convert("RGB")
    low_chroma_original = rule.low_chroma_fraction(original)
    if abs(low_chroma_original - cache_row["low_chroma_fraction"]) > 1e-12:
        raise SystemExit("low-chroma measure disagrees with the batch cache")

    engine = VisualInference(PACKAGE / "02-权重")
    started = time.perf_counter()
    before = score_views(engine, original, preprocess, view_boxes, torch)
    if abs(before["score"] - cache_row["score"]) > 1e-15:
        raise SystemExit(f"re-score of the original diverged from the cache: "
                         f"{before['score']!r} vs {cache_row['score']!r}")

    entry = int(cache_row["score"] >= T_TRIGGER
                and low_chroma_original >= LOW_CHROMA_MIN)
    compressed_path = OUT / f"{TARGET}_compressed.png"
    if not entry:
        raise SystemExit("P201 did not meet the entry gate; the frozen rule is a no-op")

    compressed, bright_fraction = rule.tonemap(original)
    OUT.mkdir(parents=True, exist_ok=True)
    compressed.save(compressed_path)
    after = score_views(engine, compressed, preprocess, view_boxes, torch)

    # how much the tone map actually changed, for the record
    a = np.asarray(original, dtype=np.int16)
    b = np.asarray(compressed, dtype=np.int16)
    changed = int((a != b).any(axis=2).sum())
    max_abs_delta = int(np.abs(a - b).max())
    low_chroma_compressed = rule.low_chroma_fraction(compressed)
    seconds = round(time.perf_counter() - started, 3)

    record = {
        "script": "a40_compress_p201_20261124.py",
        "image_id": TARGET,
        "image_sha256": cache_row["image_sha256"],
        "path": cache_row["path"],
        "width": cache_row["width"], "height": cache_row["height"],
        "entry_gate": {"p_min": T_TRIGGER, "low_chroma_min": LOW_CHROMA_MIN,
                       "p_original": cache_row["score"],
                       "low_chroma_original": low_chroma_original,
                       "eligible": bool(entry)},
        "original": before,
        "compressed": after,
        "decision": {
            "threshold": T_PURE,
            "original_prediction": int(before["score"] >= T_PURE),
            "compressed_prediction": int(after["score"] >= T_PURE),
            "still_fire": bool(after["score"] >= T_PURE),
            "delta": after["score"] - before["score"],
        },
        "compression": {
            "tone_map": "Y>200: Y'=200+0.4*(Y-200), RGB scaled by Y'/Y, rint uint8",
            "bright_fraction_y_gt_200": bright_fraction,
            "changed_pixels": changed,
            "changed_fraction": changed / (cache_row["width"] * cache_row["height"]),
            "max_abs_pixel_delta": max_abs_delta,
            "low_chroma_after": low_chroma_compressed,
            "compressed_path": str(compressed_path),
            "compressed_sha256": sha256_file(compressed_path),
        },
        "verification": {
            "original_rescore_matches_cache": True,
            "cache_score": cache_row["score"],
            "cache_low_chroma_fraction": cache_row["low_chroma_fraction"],
        },
    }
    record_path = OUT / "A_P201_压光_json_20261124.json"
    record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")

    receipt = {
        "script": "a40_compress_p201_20261124.py",
        "scope": "P201 only; no other image compressed, no batch re-run",
        "rule_constant_source": {
            "module": str(RULE), "sha256": sha256_file(RULE),
            "imported": ["tonemap", "low_chroma_fraction", "gray_u8"]},
        "inputs": {"image": str(source), "image_sha256": cache_row["image_sha256"],
                   "cache": str(CACHE), "sha256": sha256_file(CACHE)},
        "outputs": {"record": str(record_path), "sha256": sha256_file(record_path),
                    "compressed": str(compressed_path),
                    "compressed_sha256": sha256_file(compressed_path)},
        "code_sha256": sha256_file(PACKAGE / "01-代码/visual_inference_20261118.py"),
        "weights": {
            "last.pt": sha256_file(PACKAGE / "02-权重/models/FINAL_VISUAL/last.pt"),
            "model.safetensors": sha256_file(
                PACKAGE / "02-权重/vision_weights/model.safetensors")},
        "environment": {"python": sys.version.split()[0], "torch": torch.__version__,
                        "cuda": torch.version.cuda,
                        "gpu": torch.cuda.get_device_name(0)},
        "forwards": 2,
        "seconds": seconds,
        "peak_cuda_reserved_mib": round(engine.peak_reserved_mib(), 1),
    }
    receipt_path = OUT / "A_P201_压光回执_20261124.json"
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")

    print(json.dumps({
        "image_id": TARGET,
        "p_original": before["score"],
        "p_compressed": after["score"],
        "delta": after["score"] - before["score"],
        "still_fire_at_0.55": bool(after["score"] >= T_PURE),
        "bright_fraction": bright_fraction,
        "changed_fraction": changed / (cache_row["width"] * cache_row["height"]),
        "max_abs_pixel_delta": max_abs_delta,
        "argmax_index_before": before["argmax_index"],
        "argmax_index_after": after["argmax_index"],
        "seconds": seconds,
    }, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
