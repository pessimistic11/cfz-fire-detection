"""C: frozen-weight forward passes for the H2 candidate.

Stage `base`   : 21-view H0 forward for all 1,200 research originals, recording
                 max logit, H0 sigmoid score and the H0 0/1 label.
Stage `crops`  : for every image the H0 baseline judged 0 and that has warm-colour
                 candidates, forward the 1-2 frozen candidate crops as extra views
                 (one extra view per crop, same 384 preprocessing).

The 21-view pass intentionally reproduces `visual_inference_20261118.py` line for
line, including the batch-of-8 chunking, so the baseline labels are the frozen
H0 labels.  Weights and preprocessing are imported from the read-only H0 package
and are never modified; only the raw logits are surfaced.

Usage:
  python -I c_forward.py --stage base
  python -I c_forward.py --stage crops
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

C_DIR = Path("F:/AI/决赛准备_20261118/免训练优化_20261123/C_颜色裁剪")
H0_CODE = Path("F:/AI/决赛准备_20261118/提交材料_20261118/01-代码")
WEIGHTS = Path("F:/AI/决赛准备_20261118/提交材料_20261118/02-权重")
RESEARCH = Path("F:/AI/离线火情规则研究_1200张_20261123")
T0 = 0.014730332884937525
LOGIT_T0 = math.log(T0) - math.log1p(-T0)
BATCH = 8

sys.path.insert(0, str(C_DIR))
sys.path.insert(0, str(H0_CODE))

import numpy as np
from PIL import Image, ImageOps

from visual_inference_20261118 import VisualInference, preprocess, view_boxes

import c_warm_crop


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def h0_score(maximum):
    """Byte-for-byte copy of the frozen H0 sigmoid."""
    return (1 / (1 + math.exp(-maximum)) if maximum >= 0
            else math.exp(maximum) / (1 + math.exp(maximum)))


def view_logits(inference, image, boxes):
    torch = inference.torch
    logits = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(boxes), BATCH):
            pixels = torch.from_numpy(np.stack([
                preprocess(image, box) for box in boxes[start:start + BATCH]])).cuda()
            logits.extend(inference.model(pixels).float().cpu().tolist())
    return logits


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def manifest_items():
    manifest = json.load(open(RESEARCH / "打榜策略对照_20261123"
                              / "打榜研究合并标签_1200张_20261123.json",
                              encoding="utf-8"))
    return manifest["images"]


def receipt_base(inference, outputs):
    return {
        "stage": "base",
        "module_sha256": c_warm_crop.module_sha256(),
        "visual_inference_sha256": sha256_file(H0_CODE / "visual_inference_20261118.py"),
        "weights_last_pt_sha256": sha256_file(WEIGHTS / "models/FINAL_VISUAL/last.pt"),
        "weights_safetensors_sha256": sha256_file(
            WEIGHTS / "vision_weights/model.safetensors"),
        "pack_config_sha256": sha256_file(WEIGHTS / "pack_config.json"),
        "threshold_t0": T0,
        "logit_t0": LOGIT_T0,
        "batch": BATCH,
        "views_per_image": 21,
        "images": len(outputs),
        "predicted_fire": sum(item["pred_label"] for item in outputs),
        "seconds_total": round(sum(item["seconds"] for item in outputs), 1),
        "gpu_peak_reserved_mib": round(inference.peak_reserved_mib(), 1),
    }


def stage_base(args):
    """Optional duplicate of A's shared baseline; kept only for re-verification."""
    items = manifest_items()
    out_path = C_DIR / "C_自算基线分数_20261123.jsonl"
    done = {item["id"] for item in read_jsonl(out_path)}
    inference = VisualInference(WEIGHTS)

    # Small-sample consistency check against the frozen H0 entry point.
    consistency = []
    for item in items[:3]:
        path = RESEARCH / item["path"]
        with Image.open(path, formats=["JPEG", "PNG"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        logits = view_logits(inference, image, view_boxes(*image.size))
        mine = h0_score(max(logits))
        frozen = inference.score(path)
        consistency.append({"id": item["id"], "mine": mine, "frozen": frozen,
                            "equal": mine == frozen})
    if not all(record["equal"] for record in consistency):
        raise SystemExit(f"H0 forward port mismatch: {consistency}")

    started = time.perf_counter()
    with open(out_path, "a", encoding="utf-8", newline="\n") as handle:
        for index, item in enumerate(items):
            if item["id"] in done:
                continue
            path = RESEARCH / item["path"]
            began = time.perf_counter()
            with Image.open(path, formats=["JPEG", "PNG"]) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            logits = view_logits(inference, image, view_boxes(*image.size))
            if len(logits) != 21 or not all(math.isfinite(v) for v in logits):
                raise RuntimeError(f"invalid view scores for {item['id']}")
            maximum = max(logits)
            score = h0_score(maximum)
            record = {
                "id": item["id"],
                "split": item["split"],
                "path": item["path"],
                "width": image.width,
                "height": image.height,
                "max_logit": maximum,
                "score": score,
                "pred_label": int(score >= T0),
                "seconds": round(time.perf_counter() - began, 3),
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            if (index + 1) % 100 == 0:
                print(f"{index + 1}/{len(items)} elapsed={time.perf_counter() - started:.0f}s",
                      flush=True)
    outputs = read_jsonl(out_path)
    receipt = receipt_base(inference, outputs)
    receipt["consistency_check"] = consistency
    (C_DIR / "C_自算基线回执_20261123.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=1))


def stage_crops(args):
    base = {item["id"]: item for item in read_jsonl(
        C_DIR / "C_共享基线分数_20261123.jsonl")}
    if len(base) != 1200:
        raise SystemExit(f"base stage incomplete: {len(base)}/1200")
    crops_by_id = {item["id"]: item for item in read_jsonl(
        C_DIR / "C_候选裁剪_打榜1200_20261123.jsonl")}
    if len(crops_by_id) != 1200:
        raise SystemExit(f"candidate geometry incomplete: {len(crops_by_id)}/1200")

    out_path = C_DIR / "C_候选视图分数_打榜1200_20261123.jsonl"
    done = {item["id"] for item in read_jsonl(out_path)}
    inference = VisualInference(WEIGHTS)
    targets = [
        base_item for base_item in sorted(base.values(), key=lambda x: x["id"])
        if base_item["pred_label"] == 0 and crops_by_id[base_item["id"]]["candidate_count"] > 0
    ]
    print(f"crop targets: {len(targets)} images, "
          f"{sum(crops_by_id[t['id']]['candidate_count'] for t in targets)} views",
          flush=True)
    started = time.perf_counter()
    with open(out_path, "a", encoding="utf-8", newline="\n") as handle:
        for index, base_item in enumerate(targets):
            if base_item["id"] in done:
                continue
            path = RESEARCH / base_item["path"]
            geometry = crops_by_id[base_item["id"]]
            began = time.perf_counter()
            with Image.open(path, formats=["JPEG", "PNG"]) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            boxes = [tuple(crop["box"]) for crop in geometry["candidates"]]
            logits = view_logits(inference, image, boxes)
            record = {
                "id": base_item["id"],
                "split": base_item["split"],
                "path": base_item["path"],
                "base_max_logit": base_item["max_logit"],
                "base_score": base_item["score"],
                "base_pred_label": base_item["pred_label"],
                "crops": [
                    {"box": crop["box"], "side": crop["side"],
                     "region_pixels": crop["region_pixels"], "logit": logit,
                     "sigmoid": h0_score(logit)}
                    for crop, logit in zip(geometry["candidates"], logits)
                ],
                "seconds": round(time.perf_counter() - began, 3),
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            if (index + 1) % 100 == 0:
                print(f"{index + 1}/{len(targets)} elapsed={time.perf_counter() - started:.0f}s",
                      flush=True)
    outputs = read_jsonl(out_path)
    receipt = {
        "stage": "crops",
        "module_sha256": c_warm_crop.module_sha256(),
        "visual_inference_sha256": sha256_file(H0_CODE / "visual_inference_20261118.py"),
        "weights_last_pt_sha256": sha256_file(WEIGHTS / "models/FINAL_VISUAL/last.pt"),
        "targets": len(targets),
        "scored": len(outputs),
        "views": sum(len(item["crops"]) for item in outputs),
        "gate": "H0 label == 0 and candidate_count > 0",
        "seconds_total": round(sum(item["seconds"] for item in outputs), 1),
        "gpu_peak_reserved_mib": round(inference.peak_reserved_mib(), 1),
    }
    (C_DIR / "C_候选前向回执_20261123.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["base", "crops"])
    parsed = parser.parse_args()
    if parsed.stage == "base":
        stage_base(parsed)
    else:
        stage_crops(parsed)
