"""A33: public V_official base cache + the fixed highlight rule for the new batch.

One forward per member, shared with C: 21 boxes, 21 logits, max logit, p, and the
frozen t0 decision. Then the fixed rule:
    trigger = p >= 0.90 and >= 98% of original pixels have max-min <= 8
    tone map on Y>200, full 21 views re-scored, output p >= 0.55
    other images keep the pure 0.55 decision

Labels are frozen before this runs (their SHA is recorded in the receipt); the
script never reads them, so scoring cannot leak into the label file.

Writes out/A_基础缓存_20261124.jsonl, out/A_压光逐图_20261124.jsonl, out/A_运行回执_20261124.json
"""
import hashlib
import json
import math
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path("F:/AI/决赛准备_20261118/A_C跨场景验证_20261124")
DATA = ROOT / "数据"
OUT = ROOT / "A" / "out"
sys.path.insert(0, "F:/AI/决赛准备_20261118/三路免训练实验_20261124/A_高光压缩/scripts")
from a20_highlight_rule_20261124 import (  # noqa: E402
    PACKAGE, T_PURE, T_TRIGGER, LOW_CHROMA_MIN, tonemap,
)

LABELS_SHA_AT_FREEZE = "8b41eb5d2a6f9dc38fcba9b280310a4757cb2f7f5d5497e044b92afb4218cb43"


def sha256_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in
            Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    manifest = read_jsonl(DATA / "manifest_blind_20261124.jsonl")
    labels_path = DATA / "private_labels_20261124.jsonl"
    if sha256_file(labels_path) != LABELS_SHA_AT_FREEZE:
        raise SystemExit("label file changed after freeze; refusing to score")

    sys.path.insert(0, str(PACKAGE / "01-代码"))
    from visual_inference_20261118 import VisualInference, preprocess, view_boxes

    import torch

    engine = VisualInference(PACKAGE / "02-权重")
    started = time.perf_counter()
    base_rows, rule_rows = [], []
    with tempfile.TemporaryDirectory(prefix="cfz_cross_") as scratch:
        toned_path = Path(scratch) / "toned.png"
        for index, record in enumerate(manifest, start=1):
            source = DATA / record["path"]
            if sha256_file(source) != record["image_sha256"]:
                raise SystemExit(f"image changed: {record['image_id']}")
            with Image.open(source, formats=["JPEG", "PNG"]) as handle:
                image = ImageOps.exif_transpose(handle).convert("RGB")
            width, height = image.size
            boxes = view_boxes(width, height)
            logits = []
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for start in range(0, len(boxes), 8):
                    pixels = torch.from_numpy(
                        np.stack([preprocess(image, box) for box in boxes[start:start + 8]])).cuda()
                    logits.extend(engine.model(pixels).float().cpu().tolist())
            if len(logits) != 21 or not all(math.isfinite(v) for v in logits):
                raise ValueError(f"bad views: {record['image_id']}")
            maximum = max(logits)
            p = 1 / (1 + math.exp(-maximum)) if maximum >= 0 else math.exp(maximum) / (1 + math.exp(maximum))
            base_rows.append({
                "id": record["image_id"], "sha256": record["image_sha256"],
                "source_group": record["source_group"], "dataset": record["dataset"],
                "event_id": record["event_id"], "imaging": record["imaging"],
                "width": width, "height": height,
                "boxes": [list(box) for box in boxes], "logits": logits,
                "max_logit": maximum, "argmax_index": logits.index(maximum),
                "score": p, "prediction_at_t0": int(p >= T_PURE),
            })

            rgb = np.asarray(image, dtype=np.uint8)
            spread = rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2).astype(np.int16)
            low_chroma = float((spread <= 8).mean())
            entry = {
                "image_id": record["image_id"], "image_sha256": record["image_sha256"],
                "source_group": record["source_group"], "dataset": record["dataset"],
                "event_id": record["event_id"], "imaging": record["imaging"],
                "p_original": p, "p_compressed": None,
                "triggered": False, "low_chroma_fraction": low_chroma,
                "bright_fraction": None,
                "baseline_prediction": int(p >= T_PURE),
                "candidate_prediction": int(p >= T_PURE),
                "stage_status": None, "reason": None,
            }
            if p < T_TRIGGER:
                entry["stage_status"] = "not_triggered_low_score"
                entry["reason"] = "kept_above_055" if entry["baseline_prediction"] else "kept_below_055"
            elif low_chroma < LOW_CHROMA_MIN:
                entry["stage_status"] = "not_triggered_chroma"
                entry["reason"] = "kept_above_055" if entry["baseline_prediction"] else "kept_below_055"
            else:
                compressed, bright_fraction = tonemap(image)
                compressed.save(toned_path)
                with Image.open(toned_path, formats=["PNG"]) as handle:
                    tone_image = handle.convert("RGB")
                tone_logits = []
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    for start in range(0, len(boxes), 8):
                        pixels = torch.from_numpy(np.stack(
                            [preprocess(tone_image, box)
                             for box in boxes[start:start + 8]])).cuda()
                        tone_logits.extend(engine.model(pixels).float().cpu().tolist())
                tone_max = max(tone_logits)
                p_compressed = (1 / (1 + math.exp(-tone_max))) if tone_max >= 0 else \
                    math.exp(tone_max) / (1 + math.exp(tone_max))
                entry.update({"triggered": True, "stage_status": "triggered_compressed",
                              "p_compressed": p_compressed,
                              "bright_fraction": bright_fraction,
                              "candidate_prediction": int(p_compressed >= T_PURE),
                              "compressed_max_logit": tone_max})
                entry["reason"] = ("dropped_below_055" if entry["candidate_prediction"] == 0
                                   else "kept_above_055")
            rule_rows.append(entry)
            if index % 5 == 0 or index == len(manifest):
                print(f"[{index}/{len(manifest)}] {record['image_id']} p={p:.4f} "
                      f"{entry['stage_status']}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    base_path = OUT / "A_基础缓存_20261124.jsonl"
    with base_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in base_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    rule_path = OUT / "A_压光逐图_20261124.jsonl"
    with rule_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rule_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    labels = {row["image_id"]: row for row in read_jsonl(labels_path)}
    coverage = Counter()
    for row in rule_rows:
        label = labels[row["image_id"]]
        kind = ("fire" if label["fire_label"] == 1 else "no_fire")
        small = "small" if label.get("small_fire_label") == 1 else "not_small"
        coverage[(row["imaging"], kind, small)] += 1
    trigger_by_category = Counter()
    for row in rule_rows:
        label = labels[row["image_id"]]
        if row["triggered"]:
            trigger_by_category[(label["imaging"], label["fire_label"])] += 1
    events = {row["event_id"] for row in rule_rows if labels[row["image_id"]]["fire_label"] == 1}

    receipt = {
        "script": "a33_base_and_rule_20261124.py",
        "labels_sha_at_freeze": LABELS_SHA_AT_FREEZE,
        "labels_sha_after_run": sha256_file(labels_path),
        "labels_unchanged": sha256_file(labels_path) == LABELS_SHA_AT_FREEZE,
        "manifest_sha": sha256_file(DATA / "manifest_blind_20261124.jsonl"),
        "rows": len(rule_rows),
        "base_cache": {"path": str(base_path), "sha256": sha256_file(base_path)},
        "rule_output": {"path": str(rule_path), "sha256": sha256_file(rule_path)},
        "rule": {"trigger_p_min": T_TRIGGER, "low_chroma_max_spread": 8,
                 "low_chroma_min_fraction": LOW_CHROMA_MIN, "output_threshold": T_PURE},
        "code_sha256": sha256_file(PACKAGE / "01-代码/visual_inference_20261118.py"),
        "weights": {"last.pt": sha256_file(PACKAGE / "02-权重/models/FINAL_VISUAL/last.pt"),
                    "model.safetensors": sha256_file(
                        PACKAGE / "02-权重/vision_weights/model.safetensors")},
        "environment": {"python": sys.version.split()[0], "torch": torch.__version__,
                        "cuda": torch.version.cuda,
                        "gpu": torch.cuda.get_device_name(0)},
        "triggered": sum(1 for row in rule_rows if row["triggered"]),
        "trigger_by_category": {"|".join(map(str, key)): value
                                for key, value in sorted(trigger_by_category.items())},
        "flips": [row["image_id"] for row in rule_rows
                  if row["candidate_prediction"] != row["baseline_prediction"]],
        "fire_events": sorted(events),
        "seconds": round(time.perf_counter() - started, 3),
        "peak_cuda_reserved_mib": round(engine.peak_reserved_mib(), 1),
    }
    (OUT / "A_运行回执_20261124.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in
                      ("rows", "triggered", "trigger_by_category", "flips",
                       "fire_events", "seconds", "labels_unchanged")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
