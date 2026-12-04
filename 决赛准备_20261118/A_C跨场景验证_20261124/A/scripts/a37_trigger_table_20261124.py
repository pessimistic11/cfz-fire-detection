"""A37: one forward per member, then the trigger table. No compression is run.

Outputs
  out/A_小批12_基础缓存.jsonl   21 boxes, 21 logits, max logit, p, t0 label, low-chroma
  out/A_小批12_触发表.json      the table the reviewer asked for
  out/A_小批12_回执.json        hashes, environment, timing

The rule under test is only the entry condition:
    triggered = p >= 0.90 AND low-chroma fraction >= 0.98
Category counts are reported separately for light false positives, grey true fire,
small fire, fire with a lit light, and the number of independent cameras/sources
among triggered members.
"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path("F:/AI/决赛准备_20261118/A_C跨场景验证_20261124")
BATCH = ROOT / "数据" / "小批12_20261124"
OUT = ROOT / "A" / "out"
PACKAGE = Path("F:/AI/决赛准备_20261118/打榜最高版候选_20261124/提交材料_20261118")
T = 0.55
TRIGGER_P = 0.90
LOW_CHROMA_MIN = 0.98


def sha256_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in
            Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    manifest = read_jsonl(BATCH / "manifest_blind.jsonl")
    labels = {row["image_id"]: row for row in read_jsonl(BATCH / "private_labels.jsonl")}
    labels_sha = sha256_file(BATCH / "private_labels.jsonl")

    sys.path.insert(0, str(PACKAGE / "01-代码"))
    from visual_inference_20261118 import VisualInference, preprocess, view_boxes
    import torch

    engine = VisualInference(PACKAGE / "02-权重")
    started = time.perf_counter()
    cache, table = [], []
    for record in manifest:
        image_id = record["image_id"]
        source = BATCH / record["path"]
        if sha256_file(source) != record["image_sha256"]:
            raise SystemExit(f"image changed: {image_id}")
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
            raise ValueError(f"bad views: {image_id}")
        maximum = max(logits)
        p = 1 / (1 + math.exp(-maximum)) if maximum >= 0 else math.exp(maximum) / (1 + math.exp(maximum))
        rgb = np.asarray(image, dtype=np.uint8)
        spread = rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2).astype(np.int16)
        low_chroma = float((spread <= 8).mean())
        label = labels[image_id]
        triggered = int(p >= TRIGGER_P and low_chroma >= LOW_CHROMA_MIN)

        cache.append({
            "id": image_id, "sha256": record["image_sha256"],
            "member_role": label["member_role"], "source_group": record["source_group"],
            "imaging": record["imaging"], "width": width, "height": height,
            "boxes": [list(box) for box in boxes], "logits": logits,
            "max_logit": maximum, "argmax_index": logits.index(maximum),
            "score": p, "prediction_at_t0": int(p >= T),
            "low_chroma_fraction": round(low_chroma, 6),
        })
        table.append({
            "image_id": image_id,
            "member_role": label["member_role"],
            "source_group": record["source_group"],
            "imaging": record["imaging"],
            "fire_label": label["fire_label"],
            "small_fire_label": label["small_fire_label"],
            "fire_with_lit_light": label["fire_with_lit_light"],
            "p_original": p,
            "low_chroma_fraction": round(low_chroma, 6),
            "baseline_prediction_at_0.55": int(p >= T),
            "triggered": triggered,
            "trigger_reason": ("triggered" if triggered else
                               "p_below_0.90" if p < TRIGGER_P else "low_chroma_below_0.98"),
        })
        print(f"  {image_id} p={p:.6f} low_chroma={low_chroma:.4f} "
              f"{'TRIGGER' if triggered else '-'}", flush=True)

    # category summary over triggered members
    def is_light_fp(row):
        return row["fire_label"] == 0

    def is_grey_fire(row):
        return row["imaging"] == "real_grey_thermal" and row["fire_label"] == 1

    def is_small(row):
        return row["small_fire_label"] == 1

    def is_fire_light(row):
        return bool(row["fire_with_lit_light"])

    triggered = [row for row in table if row["triggered"]]
    summary = {
        "batch_images": len(table),
        "triggered_total": len(triggered),
        "triggered_light_false_positive": sum(1 for row in triggered if is_light_fp(row)),
        "triggered_grey_true_fire": sum(1 for row in triggered if is_grey_fire(row)),
        "triggered_small_fire": sum(1 for row in triggered if is_small(row)),
        "triggered_fire_with_lit_light": sum(1 for row in triggered if is_fire_light(row)),
        "triggered_independent_cameras": sorted({row["source_group"] for row in triggered}),
        "triggered_independent_camera_count": len({row["source_group"] for row in triggered}),
        "categories_by_role": {},
        "not_triggered_detail": [
            {"image_id": row["image_id"], "source_group": row["source_group"],
             "p": round(row["p_original"], 6),
             "low_chroma_fraction": row["low_chroma_fraction"],
             "reason": row["trigger_reason"]}
            for row in table if not row["triggered"]],
    }
    for role in sorted({row["member_role"] for row in table}):
        rows = [row for row in table if row["member_role"] == role]
        summary["categories_by_role"][role] = {
            "members": len(rows),
            "triggered": sum(1 for row in rows if row["triggered"]),
            "fire": sum(1 for row in rows if row["fire_label"] == 1),
            "light_no_fire": sum(1 for row in rows if row["fire_label"] == 0),
        }

    OUT.mkdir(parents=True, exist_ok=True)
    cache_path = OUT / "A_小批12_基础缓存.jsonl"
    with cache_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in cache:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    table_path = OUT / "A_小批12_触发表.json"
    table_path.write_text(json.dumps({
        "script": "a37_trigger_table_20261124.py",
        "rule": {"trigger_p_min": TRIGGER_P, "low_chroma_fraction_min": LOW_CHROMA_MIN,
                 "note": "entry condition only; highlight compression NOT run in this step"},
        "labels_sha256": labels_sha,
        "manifest_sha256": sha256_file(BATCH / "manifest_blind.jsonl"),
        "summary": summary,
        "rows": table,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    receipt = {
        "script": "a37_trigger_table_20261124.py",
        "batch": str(BATCH),
        "images": len(cache),
        "labels_sha256": labels_sha,
        "manifest_sha256": sha256_file(BATCH / "manifest_blind.jsonl"),
        "cache": {"path": str(cache_path), "sha256": sha256_file(cache_path)},
        "table": {"path": str(table_path), "sha256": sha256_file(table_path)},
        "code_sha256": sha256_file(PACKAGE / "01-代码/visual_inference_20261118.py"),
        "weights": {"last.pt": sha256_file(PACKAGE / "02-权重/models/FINAL_VISUAL/last.pt"),
                    "model.safetensors": sha256_file(
                        PACKAGE / "02-权重/vision_weights/model.safetensors")},
        "environment": {"python": sys.version.split()[0], "torch": torch.__version__,
                        "cuda": torch.version.cuda,
                        "gpu": torch.cuda.get_device_name(0)},
        "seconds": round(time.perf_counter() - started, 3),
        "peak_cuda_reserved_mib": round(engine.peak_reserved_mib(), 1),
        "compression_run": False,
    }
    receipt_path = OUT / "A_小批12_回执.json"
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps({k: receipt[k] for k in ("seconds", "peak_cuda_reserved_mib")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
