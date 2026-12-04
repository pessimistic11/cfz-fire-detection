"""A44: score one directory of new-source images with the frozen model, once each.

Produces the base cache (21 boxes, 21 logits, p, whole-image low chroma) and the
R0 funnel counts: images -> p >= 0.55 -> p >= 0.90 -> A1 entry. Labels are not part
of this file; they are attached later from an independent review.
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path("F:/AI/决赛准备_20261118")
PACKAGE = ROOT / "打榜最高版候选_20261124/提交材料_20261118"
T_PURE = 0.55
T_TRIGGER = 0.90
LOW_CHROMA_MIN = 0.98


def sha256_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(PACKAGE / "01-代码"))
    from visual_inference_20261118 import VisualInference, preprocess, view_boxes
    import torch

    engine = VisualInference(PACKAGE / "02-权重")
    directory = Path(args.images)
    paths = sorted([path for path in directory.iterdir()
                    if path.suffix.lower() in (".jpg", ".jpeg", ".png")])
    if not paths:
        raise SystemExit("no images")
    started = time.perf_counter()
    rows = []
    for index, path in enumerate(paths, start=1):
        with Image.open(path, formats=["JPEG", "PNG"]) as handle:
            image = ImageOps.exif_transpose(handle).convert("RGB")
        boxes = view_boxes(*image.size)
        logits = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, len(boxes), 8):
                pixels = torch.from_numpy(np.stack(
                    [preprocess(image, box) for box in boxes[start:start + 8]])).cuda()
                logits.extend(engine.model(pixels).float().cpu().tolist())
        if len(logits) != 21 or not all(math.isfinite(value) for value in logits):
            raise SystemExit(f"bad views: {path.name}")
        maximum = max(logits)
        p = (1 / (1 + math.exp(-maximum)) if maximum >= 0
             else math.exp(maximum) / (1 + math.exp(maximum)))
        rgb = np.asarray(image, dtype=np.uint8)
        spread = rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2).astype(np.int16)
        whole = float((spread <= 8).mean())
        rows.append({
            "id": path.stem, "path": path.name, "sha256": sha256_file(path),
            "width": image.size[0], "height": image.size[1],
            "boxes": [list(box) for box in boxes], "logits": logits,
            "max_logit": maximum, "argmax_index": logits.index(maximum),
            "score": p, "prediction_at_055": int(p >= T_PURE),
            "low_chroma_fraction": round(whole, 6),
            "entry_a1": int(p >= T_TRIGGER and whole >= LOW_CHROMA_MIN),
            "mean_brightness": round(float(rgb.mean()), 2),
        })
        if index % 10 == 0 or index == len(paths):
            print(f"  [{index}/{len(paths)}]", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "source": args.source, "images": len(rows),
        "p_ge_055": sum(row["prediction_at_055"] for row in rows),
        "p_ge_090": sum(1 for row in rows if row["score"] >= T_TRIGGER),
        "low_chroma_ge_098": sum(1 for row in rows
                                 if row["low_chroma_fraction"] >= LOW_CHROMA_MIN),
        "entry_a1": sum(row["entry_a1"] for row in rows),
        "entry_a1_ids": [row["id"] for row in rows if row["entry_a1"]],
        "p_max": max(row["score"] for row in rows),
        "p_median": sorted(row["score"] for row in rows)[len(rows) // 2],
    }
    receipt = {
        "script": "a44_score_dir_20261124.py",
        "source": args.source, "directory": str(directory), "images": len(rows),
        "seconds": round(time.perf_counter() - started, 3),
        "peak_cuda_reserved_mib": round(engine.peak_reserved_mib(), 1),
        "code_sha256": sha256_file(PACKAGE / "01-代码/visual_inference_20261118.py"),
        "weights": {"last.pt": sha256_file(
            PACKAGE / "02-权重/models/FINAL_VISUAL/last.pt"),
            "model.safetensors": sha256_file(
                PACKAGE / "02-权重/vision_weights/model.safetensors")},
        "environment": {"python": sys.version.split()[0], "torch": torch.__version__,
                        "cuda": torch.version.cuda,
                        "gpu": torch.cuda.get_device_name(0)},
        "output": {"path": str(out), "sha256": sha256_file(out)},
        "summary": summary,
    }
    Path(args.receipt).write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
