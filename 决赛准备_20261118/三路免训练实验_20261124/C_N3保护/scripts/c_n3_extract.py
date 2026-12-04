"""C / N3 protection: per-image, per-seed fire-box extraction with the frozen N3.

Frozen inference geometry for this localisation diagnostic (task book item 2):
  Ultralytics 8.4.78, class 0 = fire, original NMS conf=0.001 / iou=0.7 /
  max_det=300, one image at a time, imgsz=640, rect=False, FP32 (half=False),
  TF32 matmul and cuDNN disabled, three seeds in frozen order (serial).

Input is decoded once: PIL open -> EXIF transpose -> RGB -> explicit BGR ndarray
for the Ultralytics interface.  Every image SHA-256 is re-checked against the
label-free manifest before the forward.  Seed-major order lets a single seed be
cached or resumed without touching the others.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import torch
from ultralytics import YOLO

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

BASE = Path("F:/AI/决赛准备_20261118")
OUT = BASE / "三路免训练实验_20261124/C_N3保护/out"
WEIGHTS = Path("F:/AI/比赛项目归档_20261017/02_项目源码与文档_20261017/models/n3_final")
SEEDS = [(20260721, "b055b0b008f2331f376061adc10f8c65594787d085ab93bf6a3ebc2372c3745b"),
         (20260722, "842b084d6a443e437df45c304eed903327a59001af84426c426de6a104ef8b59"),
         (20260723, "957b9c5a4c4584029ee6f0b0ba0f9b50f12490e0c802a63ae494743b4aff14d9")]
PREDICT = dict(imgsz=640, conf=0.001, iou=0.7, max_det=300, half=False, augment=False,
               agnostic_nms=False, rect=False, classes=[0], verbose=False, device=0,
               save=False)
FIRE_CLASS = 0


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def decode_bgr(path):
    """EXIF-corrected RGB decoded explicitly, then handed to Ultralytics as BGR."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    rgb = np.asarray(image, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"decoded image is not HxWx3: {rgb.shape}")
    return np.ascontiguousarray(rgb[:, :, ::-1]), (image.width, image.height)


def detections(result):
    boxes = []
    xyxy = result.boxes.xyxy.cpu().numpy()
    conf = result.boxes.conf.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)
    for index in range(len(conf)):
        if int(classes[index]) != FIRE_CLASS:
            raise ValueError(f"unexpected class {int(classes[index])} in a classes=[0] run")
        boxes.append({
            "xyxy": [float(value) for value in xyxy[index]],
            "conf": float(conf[index]),
            "cls": int(classes[index]),
        })
    boxes.sort(key=lambda item: (-item["conf"], item["xyxy"][1], item["xyxy"][0],
                                 item["xyxy"][2], item["xyxy"][3]))
    return boxes


def run_seed(model, records, cache_path, tag):
    done = {row["image_id"] for row in read_jsonl(cache_path)}
    print(f"seed {tag}: {len(done)} cached of {len(records)}", flush=True)
    with open(cache_path, "a", encoding="utf-8", newline="\n") as handle:
        for record in records:
            if record["image_id"] in done:
                continue
            path = Path(record["absolute_path"])
            if not path.is_file():
                raise RuntimeError(f"missing image {record['image_id']}: {path}")
            digest = sha256_file(path)
            if digest != record["image_sha256"]:
                raise RuntimeError(f"sha256 mismatch for {record['image_id']}")
            bgr, size = decode_bgr(path)
            if size != (record["width"], record["height"]):
                raise RuntimeError(
                    f"size mismatch for {record['image_id']}: {size} vs manifest")
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA device required")
            torch.cuda.reset_peak_memory_stats()
            began = time.perf_counter()
            results = model.predict(source=bgr, **PREDICT)
            elapsed = time.perf_counter() - began
            if len(results) != 1:
                raise RuntimeError(f"expected one result, got {len(results)}")
            payload = {
                "image_id": record["image_id"],
                "image_sha256": digest,
                "seed": int(tag),
                "status": "ok",
                "width": size[0],
                "height": size[1],
                "boxes": detections(results[0]),
                "seconds": round(elapsed, 4),
                "peak_cuda_allocated_mib": round(
                    torch.cuda.max_memory_allocated() / 2**20, 1),
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
            handle.flush()
    return len(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=str(OUT / "C_N3输入清单_20261124.jsonl"))
    parser.add_argument("--out-dir", default=str(OUT / "cache"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--tag", default="run01")
    parser.add_argument("--from-cache", action="store_true",
                        help="rebuild the deliverable from existing per-seed caches only")
    args = parser.parse_args()
    records = read_jsonl(args.manifest)
    if not records:
        raise SystemExit("empty manifest")
    if args.limit:
        records = records[:args.limit]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "ultralytics": __import__("ultralytics").__version__,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cudnn": torch.backends.cudnn.version(),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "imgsz": PREDICT["imgsz"], "rect": PREDICT["rect"], "half": PREDICT["half"],
        "conf": PREDICT["conf"], "iou": PREDICT["iou"], "max_det": PREDICT["max_det"],
        "classes": PREDICT["classes"], "class_name": "fire",
    }
    if env["tf32_matmul"] or env["tf32_cudnn"]:
        raise SystemExit("TF32 must be disabled for the N3 localisation diagnostic")

    started = time.perf_counter()
    if not args.from_cache:
        for seed, expected in SEEDS:
            weight = WEIGHTS / f"seed{seed}.pt"
            if sha256_file(weight) != expected:
                raise SystemExit(f"weight sha256 mismatch: {weight}")
            model = YOLO(str(weight), task="detect")
            names = model.names
            if 0 not in names or str(names[0]).lower() != "fire":
                raise SystemExit(f"unexpected class 0 name: {names.get(0)}")
            cache_path = out_dir / f"C_N3_boxes_seed{seed}_{args.tag}.jsonl"
            run_seed(model, records, cache_path, seed)
            del model
            torch.cuda.empty_cache()

    # Combine the three seeds into the deliverable, image-major.
    per_seed = {}
    for seed, _ in SEEDS:
        rows = {}
        for row in read_jsonl(out_dir / f"C_N3_boxes_seed{seed}_{args.tag}.jsonl"):
            rows.setdefault(row["image_id"], row)
        per_seed[seed] = rows
    combined = []
    for record in records:
        entry = {
            "image_id": record["image_id"],
            "image_sha256": record["image_sha256"],
            "source_group": record["source_group"],
            "source_subgroup": record["source_subgroup"],
            "width": record["width"],
            "height": record["height"],
            "p_original": record["p_original"],
            "highest_view_index": record["highest_view_index"],
            "highest_view_box": record["highest_view_box"],
            "baseline_visual": record["baseline_visual"],
            "baseline_light_only": record["baseline_light_only"],
            "seeds": [],
        }
        for seed, _ in SEEDS:
            row = per_seed[seed].get(record["image_id"])
            if row is None:
                raise SystemExit(f"{record['image_id']} seed {seed}: no row")
            entry["seeds"].append({"seed": seed, "boxes": row["boxes"]})
        combined.append(entry)
    deliverable = OUT / "C_N3三种子火焰框_20261124.jsonl"
    with open(deliverable, "w", encoding="utf-8", newline="\n") as handle:
        for entry in combined:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    receipt = {
        "tag": args.tag,
        "manifest": str(args.manifest),
        "manifest_sha256": sha256_file(args.manifest),
        "images": len(records),
        "seeds": [seed for seed, _ in SEEDS],
        "weights": [{"seed": seed, "sha256": expected} for seed, expected in SEEDS],
        "environment": env,
        "elapsed_seconds": round(time.perf_counter() - started, 1),
        "deliverable": str(deliverable),
        "deliverable_sha256": sha256_file(deliverable),
        "deliverable_contains_timings": False,
        "labels_read": False,
    }
    (OUT / f"C_N3提框回执_{args.tag}.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
