"""Grid-search for slice-trigger rules (v2: dual-model trigger + slice).

Searches over (trigger_low, trigger_high, slice_threshold, tile, overlap)
and for each combination, computes image-level F1 on the labeled set
(images-dir + labels + manifest). Writes the grid as Markdown +
best-config JSON.

Replaces the v1 script (search_slice_trigger_rules.py) which used a
single model for both trigger and slice.
"""
from __future__ import annotations
import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

from PIL import Image
from ultralytics import YOLO


def score_image(model, image_path: Path, imgsz: int, device: str) -> float:
    r = model.predict(source=str(image_path), imgsz=imgsz, device=device, verbose=False)[0]
    if r.boxes is not None and len(r.boxes) > 0:
        return float(r.boxes.conf.max().item())
    return 0.0


def score_tiles(model, image_path: Path, imgsz: int, tile: int,
                overlap: float, device: str) -> tuple[float, int]:
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    stride = max(1, int(tile * (1 - overlap)))
    best, n = 0.0, 0
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for y in range(0, max(1, h - tile + 1), stride):
            for x in range(0, max(1, w - tile + 1), stride):
                crop = img.crop((x, y, min(x + tile, w), min(y + tile, h)))
                p = td_p / f"t_{x}_{y}.jpg"
                crop.save(p)
                r = model.predict(source=str(p), imgsz=imgsz, device=device, verbose=False)[0]
                if r.boxes is not None and len(r.boxes) > 0:
                    best = max(best, float(r.boxes.conf.max().item()))
                n += 1
    return best, n


def evaluate(images: list[Path], base_model, trigger_model, slice_model,
             imgsz: int, tile: int, overlap: float,
             threshold: float, trigger_low: float, trigger_high: float,
             slice_threshold: float, device: str,
             labels: dict) -> dict:
    tp = fp = fn = tn = 0
    for img in images:
        base = score_image(base_model, img, imgsz, device)
        trig = score_image(trigger_model, img, imgsz, device)
        base_pred = 1 if base >= threshold else 0
        promoted = False
        slc = 0.0
        in_band = trigger_low <= trig <= trigger_high
        if base_pred == 0 and in_band and tile > 0:
            slc, _ = score_tiles(slice_model, img, imgsz, tile, overlap, device)
            promoted = slc >= slice_threshold
        final = 1 if (base_pred == 1 or promoted) else 0
        t = labels.get(img.name)
        if t is None:
            continue
        if t == 1 and final == 1: tp += 1
        elif t == 0 and final == 1: fp += 1
        elif t == 1 and final == 0: fn += 1
        else: tn += 1
    P = tp / max(1, tp + fp) if (tp + fp) else 0
    R = tp / max(1, tp + fn) if (tp + fn) else 0
    return {"f1": round(2 * P * R / max(1e-9, P + R) if (P + R) else 0, 4),
            "precision": round(P, 4), "recall": round(R, 4),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", required=True, type=Path)
    p.add_argument("--trigger-model", required=True, type=Path)
    p.add_argument("--slice-model", required=True, type=Path)
    p.add_argument("--images-dir", required=True, type=Path)
    p.add_argument("--labels", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--device", default="0")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--tile", type=int, default=640)
    p.add_argument("--overlap", type=float, default=0.25)
    p.add_argument("--threshold", type=float, default=0.14)
    p.add_argument("--trigger-band", default="0.08,0.12,0.16,0.20",
                   help="Comma-separated list of trigger_low=high candidates.")
    p.add_argument("--slice-thresholds", default="0.10,0.20,0.30,0.40")
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    labels = (raw_labels if isinstance(raw_labels, dict)
              else {e["file_name"]: int(e["label"]) for e in raw_labels if "file_name" in e})
    images = sorted(p for p in args.images_dir.iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

    base = YOLO(str(args.base_model))
    trigger = YOLO(str(args.trigger_model))
    slice_m = YOLO(str(args.slice_model))

    bands = [float(s) for s in args.trigger_band.split(",") if s]
    slices = [float(s) for s in args.slice_thresholds.split(",") if s]
    grid = []
    for band in bands:
        for st in slices:
            m = evaluate(images, base, trigger, slice_m, args.imgsz,
                         args.tile, args.overlap, args.threshold,
                         band, band, st, args.device, labels)
            m["trigger_band"] = band
            m["slice_threshold"] = st
            grid.append(m)
            print(f"  band={band} slice_thr={st} → F1={m['f1']} P={m['precision']} R={m['recall']}",
                  flush=True)

    grid.sort(key=lambda m: -m["f1"])
    grid_path = args.output_dir / "grid_search.md"
    with open(grid_path, "w") as f:
        f.write("# Slice trigger rule grid search (v2)\n\n")
        f.write("| trigger_band | slice_thr | F1 | P | R | TP | FP | FN | TN |\n")
        f.write("|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for m in grid:
            f.write(f"| {m['trigger_band']} | {m['slice_threshold']} | {m['f1']} | "
                    f"{m['precision']} | {m['recall']} | "
                    f"{m['tp']} | {m['fp']} | {m['fn']} | {m['tn']} |\n")
    best = grid[0]
    (args.output_dir / "best_config.json").write_text(json.dumps(best, indent=2))
    print(f"\nbest: band={best['trigger_band']} slice_thr={best['slice_threshold']} F1={best['f1']}")
    print(f"wrote {grid_path}")


if __name__ == "__main__":
    main()