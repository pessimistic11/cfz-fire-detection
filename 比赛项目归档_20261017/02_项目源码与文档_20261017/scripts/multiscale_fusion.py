"""Multi-scale YOLO inference + slice-grid search.

Given a YOLO model, runs inference at multiple imgsz values and at
multiple slice configurations (full + 4-quadrant tiling). For each
configuration, scores image-level fire detection on a labeled set
(images-dir + labels-json + manifest-csv), then writes a grid_search.md
summarising F1/P/R per config.

Used to explore whether higher resolution or smaller tiles improve
small/distant fire recall (the persistent weakness across models).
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


def yolo_score_image(model, image_path: Path, imgsz: int, device: str) -> float:
    r = model.predict(source=str(image_path), imgsz=imgsz, device=device, verbose=False)[0]
    if r.boxes is not None and len(r.boxes) > 0:
        return float(r.boxes.conf.max().item())
    return 0.0


def tile_image(image_path: Path, out_dir: Path, tile: int, overlap: float) -> list[Path]:
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    stride = max(1, int(tile * (1 - overlap)))
    crops = []
    for y in range(0, max(1, h - tile + 1), stride):
        for x in range(0, max(1, w - tile + 1), stride):
            crop = img.crop((x, y, min(x + tile, w), min(y + tile, h)))
            p = out_dir / f"t_{x}_{y}.jpg"
            crop.save(p)
            crops.append(p)
    crops.append(image_path)  # always include the full image
    return crops


def evaluate(scores_csv: Path, labels: dict, true_csv: Path) -> dict:
    """Compare per-image scores against labels and compute F1."""
    rows = list(csv.DictReader(open(scores_csv, encoding="utf-8-sig")))
    if not rows:
        return {"f1": 0, "precision": 0, "recall": 0, "tp": 0, "fp": 0, "fn": 0}
    tp = fp = fn = 0
    for r in rows:
        true = labels.get(r["file_name"])
        if true is None:
            continue
        pred = int(r.get("pred", 0))
        if true == 1 and pred == 1: tp += 1
        elif true == 0 and pred == 1: fp += 1
        elif true == 1 and pred == 0: fn += 1
    P = tp / max(1, tp + fp) if (tp + fp) else 0
    R = tp / max(1, tp + fn) if (tp + fn) else 0
    return {"f1": round(2 * P * R / max(1e-9, P + R) if (P + R) else 0, 4),
            "precision": round(P, 4), "recall": round(R, 4),
            "tp": tp, "fp": fp, "fn": fn}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--images-dir", required=True, type=Path)
    p.add_argument("--labels", required=True, type=Path)
    p.add_argument("--manifest", type=Path, default=None,
                   help="Optional manifest.csv; if absent, all images in --images-dir are scored.")
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--device", default="0")
    p.add_argument("--imgsz-list", default="640,896,1280",
                   help="Comma-separated list of imgsz values to grid-search.")
    p.add_argument("--tile-list", default="0,640",
                   help="Comma-separated tile sizes; 0 = no tiling (full image only).")
    p.add_argument("--threshold", type=float, default=0.3)
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    labels = (raw_labels if isinstance(raw_labels, dict)
              else {e["file_name"]: int(e["label"]) for e in raw_labels if "file_name" in e})

    model = YOLO(str(args.model))
    imgsz_list = [int(s) for s in args.imgsz_list.split(",") if s]
    tile_list = [int(s) for s in args.tile_list.split(",") if s]

    image_paths = sorted(p for p in args.images_dir.iterdir()
                        if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

    grid = []
    for imgsz in imgsz_list:
        for tile in tile_list:
            run_dir = args.output_dir / f"imgsz{imgsz}_tile{tile}"
            run_dir.mkdir(parents=True, exist_ok=True)
            tmp = Path(tempfile.mkdtemp(prefix="tiles_"))
            per_image = []
            for img in image_paths:
                if tile > 0:
                    crops = tile_image(img, tmp, tile, 0.25)
                    score = max(yolo_score_image(model, c, imgsz, args.device) for c in crops)
                else:
                    score = yolo_score_image(model, img, imgsz, args.device)
                per_image.append({
                    "file_name": img.name, "score": round(score, 6),
                    "pred": 1 if score >= args.threshold else 0,
                })
            csv_path = run_dir / "per_image_scores.csv"
            with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(per_image[0].keys()))
                w.writeheader()
                w.writerows(per_image)
            metrics = evaluate(csv_path, labels, args.manifest)
            metrics["imgsz"] = imgsz
            metrics["tile"] = tile
            grid.append(metrics)
            print(f"  imgsz={imgsz} tile={tile} → F1={metrics['f1']} P={metrics['precision']} R={metrics['recall']}",
                  flush=True)

    grid.sort(key=lambda m: -m["f1"])
    grid_path = args.output_dir / "grid_search.md"
    with open(grid_path, "w") as f:
        f.write("# Multi-scale + tile grid search\n\n")
        f.write("| imgsz | tile | F1 | P | R | TP | FP | FN |\n")
        f.write("|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for m in grid:
            f.write(f"| {m['imgsz']} | {m['tile']} | {m['f1']} | "
                    f"{m['precision']} | {m['recall']} | "
                    f"{m['tp']} | {m['fp']} | {m['fn']} |\n")
    print(f"\nbest config: imgsz={grid[0]['imgsz']} tile={grid[0]['tile']} F1={grid[0]['f1']}")
    print(f"wrote {grid_path}")


if __name__ == "__main__":
    main()