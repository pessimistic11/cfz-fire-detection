"""YOLO single-model image-level prediction on a folder of images.

Reads --images-dir + --output-json-path, runs YOLO at --threshold on each
image, and writes a JSON {filename: 0|1} (highest-confidence fire prob
above threshold → 1). Also writes a per_image_scores.csv with the score
and pred for transparency.

Usage:
    python -m scripts.predict_submit_json \\
        --model F:/AI/fire_project/runs/yolo11n_baseline_seed20260626/weights/best.pt \\
        --images-dir F:/AI/fire_project/datasets/fire_yolo/images/val \\
        --output-json-path F:/AI/fire_project/runs/submission_factory_val/submission_seed31_solo_conf018.json \\
        --threshold 0.18 --device 0
"""
from __future__ import annotations
import argparse
import csv
import json
import sys
from pathlib import Path

# Note: ultralytics is imported lazily inside main() so the runtime
# blind-path guard can fire on --images-dir BEFORE the heavy ultralytics
# import. See scripts/blind_path_guard.py for the rationale; this also
# keeps --help cheap on the stdlib-only test environment.


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--images-dir", required=True, type=Path)
    p.add_argument("--output-json-path", required=True, type=Path)
    p.add_argument("--per-image-csv", type=Path, default=None,
                   help="Optional path for per_image_scores.csv (defaults next to json).")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--device", default="0")
    p.add_argument("--imgsz", type=int, default=640)
    args = p.parse_args()

    # Runtime blind-path guard: refuse to predict on any blind pool or
    # the lockbox. Runs before any directory read or model load.
    from scripts.blind_path_guard import assert_not_blind_path
    args.images_dir = assert_not_blind_path(args.images_dir, kind="--images-dir")

    if not args.images_dir.exists():
        raise SystemExit(f"images dir not found: {args.images_dir}")
    image_paths = sorted(p for p in args.images_dir.iterdir()
                        if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

    print(f"Loading {args.model} ...", file=sys.stderr)
    from ultralytics import YOLO
    model = YOLO(str(args.model))

    submission: dict[str, int] = {}
    per_image = []
    for img in image_paths:
        r = model.predict(source=str(img), imgsz=args.imgsz,
                          device=args.device, verbose=False)[0]
        score = 0.0
        if r.boxes is not None and len(r.boxes) > 0:
            score = float(r.boxes.conf.max().item())
        pred = 1 if score >= args.threshold else 0
        submission[img.name] = pred
        per_image.append({
            "file_name": img.name, "score": round(score, 6),
            "pred": pred, "threshold": args.threshold,
        })

    args.output_json_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_json_path.write_text(
        json.dumps(submission, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"wrote {args.output_json_path} (n={len(submission)}, pos={sum(submission.values())})",
          file=sys.stderr)

    csv_path = args.per_image_csv or args.output_json_path.with_name(
        args.output_json_path.stem + ".details.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_image[0].keys()))
        w.writeheader()
        w.writerows(per_image)
    print(f"wrote {csv_path}", file=sys.stderr)


if __name__ == "__main__":
    main()