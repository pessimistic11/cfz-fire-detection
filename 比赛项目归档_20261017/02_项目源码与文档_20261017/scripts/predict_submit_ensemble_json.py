"""YOLO multi-model ensemble (weighted-average) image-level prediction.

Reads N (model_path, weight) pairs, runs each on the images, weight-averages
the fire-class scores, and thresholds. Used for `mode: ensemble` candidates
in candidates_val.yaml.

Usage:
    python -m scripts.predict_submit_ensemble_json \\
        --images-dir F:/AI/fire_project/datasets/fire_yolo/images/val \\
        --output-json-path F:/AI/fire_project/runs/submission_factory_val/submission_fusion6nano_conf007.json \\
        --threshold 0.07 --device 0 \\
        --model F:/AI/fire_project/runs/yolo11n_baseline_seed20260626/weights/best.pt --weight 0.3 \\
        --model F:/AI/fire_project/runs/yolo11n_img640_seed20260631_lr003/weights/best.pt --weight 0.2
"""
from __future__ import annotations
import argparse
import csv
import json
import sys
from pathlib import Path

# Note: ultralytics is imported lazily inside main() so the runtime
# blind-path guard can fire on --images-dir BEFORE the heavy ultralytics
# import. See scripts/blind_path_guard.py for the rationale.


def score_folder(model, image_paths, imgsz: int, device: str) -> dict[str, float]:
    out = {}
    for img in image_paths:
        r = model.predict(source=str(img), imgsz=imgsz, device=device,
                          verbose=False)[0]
        out[img.name] = float(r.boxes.conf.max().item()) if r.boxes is not None and len(r.boxes) > 0 else 0.0
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images-dir", required=True, type=Path)
    p.add_argument("--output-json-path", required=True, type=Path)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--device", default="0")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--model", action="append", required=True, type=Path,
                   help="Repeat --model PATH --weight W pairs.")
    p.add_argument("--weight", action="append", required=True, type=float,
                   help="Same order as --model.")
    args = p.parse_args()

    # Runtime blind-path guard: refuse to predict on any blind pool or
    # the lockbox. Runs before any directory read or model load.
    from scripts.blind_path_guard import assert_not_blind_path
    args.images_dir = assert_not_blind_path(args.images_dir, kind="--images-dir")

    if len(args.model) != len(args.weight):
        raise SystemExit("--model and --weight must be repeated the same number of times")

    image_paths = sorted(p for p in args.images_dir.iterdir()
                        if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

    print(f"Loading {len(args.model)} models ...", file=sys.stderr)
    from ultralytics import YOLO
    models = [(YOLO(str(m)), float(w)) for m, w in zip(args.model, args.weight)]

    per_image_scores: dict[str, list[float]] = {p.name: [] for p in image_paths}
    for mdl, w in models:
        s = score_folder(mdl, image_paths, args.imgsz, args.device)
        for fn in per_image_scores:
            per_image_scores[fn].append(s.get(fn, 0.0) * w)
        print(f"  scored model weight={w}", file=sys.stderr)

    submission: dict[str, int] = {}
    per_image = []
    for fn, weighted in per_image_scores.items():
        agg = sum(weighted)
        pred = 1 if agg >= args.threshold else 0
        submission[fn] = pred
        per_image.append({"file_name": fn, "score": round(agg, 6),
                          "pred": pred, "threshold": args.threshold})

    args.output_json_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_json_path.write_text(
        json.dumps(submission, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"wrote {args.output_json_path} (n={len(submission)}, pos={sum(submission.values())})",
          file=sys.stderr)

    csv_path = args.output_json_path.with_name(args.output_json_path.stem + ".details.csv")
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_image[0].keys()))
        w.writeheader()
        w.writerows(per_image)
    print(f"wrote {csv_path}", file=sys.stderr)


if __name__ == "__main__":
    main()