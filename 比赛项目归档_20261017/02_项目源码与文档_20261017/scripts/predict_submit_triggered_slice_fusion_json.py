"""YOLO ensemble + triggered slice-compensation prediction (factory runner).

Reads a candidate spec from configs/candidates_val.yaml and runs:
  - The base weighted ensemble
  - The trigger model (separate from base; used to gate slice evaluation)
  - The slice model (used to score windows on trigger-band images)

Final prediction: fire if (base_score >= threshold) OR (base NO
AND trigger in [trigger_low, trigger_high] AND slice_score >= slice_threshold).

Used for `mode: triggered_slice` candidates.
"""
from __future__ import annotations
import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

from PIL import Image
import yaml

# Note: ultralytics is imported lazily inside main() so the runtime
# blind-path guard can fire on --images-dir BEFORE the heavy ultralytics
# import. See scripts/blind_path_guard.py for the rationale.


def score_image(model, image_path: Path, imgsz: int, device: str) -> float:
    r = model.predict(source=str(image_path), imgsz=imgsz, device=device, verbose=False)[0]
    if r.boxes is not None and len(r.boxes) > 0:
        return float(r.boxes.conf.max().item())
    return 0.0


def best_window_score(slice_model, image_path: Path, imgsz: int, tile: int,
                      overlap: float, device: str) -> tuple[float, int]:
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    stride = max(1, int(tile * (1 - overlap)))
    best = 0.0
    n = 0
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for y in range(0, max(1, h - tile + 1), stride):
            for x in range(0, max(1, w - tile + 1), stride):
                crop = img.crop((x, y, min(x + tile, w), min(y + tile, h)))
                p = td_p / f"t_{x}_{y}.jpg"
                crop.save(p)
                r = slice_model.predict(source=str(p), imgsz=imgsz, device=device, verbose=False)[0]
                if r.boxes is not None and len(r.boxes) > 0:
                    best = max(best, float(r.boxes.conf.max().item()))
                n += 1
    return best, n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--candidates", required=True, type=Path)
    p.add_argument("--candidate", required=True)
    p.add_argument("--images-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--device", default="0")
    p.add_argument("--imgsz", type=int, default=640)
    args = p.parse_args()

    # Runtime blind-path guard: refuse to predict on any blind pool or
    # the lockbox. Runs before any directory read or model load.
    from scripts.blind_path_guard import assert_not_blind_path
    args.images_dir = assert_not_blind_path(args.images_dir, kind="--images-dir")

    cfg = yaml.safe_load(args.candidates.read_text(encoding="utf-8"))
    target = next(c for c in cfg["candidates"] if c["name"] == args.candidate)
    if target["mode"] != "triggered_slice":
        raise SystemExit(f"candidate {args.candidate} is mode={target['mode']}, not triggered_slice")

    threshold = float(target["threshold"])
    trigger_low = float(target.get("trigger_low", 0.11))
    trigger_high = float(target.get("trigger_high", 0.15))
    slice_threshold = float(target.get("slice_threshold", 0.30))
    tile = int(target.get("tile", 640))
    overlap = float(target.get("overlap", 0.25))

    image_paths = sorted(p for p in args.images_dir.iterdir()
                        if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    print(f"Loading {len(target['models'])} base + trigger + slice models ...", file=sys.stderr)

    from ultralytics import YOLO
    base_models = [(YOLO(str(m["path"])), float(m["weight"]))
                   for m in target["models"]]
    trigger_model = YOLO(str(target["trigger_model"]))
    slice_model = YOLO(str(target["slice_model"]))

    per_image = []
    submission: dict[str, int] = {}
    for img in image_paths:
        base_scores = []
        for mdl, w in base_models:
            base_scores.append(score_image(mdl, img, args.imgsz, args.device) * w)
        base = sum(base_scores)
        trig = score_image(trigger_model, img, args.imgsz, args.device)
        base_pred = 1 if base >= threshold else 0
        in_band = trigger_low <= trig <= trigger_high
        if base_pred == 0 and in_band:
            slc, n_win = best_window_score(slice_model, img, args.imgsz, tile, overlap, args.device)
        else:
            slc, n_win = 0.0, 0
        promoted = (base_pred == 0 and in_band and slc >= slice_threshold)
        final = 1 if (base_pred == 1 or promoted) else 0
        submission[img.name] = final
        per_image.append({
            "file_name": img.name, "base_score": round(base, 6),
            "base_pred": base_pred, "trigger_score": round(trig, 6),
            "triggered": int(in_band), "slice_score": round(slc, 6),
            "window_count": n_win, "promoted": int(promoted),
            "final_pred": final,
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / f"submission_{args.candidate}.json"
    json_path.write_text(json.dumps(submission, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_path = args.output_dir / f"submission_{args.candidate}.details.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_image[0].keys()))
        w.writeheader()
        w.writerows(per_image)
    summary = {"n_total": len(submission),
               "n_pos": sum(submission.values()),
               "n_neg": sum(1 for v in submission.values() if v == 0)}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {json_path} (n={len(submission)}, pos={summary['n_pos']})", file=sys.stderr)
    print(f"wrote {csv_path}", file=sys.stderr)


if __name__ == "__main__":
    main()