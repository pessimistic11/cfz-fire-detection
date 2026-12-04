"""Replay an N3 OOF member exactly and quantify score reproducibility."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def compare_scores(registered: dict[str, float], fresh: dict[str, float], tolerance: float) -> dict:
    if set(registered) != set(fresh):
        raise ValueError("registered and fresh members differ")
    rows = []
    for name in sorted(registered, key=str.casefold):
        delta = fresh[name] - registered[name]
        rows.append({"file_name": name, "registered": registered[name], "fresh": fresh[name], "delta": delta, "abs_delta": abs(delta)})
    absolute = sorted(row["abs_delta"] for row in rows)
    return {
        "members": len(rows),
        "tolerance": tolerance,
        "within_tolerance": sum(value <= tolerance for value in absolute),
        "max_abs_delta": max(absolute, default=0.0),
        "mean_abs_delta": sum(absolute) / len(absolute) if absolute else 0.0,
        "p95_abs_delta": absolute[max(0, int(len(absolute) * 0.95) - 1)] if absolute else 0.0,
        "top_differences": sorted(rows, key=lambda row: row["abs_delta"], reverse=True)[:20],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--prediction-csv", type=Path, required=True)
    parser.add_argument("--weight", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--device", default="0")
    parser.add_argument("--tolerance", type=float, default=1e-6)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refuse existing output: {args.output}")
    with args.manifest.open(newline="", encoding="utf-8-sig") as handle:
        manifest = [row for row in csv.DictReader(handle) if int(row["fold"]) == args.fold]
    with args.prediction_csv.open(newline="", encoding="utf-8-sig") as handle:
        registered = {row["file_name"]: float(row["max_conf"]) for row in csv.DictReader(handle)}
    sources = [str((args.image_dir / row["file_name"]).resolve()) for row in manifest]
    from ultralytics import YOLO
    model = YOLO(str(args.weight))
    results = model.predict(source=sources, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False, stream=False)
    if len(results) != len(manifest):
        raise ValueError("fresh result count differs from manifest")
    fresh = {}
    for row, result in zip(manifest, results):
        confidences = result.boxes.conf.detach().cpu().tolist() if result.boxes is not None else []
        fresh[row["file_name"]] = max(confidences, default=0.0)
    payload = {
        "schema_version": 1,
        "protocol": "exact_n3_oof_prediction_replay",
        "fold": args.fold,
        "weight": str(args.weight),
        "prediction_csv": str(args.prediction_csv),
        **compare_scores(registered, fresh, args.tolerance),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in ("members", "within_tolerance", "max_abs_delta", "mean_abs_delta", "p95_abs_delta")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

