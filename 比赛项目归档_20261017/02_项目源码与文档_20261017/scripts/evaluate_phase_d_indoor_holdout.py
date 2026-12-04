"""Evaluate a Phase D YOLO model on the frozen Indoor v2 holdout."""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

from scripts.phase_b_dev_metrics import PUBLIC_THRESHOLD, _sha256_file

HOLDOUT_ROOT = Path(r"F:\AI\fire_project\datasets\indoor_v2_20260810\holdout")
DEFAULT_RUN = Path(r"F:\AI\fire_project\runs\phase_d_20260813\yolo11n_official880_indoor293_seed20260721")


def compute_metrics(rows: list[dict]) -> dict:
    tp = sum(row["true_label"] == 1 and row["pred"] == 1 for row in rows)
    fp = sum(row["true_label"] == 0 and row["pred"] == 1 for row in rows)
    fn = sum(row["true_label"] == 1 and row["pred"] == 0 for row in rows)
    tn = sum(row["true_label"] == 0 and row["pred"] == 0 for row in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": len(rows), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall,
        "smoke_only_specificity": specificity, "f1": f1,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--holdout-root", type=Path, default=HOLDOUT_ROOT)
    parser.add_argument("--threshold", type=float, default=PUBLIC_THRESHOLD)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args(argv)
    output = args.run_dir / "indoor_holdout_metrics.json"
    if output.exists():
        raise FileExistsError(f"refuse existing output: {output}")
    model_path = args.run_dir / "weights" / "best.pt"
    manifest_path = args.holdout_root / "manifest.csv"
    if not model_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("best.pt or Indoor holdout manifest missing")
    with manifest_path.open(encoding="utf-8-sig", newline="") as handle:
        manifest_rows = list(csv.DictReader(handle))
    if len(manifest_rows) != 872:
        raise ValueError(f"Indoor holdout must contain 872 rows, got {len(manifest_rows)}")
    image_paths = [args.holdout_root / row["file_name"] for row in manifest_rows]
    missing = [str(path) for path in image_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Indoor holdout images missing: {missing[:5]}")

    from ultralytics import YOLO
    import torch
    model = YOLO(str(model_path))
    model.predict(source=str(image_paths[0]), imgsz=args.imgsz, conf=0.001, device=0, verbose=False)
    torch.cuda.synchronize()
    started = time.perf_counter()
    results = model.predict(
        source=str(args.holdout_root / "images"), imgsz=args.imgsz,
        conf=0.001, device=0, verbose=False,
    )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    score_map = {}
    for result in results:
        boxes = result.boxes
        score_map[Path(result.path).name.casefold()] = (
            float(boxes.conf.max().item()) if boxes is not None and len(boxes) else 0.0
        )
    if len(score_map) != len(manifest_rows):
        raise ValueError(f"prediction count mismatch: {len(score_map)} vs {len(manifest_rows)}")

    per_image = []
    for row, path in zip(manifest_rows, image_paths):
        score = score_map[path.name.casefold()]
        per_image.append({
            "file_name": row["file_name"], "family": row["family"],
            "true_label": int(row["label"]), "max_conf": score,
            "pred": int(score >= args.threshold),
        })
    by_family: dict[str, list[dict]] = defaultdict(list)
    for row in per_image:
        by_family[row["family"]].append(row)
    payload = {
        "kind": "phase_d_indoor_holdout_evaluation",
        "model": str(model_path), "model_sha256": _sha256_file(model_path),
        "manifest": str(manifest_path), "manifest_sha256": _sha256_file(manifest_path),
        "threshold": args.threshold, "imgsz": args.imgsz,
        "elapsed_seconds": elapsed, "ms_per_image": elapsed * 1000 / len(per_image),
        "metrics": compute_metrics(per_image),
        "metrics_by_family": {family: compute_metrics(rows) for family, rows in sorted(by_family.items())},
        "per_image": per_image,
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    complete = {
        "kind": "phase_d_indoor_holdout_complete", "exit_code": 0,
        "metrics_sha256": _sha256_file(output), "member_count": len(per_image),
    }
    (args.run_dir / "indoor_holdout_complete.json").write_text(
        json.dumps(complete, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(json.dumps(payload["metrics"], ensure_ascii=False, indent=2))
    print(f"WROTE {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
