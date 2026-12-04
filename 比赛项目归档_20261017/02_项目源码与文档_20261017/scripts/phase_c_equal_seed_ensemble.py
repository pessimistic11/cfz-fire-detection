"""Evaluate the frozen Phase B three-seed equal-score ensemble once."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.phase_b_dev_metrics import (
    EXPECTED_DEV_COUNT,
    PUBLIC_THRESHOLD,
    _bbox_bucket_recall,
    _metrics_from_rows,
    _paired_image_bootstrap,
    _sha256_file,
)

SEEDS = (20260721, 20260722, 20260723)
PHASE_B_ROOT = Path(r"F:\AI\fire_project\runs\phase_b_20260810")
OUTPUT_PATH = Path(r"F:\AI\fire_project\runs\phase_c_20260810\phase_c_equal_seed_ensemble_v1.json")
BASELINE_MEAN_F1 = 0.9184503141669483
MIN_F1 = BASELINE_MEAN_F1 + 0.005


def build_equal_ensemble(input_paths: list[Path], threshold: float) -> dict:
    if len(input_paths) != 3:
        raise ValueError("equal ensemble requires exactly three seed inputs")
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in input_paths]
    rows_by_seed = [payload["per_image"] for payload in payloads]
    if any(len(rows) != EXPECTED_DEV_COUNT for rows in rows_by_seed):
        raise ValueError(f"each seed must contain exactly {EXPECTED_DEV_COUNT} images")

    names = [[row["file_name"] for row in rows] for rows in rows_by_seed]
    if any(current != names[0] for current in names[1:]):
        raise ValueError("seed prediction members or ordering differ")

    ensemble_rows = []
    for index, file_name in enumerate(names[0]):
        source_rows = [rows[index] for rows in rows_by_seed]
        true_labels = {int(row["true_label"]) for row in source_rows}
        bbox_areas = {row.get("min_bbox_area") for row in source_rows}
        if len(true_labels) != 1 or len(bbox_areas) != 1:
            raise ValueError(f"ground-truth metadata differs for {file_name}")
        score = sum(float(row["max_conf"]) for row in source_rows) / 3.0
        ensemble_rows.append({
            "file_name": file_name,
            "true_label": true_labels.pop(),
            "max_conf": score,
            "pred": int(score >= threshold),
            "min_bbox_area": bbox_areas.pop(),
            "seed_scores": [float(row["max_conf"]) for row in source_rows],
        })

    return {
        "kind": "phase_c_equal_seed_score_ensemble",
        "seeds": list(SEEDS),
        "weights": [1 / 3, 1 / 3, 1 / 3],
        "threshold": threshold,
        "member_count": len(ensemble_rows),
        "inputs": [
            {
                "path": str(path),
                "sha256": _sha256_file(path),
                "best_pt_sha256": payload["seed"]["best_pt_sha256"],
            }
            for path, payload in zip(input_paths, payloads)
        ],
        "metrics": _metrics_from_rows(ensemble_rows),
        "bbox_bucket_recall": _bbox_bucket_recall(ensemble_rows),
        "paired_image_bootstrap": _paired_image_bootstrap([ensemble_rows]),
        "promotion_gate": {
            "baseline_phase_b_mean_f1": BASELINE_MEAN_F1,
            "minimum_f1": MIN_F1,
        },
        "per_image": ensemble_rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-b-root", type=Path, default=PHASE_B_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--threshold", type=float, default=PUBLIC_THRESHOLD)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"refuse existing output: {args.output}")
    inputs = [
        args.phase_b_root / f"yolo11n_official880_seed{seed}" / "dev_metrics.json"
        for seed in SEEDS
    ]
    missing = [str(path) for path in inputs if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing formal seed metrics: {missing}")
    result = build_equal_ensemble(inputs, args.threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))
    print(f"WROTE {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
