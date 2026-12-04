"""Evaluate one frozen horizontal-flip TTA configuration on official dev."""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageOps

from scripts.phase_b_dev_metrics import (
    EXPECTED_DEV_COUNT,
    PUBLIC_THRESHOLD,
    VAL_IMAGES_DIR,
    _bbox_bucket_recall,
    _metrics_from_rows,
    _paired_image_bootstrap,
    _sha256_file,
)

MODEL = Path(r"F:\AI\fire_project\runs\phase_b_20260810\yolo11n_official880_seed20260721\weights\best.pt")
BASELINE_METRICS = Path(r"F:\AI\fire_project\runs\phase_b_20260810\yolo11n_official880_seed20260721\dev_metrics.json")
OUTPUT = Path(r"F:\AI\fire_project\runs\phase_c_20260810\phase_c_horizontal_flip_tta_seed20260721_v2.json")
IMGSZ = 640
BASELINE_F1 = 0.9208211143695015
MIN_F1 = BASELINE_F1 + 0.005
MAX_LATENCY_RATIO = 1.8


def fuse_scores(
    baseline_rows: list[dict], original_scores: list[float], flipped_scores: list[float], threshold: float,
) -> list[dict]:
    if not (len(baseline_rows) == len(original_scores) == len(flipped_scores)):
        raise ValueError("TTA score arrays must align with baseline rows")
    output = []
    for row, original, flipped in zip(baseline_rows, original_scores, flipped_scores):
        score = (float(original) + float(flipped)) / 2.0
        output.append({
            "file_name": row["file_name"],
            "true_label": int(row["true_label"]),
            "max_conf": score,
            "pred": int(score >= threshold),
            "min_bbox_area": row.get("min_bbox_area"),
            "original_score": float(original),
            "flipped_score": float(flipped),
        })
    return output


def _max_scores(results: list) -> list[float]:
    scores = []
    for result in results:
        boxes = result.boxes
        scores.append(float(boxes.conf.max().item()) if boxes is not None and len(boxes) else 0.0)
    return scores


def _score_map(results: list) -> dict[str, float]:
    scores = _max_scores(results)
    mapping = {
        Path(result.path).name.casefold(): score
        for result, score in zip(results, scores)
    }
    if len(mapping) != len(results):
        raise ValueError("prediction result filenames must be unique")
    return mapping


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--baseline-metrics", type=Path, default=BASELINE_METRICS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--threshold", type=float, default=PUBLIC_THRESHOLD)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"refuse existing output: {args.output}")
    if not args.model.is_file() or not args.baseline_metrics.is_file():
        raise FileNotFoundError("model or baseline metrics missing")

    baseline_payload = json.loads(args.baseline_metrics.read_text(encoding="utf-8"))
    baseline_rows = baseline_payload["per_image"]
    if len(baseline_rows) != EXPECTED_DEV_COUNT:
        raise ValueError(f"baseline must contain {EXPECTED_DEV_COUNT} images")
    image_paths = [VAL_IMAGES_DIR / row["file_name"] for row in baseline_rows]
    missing = [str(path) for path in image_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"dev images missing: {missing}")

    from ultralytics import YOLO
    import torch

    args.output.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.model))
    with tempfile.TemporaryDirectory(prefix="phase_c_flip_", dir=args.output.parent) as tmp:
        flip_dir = Path(tmp)
        flipped_paths = []
        for index, path in enumerate(image_paths):
            flipped_path = flip_dir / f"{index:04d}.png"
            with Image.open(path) as image:
                ImageOps.mirror(image.convert("RGB")).save(flipped_path, format="PNG")
            flipped_paths.append(flipped_path)

        model.predict(source=str(image_paths[0]), imgsz=IMGSZ, conf=0.001, device=0, verbose=False)
        torch.cuda.synchronize()
        started = time.perf_counter()
        original_results = model.predict(
            source=str(VAL_IMAGES_DIR),
            imgsz=IMGSZ, conf=0.001, device=0, verbose=False,
        )
        torch.cuda.synchronize()
        original_seconds = time.perf_counter() - started

        started = time.perf_counter()
        flipped_results = model.predict(
            source=str(flip_dir),
            imgsz=IMGSZ, conf=0.001, device=0, verbose=False,
        )
        torch.cuda.synchronize()
        flipped_seconds = time.perf_counter() - started

    original_map = _score_map(original_results)
    flipped_map = _score_map(flipped_results)
    original_scores = [original_map[row["file_name"].casefold()] for row in baseline_rows]
    flipped_scores = [flipped_map[f"{index:04d}.png"] for index in range(len(baseline_rows))]
    original_score_delta = max(
        abs(score - float(row["max_conf"]))
        for score, row in zip(original_scores, baseline_rows)
    )
    if original_score_delta > 0.005:
        raise RuntimeError(
            "original-image inference does not reproduce frozen Phase B scores; "
            f"max_abs_delta={original_score_delta}"
        )
    rows = fuse_scores(baseline_rows, original_scores, flipped_scores, args.threshold)
    total_seconds = original_seconds + flipped_seconds
    result = {
        "kind": "phase_c_horizontal_flip_tta",
        "seed": 20260721,
        "model": str(args.model),
        "model_sha256": _sha256_file(args.model),
        "baseline_metrics": str(args.baseline_metrics),
        "baseline_metrics_sha256": _sha256_file(args.baseline_metrics),
        "imgsz": IMGSZ,
        "fusion": "equal_mean_original_horizontal_flip",
        "threshold": args.threshold,
        "member_count": len(rows),
        "baseline_reproduction": {
            "max_abs_original_score_delta": original_score_delta,
            "maximum_allowed_delta": 0.005,
        },
        "metrics": _metrics_from_rows(rows),
        "bbox_bucket_recall": _bbox_bucket_recall(rows),
        "paired_image_bootstrap": _paired_image_bootstrap([rows]),
        "timing": {
            "original_seconds": original_seconds,
            "flipped_seconds": flipped_seconds,
            "tta_total_seconds": total_seconds,
            "latency_ratio": total_seconds / original_seconds,
            "original_ms_per_image": original_seconds * 1000 / len(rows),
            "tta_ms_per_image": total_seconds * 1000 / len(rows),
        },
        "promotion_gate": {
            "baseline_f1": BASELINE_F1,
            "minimum_f1": MIN_F1,
            "maximum_latency_ratio": MAX_LATENCY_RATIO,
        },
        "per_image": rows,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"metrics": result["metrics"], "timing": result["timing"]}, indent=2))
    print(f"WROTE {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
