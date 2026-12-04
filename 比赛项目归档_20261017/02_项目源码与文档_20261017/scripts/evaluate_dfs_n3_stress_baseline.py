"""Freeze the N3 seed23 baseline on the released DFS negative stress set."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.prepare_dfs_semantic_review import make_sheets


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT_ROOT / "data" / "dfs_reliability_20260829"
DEFAULT_OUTPUT = PROJECT_ROOT / "runs" / "dfs_reliability_20260829" / "baseline_stress"
DEFAULT_MODEL = (
    PROJECT_ROOT
    / "runs" / "n3_20260820" / "recovered" / "extracted" / "n3_runs_20260820"
    / "final" / "yolo11n_official1100_seed20260723" / "weights" / "last.pt"
)
MODEL_SHA256 = "957b9c5a4c4584029ee6f0b0ba0f9b50f12490e0c802a63ae494743b4aff14d9"
THRESHOLD = 0.0061644616


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, fields: Sequence[str], rows: Iterable[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise ValueError("percentile requires at least one value")
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def metrics_for(rows: Sequence[dict[str, object]]) -> dict[str, object]:
    scores = [float(row["score"]) for row in rows]
    fp = sum(int(row["prediction"]) for row in rows)
    total = len(rows)
    tn = total - fp
    return {
        "members": total,
        "false_positives": fp,
        "true_negatives": tn,
        "false_positive_rate": fp / total if total else 0.0,
        "specificity": tn / total if total else 0.0,
        "score_min": min(scores) if scores else None,
        "score_median": percentile(scores, 0.50) if scores else None,
        "score_p90": percentile(scores, 0.90) if scores else None,
        "score_p95": percentile(scores, 0.95) if scores else None,
        "score_max": max(scores) if scores else None,
    }


def evaluate(root: Path, output: Path, model: Path) -> dict[str, object]:
    root = root.resolve()
    output = output.resolve()
    model = model.resolve()
    stress_path = root / "manifests" / "dfs_negative_stress_allowlist.csv"
    release_summary = json.loads((root / "semantic_release_summary.json").read_text(encoding="utf-8"))
    if sha256(stress_path) != release_summary["manifest_sha256"][stress_path.name]:
        raise RuntimeError("stress allowlist hash does not match semantic release")
    if not model.is_file() or sha256(model) != MODEL_SHA256:
        raise RuntimeError("frozen N3 seed23 model is missing or has the wrong SHA256")

    source = read_csv(stress_path)
    if len(source) != int(release_summary["stress_members"]):
        raise RuntimeError("stress allowlist member count does not match semantic release")
    if len({row["sha256"] for row in source}) != len(source):
        raise RuntimeError("stress allowlist contains duplicate SHA256 members")
    if not all(
        row["split"] == "stress" and row["label"] == "0" and row["training_allowed"] == "1"
        for row in source
    ):
        raise RuntimeError("stress allowlist contract is invalid")
    if not all(Path(row["image_path"]).is_file() for row in source):
        raise RuntimeError("one or more stress images are missing")

    predictions: list[dict[str, object]] = []
    for row in source:
        score = float(row["n3_seed23_score"])
        prediction = int(score >= THRESHOLD)
        predictions.append(
            {
                **row,
                "score": score,
                "threshold": THRESHOLD,
                "prediction": prediction,
                "outcome": "FP" if prediction else "TN",
            }
        )
    predictions.sort(key=lambda row: str(row["review_id"]))

    by_subtype: dict[str, dict[str, object]] = {}
    for subtype in sorted({str(row["negative_subtype"]) for row in predictions}):
        by_subtype[subtype] = metrics_for(
            [row for row in predictions if row["negative_subtype"] == subtype]
        )
    by_semantic_decision: dict[str, dict[str, object]] = {}
    for decision in sorted({str(row["semantic_decision"]) for row in predictions}):
        by_semantic_decision[decision] = metrics_for(
            [row for row in predictions if row["semantic_decision"] == decision]
        )

    output.mkdir(parents=True, exist_ok=True)
    prediction_fields = tuple(predictions[0])
    predictions_path = output / "n3_seed23_stress_predictions.csv"
    write_csv(predictions_path, prediction_fields, predictions)
    false_positives = sorted(
        (row for row in predictions if row["outcome"] == "FP"),
        key=lambda row: (-float(row["score"]), str(row["review_id"])),
    )
    top_path = output / "n3_seed23_top_false_positives.csv"
    write_csv(top_path, prediction_fields, false_positives)

    sheet_rows: list[dict[str, str]] = []
    for row in false_positives[:60]:
        sheet_rows.append(
            {
                **{key: str(value) for key, value in row.items()},
                "n3_seed23_score": str(row["score"]),
                "semantic_tier": str(row["negative_subtype"]),
                "manual_status": f"FP @ {THRESHOLD:.10f}",
            }
        )
    sheets = make_sheets(
        sheet_rows,
        output / "contact_sheets",
        prefix="n3_seed23_stress_top_fp",
    )

    overall = metrics_for(predictions)
    result: dict[str, object] = {
        "schema_version": 1,
        "protocol": "dfs_n3_seed23_negative_stress_baseline_20260829",
        "score_reuse": True,
        "score_reuse_reason": "scores were precomputed on the identical SHA-frozen images with Ultralytics batch=1, imgsz=640 and conf=0.001 during Stage A",
        "model_path": str(model),
        "model_sha256": MODEL_SHA256,
        "threshold": THRESHOLD,
        "threshold_source": "N3 seed20260723 source-isolated OOF calibration",
        "stress_manifest": str(stress_path),
        "stress_manifest_sha256": sha256(stress_path),
        "overall": overall,
        "by_negative_subtype": by_subtype,
        "by_semantic_decision": by_semantic_decision,
        "outcome_counts": dict(sorted(Counter(str(row["outcome"]) for row in predictions).items())),
        "contact_sheets": len(sheets),
        "predictions_sha256": sha256(predictions_path),
        "top_false_positives_sha256": sha256(top_path),
    }
    (output / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    evaluate(args.root, args.output, args.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
