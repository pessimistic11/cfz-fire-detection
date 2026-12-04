"""Merge frozen label-blind B5 OOF predictions with truth exactly once and decide promotion."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "school_selection_20260826" / "b5_candidate_reviewer.json"
DEFAULT_TRUTH = PROJECT_ROOT / "data" / "n3_20260820" / "official1100_grouped_folds.csv"


def binary_metrics(truth: list[int], predictions: list[int]) -> dict:
    if len(truth) != len(predictions) or not truth:
        raise ValueError("truth and predictions must be non-empty and aligned")
    tp = sum(y == 1 and p == 1 for y, p in zip(truth, predictions))
    fp = sum(y == 0 and p == 1 for y, p in zip(truth, predictions))
    fn = sum(y == 1 and p == 0 for y, p in zip(truth, predictions))
    tn = sum(y == 0 and p == 0 for y, p in zip(truth, predictions))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {"members": len(truth), "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1}


def load_predictions(root: Path) -> list[dict]:
    rows = []
    for fold in range(5):
        path = root / f"fold{fold}" / "label_blind_predictions.jsonl"
        if not path.is_file():
            raise FileNotFoundError(path)
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if int(row["fold"]) != fold:
                    raise ValueError(f"fold mismatch inside {path}")
                rows.append(row)
    return rows


def evaluate(prediction_root: Path, truth_path: Path, config: dict) -> tuple[list[dict], dict]:
    with truth_path.open("r", encoding="utf-8-sig", newline="") as handle:
        truth_rows = list(csv.DictReader(handle))
    predictions = load_predictions(prediction_root)
    expected = int(config["expected_images"])
    if len(truth_rows) != expected or len(predictions) != expected:
        raise ValueError(f"expected {expected} truth and prediction rows")
    by_name = {row["file_name"]: row for row in predictions}
    if len(by_name) != expected:
        raise ValueError("duplicate prediction file_name")
    paired = []
    for truth in truth_rows:
        prediction = by_name.get(truth["file_name"])
        if prediction is None:
            raise ValueError(f"missing prediction for {truth['file_name']}")
        if int(prediction["fold"]) != int(truth["fold"]):
            raise ValueError(f"truth/prediction fold mismatch for {truth['file_name']}")
        if prediction["original_sha256"] != truth["sha256"]:
            raise ValueError(f"image SHA mismatch for {truth['file_name']}")
        if not prediction.get("label_blinded") or not prediction.get("eligible_for_promotion_metrics"):
            raise ValueError("non-formal prediction entered promotion evaluation")
        paired.append({
            "file_name": truth["file_name"],
            "source_family": truth["source_family"],
            "fold": int(truth["fold"]),
            "truth": int(truth["label"]),
            "b0_label": int(prediction["b0_label"]),
            "b5_label": int(prediction["b5_label"]),
            "b0_score": float(prediction["b0_score"]),
            "review_eligible": bool(prediction["review_eligible"]),
            "candidate_count": len(prediction["candidate_visible_fire_probabilities"]),
            "max_visible_fire_probability": max(prediction["candidate_visible_fire_probabilities"], default=None),
            "fusion_reason": prediction["fusion_reason"],
        })
    truth_values = [row["truth"] for row in paired]
    b0_values = [row["b0_label"] for row in paired]
    b5_values = [row["b5_label"] for row in paired]
    b0 = binary_metrics(truth_values, b0_values)
    b5 = binary_metrics(truth_values, b5_values)
    folds = {}
    for fold in range(5):
        members = [row for row in paired if row["fold"] == fold]
        folds[str(fold)] = {
            "source_families": sorted({row["source_family"] for row in members}),
            "b0": binary_metrics([row["truth"] for row in members], [row["b0_label"] for row in members]),
            "b5": binary_metrics([row["truth"] for row in members], [row["b5_label"] for row in members]),
        }
    fp_to_tn = sum(row["truth"] == 0 and row["b0_label"] == 1 and row["b5_label"] == 0 for row in paired)
    tp_to_fn = sum(row["truth"] == 1 and row["b0_label"] == 1 and row["b5_label"] == 0 for row in paired)
    thresholds = config["promotion"]
    passed = b5["f1"] >= float(thresholds["oof_f1_min"]) and b5["recall"] >= float(thresholds["oof_recall_min"])
    report = {
        "schema_version": 1,
        "protocol": config["protocol"],
        "members": len(paired),
        "b0": b0,
        "b5": b5,
        "delta": {"f1": b5["f1"] - b0["f1"], "recall": b5["recall"] - b0["recall"], "precision": b5["precision"] - b0["precision"]},
        "error_exchange": {"fp_to_tn": fp_to_tn, "tp_to_fn": tp_to_fn},
        "routing": {
            "review_eligible": sum(row["review_eligible"] for row in paired),
            "review_trigger_rate": sum(row["review_eligible"] for row in paired) / len(paired),
            "fusion_reason_counts": dict(sorted(Counter(row["fusion_reason"] for row in paired).items())),
        },
        "folds": folds,
        "promotion": {
            "f1_min": float(thresholds["oof_f1_min"]),
            "recall_min": float(thresholds["oof_recall_min"]),
            "passed": passed,
            "decision": "PROMOTE_B5" if passed else "REJECT_B5_KEEP_B0",
        },
    }
    return paired, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--truth", type=Path, default=DEFAULT_TRUTH)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    paired, report = evaluate(args.prediction_root, args.truth, config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "paired_predictions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    (args.output_dir / "b5_evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
