"""Compare the frozen YOLO baseline with fixed YOLO-to-Qwen candidates."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def metrics(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    tp = sum(r["pred"] == 1 and r["true_label"] == 1 for r in rows)
    fp = sum(r["pred"] == 1 and r["true_label"] == 0 for r in rows)
    fn = sum(r["pred"] == 0 and r["true_label"] == 1 for r in rows)
    tn = sum(r["pred"] == 0 and r["true_label"] == 0 for r in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1}


def min_bbox_area(path: Path) -> float | None:
    if not path.is_file():
        return None
    areas = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 5:
            areas.append(float(parts[3]) * float(parts[4]))
    return min(areas) if areas else None


def bucket_recall(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rules = {
        "le_0.001": lambda x: x <= 0.001,
        "0.001_to_0.005": lambda x: 0.001 < x <= 0.005,
        "le_0.005": lambda x: x <= 0.005,
        "gt_0.005": lambda x: x > 0.005,
    }
    result = {}
    for name, predicate in rules.items():
        members = [r for r in rows if r["true_label"] == 1 and r["min_bbox_area"] is not None
                   and predicate(r["min_bbox_area"])]
        result[name] = {
            "n": len(members),
            "recall": sum(r["pred"] == 1 for r in members) / len(members) if members else None,
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-scores", required=True, type=Path)
    parser.add_argument("--labels-json", required=True, type=Path)
    parser.add_argument("--label-dir", required=True, type=Path)
    parser.add_argument("--proposal-summary", required=True, type=Path)
    parser.add_argument("--single-yolo-mean-ms", required=True, type=float)
    parser.add_argument("--candidate", action="append", nargs=3,
                        metavar=("NAME", "DECISIONS_CSV", "VERIFY_SUMMARY_JSON"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threshold", type=float, default=0.11)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refuse existing output: {args.output}")

    labels = json.loads(args.labels_json.read_text(encoding="utf-8"))
    image_scores = read_csv(args.image_scores)
    baseline = []
    for row in image_scores:
        name = row["file_name"]
        score = float(row["base_score"])
        baseline.append({
            "file_name": name,
            "true_label": int(labels[name]),
            "pred": int(score >= args.threshold),
            "score": score,
            "min_bbox_area": min_bbox_area(args.label_dir / f"{Path(name).stem}.txt"),
        })
    baseline_metrics = metrics(baseline)
    baseline_buckets = bucket_recall(baseline)
    proposal = json.loads(args.proposal_summary.read_text(encoding="utf-8"))
    candidates = {}
    for name, decisions_path, verify_summary_path in args.candidate:
        decisions = read_csv(Path(decisions_path))
        by_name = {row["file_name"]: row for row in decisions}
        rows = [
            {
                **base,
                "pred": int(by_name[base["file_name"]]["final_pred"]),
            }
            for base in baseline
        ]
        current_metrics = metrics(rows)
        buckets = bucket_recall(rows)
        verifier = json.loads(Path(verify_summary_path).read_text(encoding="utf-8"))
        end_to_end_ms = (
            float(proposal["elapsed_seconds"]) + float(verifier["elapsed_seconds"])
        ) * 1000.0 / len(rows)
        f1_gain = float(current_metrics["f1"]) - float(baseline_metrics["f1"])
        small_regression = (
            float(baseline_buckets["le_0.005"]["recall"])
            - float(buckets["le_0.005"]["recall"])
        )
        all_negative_fp_reduction = (
            (float(baseline_metrics["fp"]) - float(current_metrics["fp"]))
            / float(baseline_metrics["fp"])
            if baseline_metrics["fp"] else None
        )
        latency_ratio = end_to_end_ms / args.single_yolo_mean_ms
        gates = {
            "f1_gain_at_least_0.005": f1_gain >= 0.005,
            "small_bbox_recall_not_lower": small_regression <= 0.0,
            "all_negative_fp_reduction_proxy_at_least_0.20": (
                all_negative_fp_reduction is not None and all_negative_fp_reduction >= 0.20
            ),
            "smoke_no_fire_fp_reduction_at_least_0.20": None,
            "latency_at_most_2.5x": latency_ratio <= 2.5,
        }
        candidates[name] = {
            "metrics": current_metrics,
            "bbox_bucket_recall": buckets,
            "f1_gain": f1_gain,
            "small_bbox_recall_regression": small_regression,
            "all_negative_fp_reduction_proxy": all_negative_fp_reduction,
            "verifier": verifier,
            "estimated_end_to_end_mean_ms": end_to_end_ms,
            "latency_ratio_vs_single_yolo": latency_ratio,
            "promotion_gates": gates,
            "promoted": all(value is True for value in gates.values()),
        }
    payload = {
        "schema_version": 1,
        "kind": "n1_fixed_two_stage_comparison",
        "protocol": {
            "threshold": args.threshold,
            "single_yolo_mean_ms": args.single_yolo_mean_ms,
            "latency_method": "proposal wall + verifier wall divided by 220",
            "hard_negative_gate_note": "No locked smoke/no-fire taxonomy was supplied; all-negative FP is a proxy only.",
        },
        "baseline": {"metrics": baseline_metrics, "bbox_bucket_recall": baseline_buckets},
        "proposal": proposal,
        "candidates": candidates,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
