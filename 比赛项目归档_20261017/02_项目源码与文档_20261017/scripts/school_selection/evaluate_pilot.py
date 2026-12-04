"""Merge truth only after B0--B4 pilot predictions have been frozen."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from scripts.school_selection.core import fuse_qwen


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def metrics(rows: list[dict], key: str) -> dict:
    tp = fp = fn = tn = 0
    for row in rows:
        truth, pred = int(row["true_label"]), int(row[key])
        tp += truth == 1 and pred == 1
        fp += truth == 0 and pred == 1
        fn += truth == 1 and pred == 0
        tn += truth == 0 and pred == 0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"n": len(rows), "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yolo-jsonl", type=Path, required=True)
    parser.add_argument("--qwen-b3-jsonl", type=Path, required=True)
    parser.add_argument("--qwen-b4-jsonl", type=Path, required=True)
    parser.add_argument("--truth-csv", type=Path, required=True)
    parser.add_argument("--qwen-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refuse existing output: {args.output}")
    yolo = load_jsonl(args.yolo_jsonl)
    b3 = {row["file_name"]: row for row in load_jsonl(args.qwen_b3_jsonl)}
    b4 = {row["file_name"]: row for row in load_jsonl(args.qwen_b4_jsonl)}
    with args.truth_csv.open(newline="", encoding="utf-8-sig") as handle:
        truth = {row["file_name"]: int(row.get("label", row.get("true_label"))) for row in csv.DictReader(handle)}
    qconfig = json.loads(args.qwen_config.read_text(encoding="utf-8"))["fusion"]
    evaluated = []
    for row in yolo:
        name = row["file_name"]
        if name not in truth:
            raise ValueError(f"missing truth for {name}")
        current = {**row, "true_label": truth[name]}
        b3_value = b3.get(name, {}).get("qwen_parsed")
        b4_value = b4.get(name, {}).get("qwen_parsed")
        current["b3_label"], current["b3_fusion_reason"] = fuse_qwen(
            current["b0_label"], current["global_ensemble_score"], current["positive_votes"], b3_value, qconfig
        )
        current["b4_label"], current["b4_fusion_reason"] = fuse_qwen(
            current["b2_label"], current["combined_score"], current["positive_votes"], b4_value, qconfig
        )
        evaluated.append(current)
    payload = {
        "schema_version": 1,
        "scope": "label-blind engineering pilot; not a promotion or generalization result",
        "members": len(evaluated),
        "metrics": {name: metrics(evaluated, f"{name.lower()}_label") for name in ("B0", "B1", "B2", "B3", "B4")},
        "transitions": {
            name: sum(row["b0_label"] != row[f"{name.lower()}_label"] for row in evaluated)
            for name in ("B1", "B2", "B3", "B4")
        },
        "per_image": evaluated,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"members": payload["members"], "metrics": payload["metrics"], "transitions": payload["transitions"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

