"""Select the label-blind school-selection pilot membership."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from scripts.school_selection.core import route_uncertain, routing_features


SEED_COLUMNS = ("seed20260721", "seed20260722", "seed20260723")


def select(rows: list[dict], config: dict, count: int) -> list[dict]:
    threshold = float(config["image_threshold"])
    routing = {"image_threshold": threshold, **config["routing"]}
    candidates = []
    for row in rows:
        scores = [float(row[column]) for column in SEED_COLUMNS]
        features = routing_features(scores, threshold, None)
        triggered, reasons = route_uncertain(features, routing)
        candidates.append({
            "file_name": row["file_name"],
            "fold": int(row["fold"]),
            **{column: score for column, score in zip(SEED_COLUMNS, scores)},
            "global_ensemble_score": features["global_ensemble_score"],
            "positive_votes": features["positive_votes"],
            "threshold_distance": features["threshold_distance"],
            "seed_score_spread": features["seed_score_spread"],
            "initial_route": int(triggered),
            "initial_reasons": "|".join(reasons),
        })
    candidates.sort(key=lambda row: (
        -row["initial_route"],
        -(row["positive_votes"] in (1, 2)),
        row["threshold_distance"],
        -row["seed_score_spread"],
        row["file_name"].casefold(),
    ))
    return candidates[:count]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refuse existing output: {args.output}")
    with args.baseline.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    config = json.loads(args.config.read_text(encoding="utf-8"))
    count = args.count or int(config["pilot"]["member_count"])
    selected = select(rows, config, count)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)
    print(json.dumps({
        "members": len(selected),
        "initial_routed": sum(row["initial_route"] for row in selected),
        "contains_true_label": any("true_label" in row for row in selected),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

