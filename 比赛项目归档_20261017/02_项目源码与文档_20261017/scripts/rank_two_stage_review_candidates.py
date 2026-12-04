"""Rank YOLO-scored images into hard-negative or hard-positive review queues."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def rank_rows(
    rows: list[dict],
    mode: str,
    limit: int,
    minimum_score: float = 0.0,
) -> list[dict]:
    eligible = [row for row in rows if float(row["base_score"]) >= minimum_score]
    reverse = mode == "hard_negative"
    eligible.sort(key=lambda row: (float(row["base_score"]), row["file_name"]), reverse=reverse)
    output = []
    for rank, row in enumerate(eligible[:limit], start=1):
        score = float(row["base_score"])
        output.append({
            "rank": rank,
            "file_name": row["file_name"],
            "source_path": row["source_path"],
            "category": row.get("category", ""),
            "label": 0 if mode == "hard_negative" else 1,
            "model_score": round(score, 8),
            "proposal_count": int(row.get("proposal_count", 0)),
            "review_target": mode,
            "semantic_category": "",
            "human_label": "",
            "review_status": "pending",
            "notes": "",
        })
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-scores", required=True, type=Path)
    parser.add_argument("--mode", choices=["hard_negative", "hard_positive"], required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--minimum-score", type=float, default=0.0)
    parser.add_argument("--output-csv", required=True, type=Path)
    args = parser.parse_args()

    with args.image_scores.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    ranked = rank_rows(rows, args.mode, args.limit, args.minimum_score)
    if not ranked:
        raise SystemExit("No eligible candidates")
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ranked[0]))
        writer.writeheader()
        writer.writerows(ranked)
    print(
        f"wrote {len(ranked)} {args.mode} candidates to {args.output_csv}; "
        f"score_range=[{min(row['model_score'] for row in ranked)}, "
        f"{max(row['model_score'] for row in ranked)}]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
