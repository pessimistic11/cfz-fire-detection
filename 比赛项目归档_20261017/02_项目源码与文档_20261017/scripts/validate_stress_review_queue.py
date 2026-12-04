"""Validate human review queues before images can enter a stress pool."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


POSITIVE_CATEGORIES = {
    "small_far_fire", "low_light_fire", "occluded_fire", "smoke_with_flame",
    "clear_flame",
}
NEGATIVE_CATEGORIES = {
    "smoke_no_flame", "clear_background", "sunset_glare", "strong_lamp",
    "neon_light", "reflection", "welding", "steam", "warm_object",
}
REVIEW_STATUSES = {"pending", "accepted", "rejected", "uncertain"}


def validate_rows(rows: list[dict]) -> dict:
    errors = []
    seen_paths = set()
    status_counts = Counter()
    category_counts = Counter()
    for index, row in enumerate(rows, start=2):
        source_path = row.get("source_path", "").strip()
        status = row.get("review_status", "pending").strip() or "pending"
        human_label = row.get("human_label", "").strip()
        category = row.get("semantic_category", "").strip()
        status_counts[status] += 1
        if status not in REVIEW_STATUSES:
            errors.append(f"row {index}: invalid review_status={status!r}")
        if not source_path:
            errors.append(f"row {index}: source_path is required")
        elif source_path in seen_paths:
            errors.append(f"row {index}: duplicate source_path={source_path}")
        else:
            seen_paths.add(source_path)
        if status != "accepted":
            continue
        if human_label not in {"0", "1"}:
            errors.append(f"row {index}: accepted row requires human_label 0 or 1")
        allowed = POSITIVE_CATEGORIES | NEGATIVE_CATEGORIES
        if category not in allowed:
            errors.append(f"row {index}: invalid semantic_category={category!r}")
        elif human_label == "1" and category not in POSITIVE_CATEGORIES:
            errors.append(f"row {index}: positive label conflicts with {category}")
        elif human_label == "0" and category not in NEGATIVE_CATEGORIES:
            errors.append(f"row {index}: negative label conflicts with {category}")
        else:
            category_counts[category] += 1
    return {
        "rows": len(rows),
        "valid": not errors,
        "ready_for_promotion": not errors and status_counts["pending"] == 0,
        "status_counts": dict(sorted(status_counts.items())),
        "accepted_category_counts": dict(sorted(category_counts.items())),
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    reports = []
    invalid = False
    for path in args.queue:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            report = validate_rows(list(csv.DictReader(handle)))
        report["queue"] = str(path)
        reports.append(report)
        invalid = invalid or not report["valid"]
    combined = {
        "queues": reports,
        "valid": not invalid,
        "ready_for_promotion": all(report["ready_for_promotion"] for report in reports),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(combined, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(combined, ensure_ascii=False, indent=2))
    return 1 if invalid else 0


if __name__ == "__main__":
    raise SystemExit(main())
