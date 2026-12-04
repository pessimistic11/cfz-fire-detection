"""Apply explicit user decisions to the residual Indoor review queue."""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence


ALLOWED_DECISIONS = {"fire", "no_fire", "quarantine"}


def resolve_rows(
    full_rows: Sequence[dict[str, str]],
    *,
    review_ids: set[str],
    decision: str,
    reviewer: str,
    recorded_at_utc: str,
    rationale: str,
) -> list[dict[str, str]]:
    if decision not in ALLOWED_DECISIONS:
        raise ValueError(f"unsupported decision: {decision}")
    known_ids = {row["queue_id"] for row in full_rows}
    missing = review_ids - known_ids
    if missing:
        raise ValueError(f"review ids absent from ledger: {sorted(missing)}")
    resolved: list[dict[str, str]] = []
    for source in full_rows:
        row = dict(source)
        if row["queue_id"] in review_ids:
            row.update(
                {
                    "user_review_decision": decision,
                    "user_reviewer": reviewer,
                    "user_recorded_at_utc": recorded_at_utc,
                    "user_review_rationale": rationale,
                    "user_review_required": "0",
                    "review_status": "quarantine" if decision == "quarantine" else "accepted",
                }
            )
        resolved.append(row)
    return resolved


def _field_union(rows: Sequence[dict[str, str]]) -> list[str]:
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for field in row:
            if field not in seen:
                seen.add(field)
                fields.append(field)
    return fields


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-ledger", required=True, type=Path)
    parser.add_argument("--user-queue", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--decision", required=True, choices=sorted(ALLOWED_DECISIONS))
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--rationale", required=True)
    parser.add_argument("--recorded-at-utc")
    args = parser.parse_args(argv)

    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with args.full_ledger.open("r", encoding="utf-8", newline="") as stream:
        full_rows = list(csv.DictReader(stream))
    with args.user_queue.open("r", encoding="utf-8", newline="") as stream:
        queue_rows = list(csv.DictReader(stream))
    review_ids = {row["queue_id"] for row in queue_rows}
    recorded_at = args.recorded_at_utc or datetime.now(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    resolved = resolve_rows(
        full_rows,
        review_ids=review_ids,
        decision=args.decision,
        reviewer=args.reviewer,
        recorded_at_utc=recorded_at,
        rationale=args.rationale,
    )
    fields = _field_union(resolved)
    with (args.out_dir / "full_agent_review_ledger_resolved.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(resolved)
    resolutions = [row for row in resolved if row["queue_id"] in review_ids]
    with (args.out_dir / "user_review_resolutions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(resolutions)
    summary = {
        "schema": "indoor_user_review_resolution.v1",
        "decision": args.decision,
        "resolved_count": len(resolutions),
        "pending_user_review_count": sum(
            row.get("user_review_required") == "1" for row in resolved
        ),
        "reviewer": args.reviewer,
        "recorded_at_utc": recorded_at,
        "rationale": args.rationale,
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
