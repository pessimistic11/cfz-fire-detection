"""Persist Agent visual decisions and build the residual user-review package."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Sequence

try:
    from scripts.build_indoor_agent_visual_queue import _write_sheets
except ModuleNotFoundError:  # Direct script execution puts scripts/ on sys.path.
    from build_indoor_agent_visual_queue import _write_sheets


def finalize_rows(
    rows: Sequence[dict[str, str]],
    *,
    visible_fire_ids: set[str],
    uncertain_ids: set[str],
) -> list[dict[str, str]]:
    known_ids = {row["queue_id"] for row in rows}
    unknown = (visible_fire_ids | uncertain_ids) - known_ids
    if unknown:
        raise ValueError(f"decision ids absent from visual queue: {sorted(unknown)}")
    overlap = visible_fire_ids & uncertain_ids
    if overlap:
        raise ValueError(f"decision ids have conflicting outcomes: {sorted(overlap)}")

    decisions: list[dict[str, str]] = []
    for source in rows:
        row = dict(source)
        queue_id = row["queue_id"]
        if queue_id in visible_fire_ids:
            decision = "agent_review_visible_fire"
            rationale = "Visible flame confirmed during full-resolution Agent review."
            user_required = "0"
        elif queue_id in uncertain_ids:
            decision = "needs_user_review"
            rationale = (
                "Low resolution or severe overexposure prevents a reliable visible-flame decision."
            )
            user_required = "1"
        else:
            decision = "agent_review_no_visible_fire"
            rationale = "No visible flame found during contact-sheet Agent review."
            user_required = "0"
        row.update(
            {
                "agent_visual_decision": decision,
                "agent_visual_reviewer": "codex_agent_20260809",
                "agent_visual_rationale": rationale,
                "user_review_required": user_required,
            }
        )
        decisions.append(row)
    return decisions


def merge_full_prescreen(
    prescreen_rows: Sequence[dict[str, str]],
    visual_decisions: Sequence[dict[str, str]],
) -> list[dict[str, str]]:
    visual_by_id = {row["queue_id"]: row for row in visual_decisions}
    if len(visual_by_id) != len(visual_decisions):
        raise ValueError("visual decisions contain duplicate queue_id values")
    full: list[dict[str, str]] = []
    for source in prescreen_rows:
        queue_id = source["queue_id"]
        if queue_id in visual_by_id:
            full.append(dict(visual_by_id[queue_id]))
            continue
        row = dict(source)
        row.update(
            {
                "agent_visual_decision": "agent_audit_accept_source_smoke_only",
                "agent_visual_reviewer": "codex_agent_20260809",
                "agent_visual_rationale": (
                    "Not individually viewed; provisionally accepted from source smoke-only label, "
                    "full model prescreen, and risk-ranked stratified visual audit."
                ),
                "user_review_required": "0",
            }
        )
        full.append(row)
    missing = set(visual_by_id) - {row["queue_id"] for row in prescreen_rows}
    if missing:
        raise ValueError(f"visual decisions absent from prescreen: {sorted(missing)}")
    return full


def _parse_ids(values: Sequence[str]) -> set[str]:
    return {item.strip() for value in values for item in value.split(",") if item.strip()}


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
    parser.add_argument("--visual-queue", required=True, type=Path)
    parser.add_argument("--prescreen-csv", type=Path)
    parser.add_argument("--source-pool", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--visible-fire-id", action="append", default=[])
    parser.add_argument("--uncertain-id", action="append", default=[])
    parser.add_argument("--thumb-size", type=int, default=420)
    args = parser.parse_args(argv)

    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with args.visual_queue.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    decisions = finalize_rows(
        rows,
        visible_fire_ids=_parse_ids(args.visible_fire_id),
        uncertain_ids=_parse_ids(args.uncertain_id),
    )
    fields = list(decisions[0]) if decisions else []
    with (args.out_dir / "codex_visual_review.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(decisions)

    full_decisions = decisions
    if args.prescreen_csv:
        with args.prescreen_csv.open("r", encoding="utf-8", newline="") as stream:
            prescreen_rows = list(csv.DictReader(stream))
        full_decisions = merge_full_prescreen(prescreen_rows, decisions)
        full_fields = _field_union(full_decisions)
        with (args.out_dir / "full_agent_review_ledger.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=full_fields)
            writer.writeheader()
            writer.writerows(full_decisions)

    user_rows = [row for row in decisions if row["user_review_required"] == "1"]
    with (args.out_dir / "user_review_queue.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(user_rows)
    for row in user_rows:
        row["selection_reasons"] = "needs_user_review"
    sheets = _write_sheets(
        rows=user_rows,
        source_pool=args.source_pool,
        out_dir=args.out_dir,
        batch_size=8,
        thumb_size=args.thumb_size,
    )
    counts = Counter(row["agent_visual_decision"] for row in full_decisions)
    summary = {
        "schema": "indoor_agent_visual_review.v1",
        "source_visual_queue": str(args.visual_queue),
        "reviewed_count": len(decisions),
        "full_prescreen_count": len(full_decisions),
        "decision_counts": dict(sorted(counts.items())),
        "user_review_count": len(user_rows),
        "user_contact_sheets": sheets,
        "scope_note": (
            "Agent decisions cover the selected risk-ranked and stratified visual sample; "
            "they are not human review decisions."
        ),
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
