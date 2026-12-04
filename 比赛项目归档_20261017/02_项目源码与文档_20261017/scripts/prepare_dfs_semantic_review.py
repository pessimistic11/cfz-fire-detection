from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image, ImageDraw, ImageFont, ImageOps


SCHEMA_VERSION = 1
DECISIONS = {
    "approved_clear_nonfire",
    "approved_pure_smoke",
    "exclude_visible_fire",
    "exclude_uncertain",
    "exclude_quarantine",
}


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


def font(size: int = 15) -> ImageFont.ImageFont:
    windows = Path(r"C:\Windows\Fonts")
    for candidate in (windows / "msyh.ttc", windows / "simhei.ttf"):
        if candidate.exists():
            try:
                return ImageFont.truetype(str(candidate), size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def make_sheets(
    rows: Sequence[dict[str, str]], output_dir: Path, *, prefix: str, per_sheet: int = 12
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    columns = 4
    rows_per_sheet = math.ceil(per_sheet / columns)
    cell_w, image_h, caption_h = 320, 230, 78
    face = font(15)
    created: list[Path] = []
    for sheet_no, start in enumerate(range(0, len(rows), per_sheet), start=1):
        page = rows[start : start + per_sheet]
        canvas = Image.new("RGB", (columns * cell_w, rows_per_sheet * (image_h + caption_h)), "white")
        draw = ImageDraw.Draw(canvas)
        for offset, row in enumerate(page):
            col, line = offset % columns, offset // columns
            x, y = col * cell_w, line * (image_h + caption_h)
            try:
                with Image.open(row["image_path"]) as opened:
                    thumb = ImageOps.contain(opened.convert("RGB"), (cell_w - 10, image_h - 10))
                canvas.paste(thumb, (x + (cell_w - thumb.width) // 2, y + (image_h - thumb.height) // 2))
            except OSError:
                draw.rectangle((x + 5, y + 5, x + cell_w - 5, y + image_h - 5), fill="#dddddd")
                draw.text((x + 10, y + 10), "DECODE ERROR", fill="#a00000", font=face)
            caption = (
                f"{row['review_id']}  {row['file_name']}\n"
                f"{row['negative_subtype']}  N3={float(row['n3_seed23_score'] or 0):.4f}\n"
                f"{row['semantic_tier']}  {row['manual_status']}"
            )
            draw.multiline_text((x + 6, y + image_h + 4), caption, fill="#111827", font=face, spacing=3)
            draw.rectangle((x, y, x + cell_w - 1, y + image_h + caption_h - 1), outline="#cbd5e1")
        target = output_dir / f"{prefix}_{sheet_no:03d}.jpg"
        canvas.save(target, quality=92, optimize=True)
        created.append(target)
    return created


def semantic_tier(row: dict[str, str]) -> tuple[str, str]:
    if row["quarantine_reasons"]:
        return "Q0_hard_quarantine", "existing audit quarantine"
    subtype = row["negative_subtype"]
    reasons = set(filter(None, row["priority_reasons"].split(";")))
    if subtype in {"smoke-only", "smoke+other"}:
        return "Q1_smoke_boundary", "smoke is negative only when no visible flame exists"
    high_risk = {
        "exact_class_set_conflict",
        "mixed_label_phash_component",
        "near_duplicate_component",
        "high_n3_score",
    }
    if reasons & high_risk:
        return "Q2_high_risk_other", "model/conflict/near-duplicate evidence requires visual review"
    return "Q3_low_risk_other", "dataset says other-only and no high-risk structural flag"


def load_decisions(path: Path | None) -> dict[str, dict[str, str]]:
    if path is None or not path.exists():
        return {}
    rows = read_csv(path)
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        review_id = row.get("review_id", "").strip()
        decision = row.get("manual_decision", "").strip()
        if not review_id or not decision:
            continue
        if decision not in DECISIONS:
            raise ValueError(f"invalid decision {decision!r} for {review_id}")
        if review_id in result:
            raise ValueError(f"duplicate decision for {review_id}")
        result[review_id] = row
    return result


def build(args: argparse.Namespace) -> dict[str, object]:
    source_rows = read_csv(args.review_csv)
    decisions = load_decisions(args.decisions)
    ids = {row["review_id"] for row in source_rows}
    unknown = sorted(set(decisions) - ids)
    if unknown:
        raise ValueError(f"decision file contains unknown review ids: {unknown[:5]}")

    rng = random.Random(args.spot_seed)
    output_rows: list[dict[str, object]] = []
    for row in source_rows:
        tier, basis = semantic_tier(row)
        decision_row = decisions.get(row["review_id"], {})
        manual_decision = decision_row.get("manual_decision", "")
        if tier == "Q0_hard_quarantine":
            manual_status = "closed"
            manual_decision = "exclude_quarantine"
        elif manual_decision:
            manual_status = "reviewed"
        else:
            manual_status = "pending"
        output_rows.append(
            {
                **row,
                "semantic_tier": tier,
                "triage_basis": basis,
                "spot_audit_selected": 0,
                "manual_status": manual_status,
                "manual_decision": manual_decision,
                "manual_confidence": decision_row.get("manual_confidence", ""),
                "manual_notes": decision_row.get("manual_notes", ""),
                "semantic_training_allowed": int(
                    manual_decision in {"approved_clear_nonfire", "approved_pure_smoke"}
                ),
            }
        )

    low_risk = [row for row in output_rows if row["semantic_tier"] == "Q3_low_risk_other"]
    spot_count = min(len(low_risk), max(args.spot_minimum, math.ceil(len(low_risk) * args.spot_fraction)))
    for row in rng.sample(low_risk, spot_count):
        row["spot_audit_selected"] = 1

    output_rows.sort(key=lambda row: row["review_id"])
    fields = list(output_rows[0]) if output_rows else []
    queue_path = args.output / "semantic_review_queue.csv"
    write_csv(queue_path, fields, output_rows)

    template_fields = ("review_id", "file_name", "semantic_tier", "manual_decision", "manual_confidence", "manual_notes")
    write_csv(
        args.output / "semantic_decisions_template.csv",
        template_fields,
        (
            {
                "review_id": row["review_id"],
                "file_name": row["file_name"],
                "semantic_tier": row["semantic_tier"],
                "manual_decision": row["manual_decision"],
                "manual_confidence": row["manual_confidence"],
                "manual_notes": row["manual_notes"],
            }
            for row in output_rows
            if row["semantic_tier"] != "Q0_hard_quarantine"
        ),
    )

    sheet_root = args.output / "contact_sheets"
    created: list[Path] = []
    queues = {
        "smoke_boundary": [row for row in output_rows if row["semantic_tier"] == "Q1_smoke_boundary"],
        "high_risk_other": [row for row in output_rows if row["semantic_tier"] == "Q2_high_risk_other"],
        "low_risk_all": [row for row in output_rows if row["semantic_tier"] == "Q3_low_risk_other"],
        "low_risk_spot": [row for row in output_rows if int(row["spot_audit_selected"]) == 1],
    }
    for name, rows in queues.items():
        rows.sort(key=lambda row: (-float(row["n3_seed23_score"] or 0), row["review_id"]))
        created.extend(make_sheets(rows, sheet_root / name, prefix=f"dfs_{name}"))

    counts = Counter(str(row["semantic_tier"]) for row in output_rows)
    decisions_count = Counter(str(row["manual_decision"] or "pending") for row in output_rows)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "source_review_csv": str(args.review_csv.resolve()),
        "source_review_csv_sha256": sha256(args.review_csv),
        "decisions_file": None if args.decisions is None else str(args.decisions.resolve()),
        "decisions_file_sha256": None if args.decisions is None or not args.decisions.exists() else sha256(args.decisions),
        "spot_seed": args.spot_seed,
        "spot_fraction": args.spot_fraction,
        "spot_minimum": args.spot_minimum,
        "rows": len(output_rows),
        "tier_counts": dict(sorted(counts.items())),
        "decision_counts": dict(sorted(decisions_count.items())),
        "training_allowed": sum(int(row["semantic_training_allowed"]) for row in output_rows),
        "spot_audit_selected": sum(int(row["spot_audit_selected"]) for row in output_rows),
        "contact_sheets": len(created),
        "queue_sha256": sha256(queue_path),
    }
    (args.output / "semantic_review_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare auditable DFS semantic-review queues.")
    parser.add_argument(
        "--review-csv",
        type=Path,
        default=Path("data/dfs_reliability_20260829/manifests/negative_review.csv"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/dfs_reliability_20260829/semantic_review")
    )
    parser.add_argument("--decisions", type=Path)
    parser.add_argument("--spot-seed", type=int, default=20260829)
    parser.add_argument("--spot-fraction", type=float, default=0.10)
    parser.add_argument("--spot-minimum", type=int, default=60)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(build(parse_args()), ensure_ascii=False, indent=2))
