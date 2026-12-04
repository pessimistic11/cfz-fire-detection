"""Build a compact, auditable visual-review sample from Agent prescreen scores."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont


MANDATORY_ISSUES = {
    "cross_corpus_near_duplicate",
    "out_of_bounds_bbox_review",
    "tiny_fire_bbox_review",
}


def select_visual_rows(
    rows: Sequence[dict[str, str]],
    *,
    top_n: int,
    samples_per_decile: int,
    max_disagreement: int = 100,
) -> list[dict[str, str]]:
    ordered = sorted(rows, key=lambda row: (-float(row["max_score"]), row["sha256"]))
    reasons: dict[str, set[str]] = {}
    by_id = {row["queue_id"]: row for row in rows}

    def add(row: dict[str, str], reason: str) -> None:
        reasons.setdefault(row["queue_id"], set()).add(reason)

    for row in ordered[:top_n]:
        add(row, "top_model_score")
    disagreements: list[dict[str, str]] = []
    for row in rows:
        issues = set(filter(None, row["issue_categories"].split(";")))
        if issues & MANDATORY_ISSUES:
            add(row, "mandatory_issue")
        if row["prescreen_status"] == "agent_prescreen_model_disagreement":
            disagreements.append(row)
    for row in sorted(
        disagreements,
        key=lambda item: (-float(item["max_score"]), item["sha256"]),
    )[:max_disagreement]:
        add(row, "model_disagreement")

    count = len(ordered)
    for decile in range(10):
        start = count * decile // 10
        stop = count * (decile + 1) // 10
        bucket = sorted(ordered[start:stop], key=lambda row: row["sha256"])
        for row in bucket[:samples_per_decile]:
            add(row, f"stratified_decile_{9 - decile}")

    selected: list[dict[str, str]] = []
    for queue_id, selection_reasons in reasons.items():
        row = dict(by_id[queue_id])
        row["selection_reasons"] = ";".join(sorted(selection_reasons))
        selected.append(row)
    return sorted(selected, key=lambda row: (-float(row["max_score"]), row["queue_id"]))


def _write_sheets(
    *,
    rows: Sequence[dict[str, str]],
    source_pool: Path,
    out_dir: Path,
    batch_size: int,
    thumb_size: int,
) -> list[str]:
    sheets_dir = out_dir / "contact_sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    columns = 4
    label_height = 72
    font = ImageFont.load_default()
    written: list[str] = []
    for offset in range(0, len(rows), batch_size):
        batch = rows[offset : offset + batch_size]
        row_count = (len(batch) + columns - 1) // columns
        sheet = Image.new(
            "RGB",
            (columns * thumb_size, row_count * (thumb_size + label_height)),
            "white",
        )
        draw = ImageDraw.Draw(sheet)
        for index, row in enumerate(batch):
            x = (index % columns) * thumb_size
            y = (index // columns) * (thumb_size + label_height)
            path = source_pool / row["relative_image"]
            try:
                with Image.open(path) as image:
                    image = image.convert("RGB")
                    image.thumbnail((thumb_size, thumb_size), Image.Resampling.LANCZOS)
                    sheet.paste(image, (x + (thumb_size - image.width) // 2, y))
            except Exception:
                draw.rectangle((x, y, x + thumb_size - 1, y + thumb_size - 1), outline="red")
                draw.text((x + 5, y + 5), "DECODE ERROR", fill="red", font=font)
            label = (
                f"{row['queue_id']}  score={float(row['max_score']):.3f}\n"
                f"{row['selection_reasons'][:44]}\n"
                f"{row['source_stem'][:48]}"
            )
            draw.text((x + 4, y + thumb_size + 4), label, fill="black", font=font)
        name = f"agent_visual_batch_{offset // batch_size + 1:03d}.jpg"
        path = sheets_dir / name
        sheet.save(path, quality=94)
        written.append(path.relative_to(out_dir).as_posix())
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prescreen-csv", required=True, type=Path)
    parser.add_argument("--source-pool", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--top-n", type=int, default=200)
    parser.add_argument("--samples-per-decile", type=int, default=15)
    parser.add_argument("--max-disagreement", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--thumb-size", type=int, default=260)
    args = parser.parse_args(argv)
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with args.prescreen_csv.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    selected = select_visual_rows(
        rows,
        top_n=args.top_n,
        samples_per_decile=args.samples_per_decile,
        max_disagreement=args.max_disagreement,
    )
    fields = list(selected[0]) if selected else []
    with (args.out_dir / "agent_visual_queue.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(selected)
    sheets = _write_sheets(
        rows=selected,
        source_pool=args.source_pool,
        out_dir=args.out_dir,
        batch_size=args.batch_size,
        thumb_size=args.thumb_size,
    )
    reason_counts: Counter[str] = Counter()
    for row in selected:
        reason_counts.update(row["selection_reasons"].split(";"))
    summary = {
        "schema": "indoor_agent_visual_queue.v1",
        "source_prescreen": str(args.prescreen_csv),
        "selected_count": len(selected),
        "sheet_count": len(sheets),
        "selection_reason_counts": dict(sorted(reason_counts.items())),
        "terminal_decisions_written": 0,
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
