"""Build compact visual evidence sheets for residual Indoor v2 anomalies."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont, ImageOps

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.indoor_clean.labels import CLASS_FIRE, parse_yolo_label


def label_conflict_stems(rows: Sequence[dict[str, str]]) -> set[str]:
    labels: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        labels[row["source_stem"]].add(row["label_kind"])
    return {stem for stem, kinds in labels.items() if len(kinds) > 1}


def select_anomaly_rows(
    rows: Sequence[dict[str, str]], *, tiny_threshold: float = 0.001
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    conflict = label_conflict_stems(rows)
    tiny = [
        row
        for row in rows
        if row.get("min_fire_area", "")
        and float(row["min_fire_area"]) <= tiny_threshold
    ]
    conflicts = [row for row in rows if row["source_stem"] in conflict]
    return (
        sorted(tiny, key=lambda row: (row["source_stem"], row["relative_image"])),
        sorted(conflicts, key=lambda row: (row["source_stem"], row["relative_image"])),
    )


def _load_with_boxes(source_root: Path, row: dict[str, str], size: int) -> Image.Image:
    image_path = source_root / row["relative_image"]
    label_path = source_root / row["relative_label"]
    with Image.open(image_path) as opened:
        image = opened.convert("RGB")
    draw = ImageDraw.Draw(image)
    boxes = parse_yolo_label(label_path.read_text(encoding="utf-8"))
    for box in boxes:
        left = (box.cx - box.w / 2.0) * image.width
        right = (box.cx + box.w / 2.0) * image.width
        top = (box.cy - box.h / 2.0) * image.height
        bottom = (box.cy + box.h / 2.0) * image.height
        color = "red" if box.cls == CLASS_FIRE else "cyan"
        width = max(2, image.width // 220)
        draw.rectangle((left, top, right, bottom), outline=color, width=width)
    return ImageOps.contain(image, (size, size), Image.Resampling.LANCZOS)


def _write_row_sheets(
    rows: Sequence[dict[str, str]],
    *,
    source_root: Path,
    out_dir: Path,
    prefix: str,
    size: int,
    batch_size: int = 20,
) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    columns = 4
    label_height = 76
    written: list[str] = []
    for offset in range(0, len(rows), batch_size):
        batch = rows[offset : offset + batch_size]
        sheet_rows = (len(batch) + columns - 1) // columns
        sheet = Image.new("RGB", (columns * size, sheet_rows * (size + label_height)), "white")
        draw = ImageDraw.Draw(sheet)
        for index, row in enumerate(batch):
            x = (index % columns) * size
            y = (index // columns) * (size + label_height)
            try:
                image = _load_with_boxes(source_root, row, size)
                sheet.paste(image, (x + (size - image.width) // 2, y))
            except Exception as exc:
                draw.text((x + 4, y + 4), f"ERROR: {exc}", fill="red", font=font)
            label = (
                f"{row['row_id']} {row['label_kind']}\n"
                f"stem={row['source_stem'][:42]}\n"
                f"fire_area={row.get('min_fire_area', '')}"
            )
            draw.text((x + 4, y + size + 3), label, fill="black", font=font)
        path = out_dir / f"{prefix}_{offset // batch_size + 1:03d}.jpg"
        sheet.save(path, quality=94)
        written.append(path.name)
    return written


def _write_cross_sheets(
    hits: Sequence[dict[str, object]],
    *,
    source_root: Path,
    out_dir: Path,
    size: int,
) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    label_height = 62
    written: list[str] = []
    for offset in range(0, len(hits), 8):
        batch = hits[offset : offset + 8]
        sheet = Image.new("RGB", (4 * size, 2 * (size + label_height)), "white")
        draw = ImageDraw.Draw(sheet)
        for index, hit in enumerate(batch):
            x = (index % 4) * size
            y = (index // 4) * (size + label_height)
            half = size // 2
            paths = [source_root / str(hit["indoor_relative_image"]), Path(str(hit["cross_path"]))]
            for side, path in enumerate(paths):
                try:
                    with Image.open(path) as opened:
                        image = ImageOps.contain(
                            opened.convert("RGB"), (half, size), Image.Resampling.LANCZOS
                        )
                    sheet.paste(image, (x + side * half + (half - image.width) // 2, y))
                except Exception as exc:
                    draw.text((x + side * half + 3, y + 3), f"ERROR {exc}", fill="red", font=font)
            label = (
                f"{hit['indoor_row_id']} {hit['match_type']} d={hit['distance']}\n"
                f"L=Indoor  R=official"
            )
            draw.text((x + 3, y + size + 3), label, fill="black", font=font)
        path = out_dir / f"cross_{offset // 8 + 1:03d}.jpg"
        sheet.save(path, quality=94)
        written.append(path.name)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--cross-hits", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--thumb-size", type=int, default=320)
    args = parser.parse_args(argv)
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with args.inventory.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    hits = json.loads(args.cross_hits.read_text(encoding="utf-8"))
    tiny, conflicts = select_anomaly_rows(rows)
    outputs = {
        "tiny": _write_row_sheets(
            tiny, source_root=args.source_root, out_dir=args.out_dir / "tiny",
            prefix="tiny", size=args.thumb_size,
        ),
        "label_conflicts": _write_row_sheets(
            conflicts, source_root=args.source_root, out_dir=args.out_dir / "label_conflicts",
            prefix="label_conflict", size=args.thumb_size,
        ),
        "cross": _write_cross_sheets(
            hits, source_root=args.source_root, out_dir=args.out_dir / "cross",
            size=args.thumb_size,
        ),
    }
    summary = {
        "schema": "indoor_anomaly_review.v1",
        "tiny_row_count": len(tiny),
        "label_conflict_stem_count": len(label_conflict_stems(rows)),
        "label_conflict_row_count": len(conflicts),
        "cross_hit_count": len(hits),
        "outputs": outputs,
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
