"""Render paginated contact sheets for a stress-candidate review queue."""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def label_path_for_image(image_path: Path) -> Path:
    return image_path.parent.parent / "labels" / f"{image_path.stem}.txt"


def read_boxes(path: Path) -> list[tuple[int, float, float, float, float]]:
    boxes = []
    if not path.exists():
        return boxes
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) >= 5:
            boxes.append((int(float(fields[0])), *(float(value) for value in fields[1:5])))
    return boxes


def draw_letterboxed(image: Image.Image, size: tuple[int, int]) -> tuple[Image.Image, float, int, int]:
    width, height = size
    scale = min(width / image.width, height / image.height)
    resized = image.resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
        Image.Resampling.LANCZOS,
    )
    canvas = Image.new("RGB", size, "#202124")
    left = (width - resized.width) // 2
    top = (height - resized.height) // 2
    canvas.paste(resized, (left, top))
    return canvas, scale, left, top


def render_cell(record: dict, thumb_size: tuple[int, int], caption_height: int) -> Image.Image:
    image_path = Path(record["source_path"])
    with Image.open(image_path) as source:
        source = source.convert("RGB")
        original_width, original_height = source.size
        thumb, scale, left, top = draw_letterboxed(source, thumb_size)
    draw = ImageDraw.Draw(thumb)
    for class_id, cx, cy, width, height in read_boxes(label_path_for_image(image_path)):
        x0 = (cx - width / 2) * original_width * scale + left
        y0 = (cy - height / 2) * original_height * scale + top
        x1 = (cx + width / 2) * original_width * scale + left
        y1 = (cy + height / 2) * original_height * scale + top
        color = "#ff3b30" if class_id == 1 else "#f5a623"
        draw.rectangle((x0, y0, x1, y1), outline=color, width=2)

    cell = Image.new("RGB", (thumb_size[0], thumb_size[1] + caption_height), "white")
    cell.paste(thumb, (0, 0))
    if record.get("model_score", "") != "":
        metric = f"score={record['model_score']}"
    else:
        metric = f"fire_area={record.get('max_fire_area', '')}"
    caption = f"{record['file_name']}  {metric}"
    ImageDraw.Draw(cell).text(
        (5, thumb_size[1] + 5), caption, fill="#111111", font=ImageFont.load_default()
    )
    return cell


def render_sheets(
    records: list[dict],
    output_dir: Path,
    columns: int = 5,
    rows: int = 5,
    thumb_size: tuple[int, int] = (256, 192),
    caption_height: int = 28,
) -> list[dict]:
    output_dir.mkdir(parents=True, exist_ok=True)
    by_category: defaultdict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_category[record["category"]].append(record)

    index = []
    page_size = columns * rows
    cell_height = thumb_size[1] + caption_height
    for category, category_records in sorted(by_category.items()):
        pages = math.ceil(len(category_records) / page_size)
        for page_index in range(pages):
            page_records = category_records[page_index * page_size:(page_index + 1) * page_size]
            sheet = Image.new("RGB", (columns * thumb_size[0], rows * cell_height), "#d9d9d9")
            for position, record in enumerate(page_records):
                cell = render_cell(record, thumb_size, caption_height)
                x = (position % columns) * thumb_size[0]
                y = (position // columns) * cell_height
                sheet.paste(cell, (x, y))
                index.append({
                    "file_name": record["file_name"],
                    "category": category,
                    "sheet": f"{category}_{page_index + 1:02d}.jpg",
                    "cell": position + 1,
                    "source_path": record["source_path"],
                })
            sheet.save(output_dir / f"{category}_{page_index + 1:02d}.jpg", quality=88)
    return index


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--columns", type=int, default=5)
    parser.add_argument("--rows", type=int, default=5)
    args = parser.parse_args()

    with args.queue.open(encoding="utf-8-sig", newline="") as handle:
        records = list(csv.DictReader(handle))
    index = render_sheets(records, args.output_dir, args.columns, args.rows)
    index_path = args.output_dir / "review_index.csv"
    with index_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(index[0]))
        writer.writeheader()
        writer.writerows(index)
    print(f"rendered {len(index)} candidates into {len(list(args.output_dir.glob('*.jpg')))} sheets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
