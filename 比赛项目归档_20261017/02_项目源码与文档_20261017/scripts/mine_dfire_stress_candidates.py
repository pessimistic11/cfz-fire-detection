"""Mine review-only stress candidates from the actual YOLO-formatted D-Fire archive."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_yolo_label(path: Path) -> list[tuple[int, float]]:
    boxes = []
    if not path.exists():
        return boxes
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) < 5:
            continue
        class_id = int(float(fields[0]))
        area = float(fields[3]) * float(fields[4])
        boxes.append((class_id, area))
    return boxes


def classify_boxes(
    boxes: list[tuple[int, float]],
    smoke_class: int = 0,
    fire_class: int = 1,
    small_fire_area: float = 0.02,
) -> tuple[int, str, float, int, int]:
    smoke_count = sum(class_id == smoke_class for class_id, _ in boxes)
    fire_areas = [area for class_id, area in boxes if class_id == fire_class]
    fire_count = len(fire_areas)
    max_fire_area = max(fire_areas, default=0.0)
    if not fire_areas:
        category = "smoke_no_flame" if smoke_count else "clear_background"
        return 0, category, max_fire_area, smoke_count, fire_count
    if max_fire_area <= small_fire_area:
        category = "small_far_fire"
    elif smoke_count:
        category = "smoke_with_flame"
    else:
        category = "clear_flame"
    return 1, category, max_fire_area, smoke_count, fire_count


def build_exclusion_hashes(directories: list[Path]) -> dict[str, str]:
    hashes = {}
    for directory in directories:
        if not directory.exists():
            continue
        for path in directory.rglob("*"):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                digest = file_sha256(path)
                hashes.setdefault(digest, str(path))
    return hashes


def mine_candidates(
    archive_root: Path,
    splits: list[str],
    exclusion_hashes: dict[str, str],
    small_fire_area: float,
) -> list[dict]:
    records = []
    for split in splits:
        images_dir = archive_root / split / "images"
        labels_dir = archive_root / split / "labels"
        if not images_dir.exists():
            continue
        for image_path in sorted(images_dir.iterdir()):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            boxes = parse_yolo_label(labels_dir / f"{image_path.stem}.txt")
            label, category, max_fire_area, smoke_count, fire_count = classify_boxes(
                boxes, small_fire_area=small_fire_area
            )
            digest = file_sha256(image_path)
            duplicate_of = exclusion_hashes.get(digest, "")
            records.append({
                "file_name": image_path.name,
                "source_path": str(image_path),
                "source": "dfire_archive",
                "source_split": split,
                "label": label,
                "category": category,
                "max_fire_area": round(max_fire_area, 8),
                "smoke_boxes": smoke_count,
                "fire_boxes": fire_count,
                "sha256": digest,
                "excluded_duplicate": int(bool(duplicate_of)),
                "duplicate_of": duplicate_of,
                "review_status": "pending",
            })
    return records


def select_review_queue(records: list[dict], target_per_category: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    selected = []
    categories = sorted({record["category"] for record in records})
    for category in categories:
        pool = [
            record for record in records
            if record["category"] == category and not record["excluded_duplicate"]
        ]
        if category == "small_far_fire":
            pool.sort(key=lambda record: (record["max_fire_area"], record["file_name"]))
        else:
            rng.shuffle(pool)
        selected.extend(pool[:target_per_category])
    return selected


def write_csv(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        raise ValueError("No records to write")
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=Path("F:/AI/archive/data"))
    parser.add_argument("--splits", nargs="+", default=["val", "test"])
    parser.add_argument("--exclude-dir", type=Path, action="append", default=[])
    parser.add_argument("--small-fire-area", type=float, default=0.02)
    parser.add_argument("--target-per-category", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260715)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    exclusion_hashes = build_exclusion_hashes(args.exclude_dir)
    records = mine_candidates(
        args.archive_root, args.splits, exclusion_hashes, args.small_fire_area
    )
    if not records:
        raise SystemExit("No D-Fire candidates found")
    queue = select_review_queue(records, args.target_per_category, args.seed)
    write_csv(args.output_dir / "all_candidates.csv", records)
    write_csv(args.output_dir / "review_queue.csv", queue)

    category_counts = Counter(record["category"] for record in records)
    available_counts = Counter(
        record["category"] for record in records if not record["excluded_duplicate"]
    )
    summary = {
        "source_total": len(records),
        "excluded_duplicates": sum(record["excluded_duplicate"] for record in records),
        "available_total": sum(available_counts.values()),
        "category_counts": dict(sorted(category_counts.items())),
        "available_counts": dict(sorted(available_counts.items())),
        "review_queue": dict(sorted(Counter(record["category"] for record in queue).items())),
        "small_fire_area": args.small_fire_area,
        "splits": args.splits,
        "exclude_dirs": [str(path) for path in args.exclude_dir],
        "seed": args.seed,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
