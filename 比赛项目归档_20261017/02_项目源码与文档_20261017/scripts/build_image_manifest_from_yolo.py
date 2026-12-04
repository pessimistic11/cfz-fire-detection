"""Build image-level labels and a manifest from a YOLO detection split."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def has_target(label_path: Path, target_class: int) -> bool:
    if not label_path.exists():
        return False
    for line in label_path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if fields and int(float(fields[0])) == target_class:
            return True
    return False


def build_records(images_dir: Path, labels_dir: Path, target_class: int = 0) -> list[dict]:
    records = []
    for image_path in sorted(images_dir.iterdir()):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label = int(has_target(labels_dir / f"{image_path.stem}.txt", target_class))
        records.append({
            "file_name": image_path.name,
            "label": label,
            "category": "historical_fire" if label else "historical_no_fire",
            "difficulty": "unknown",
            "source": "fire_yolo_val",
            "family": image_path.stem,
            "used_for_training": False,
            "review_status": "derived_from_yolo",
            "split": "val",
        })
    return records


def write_records(records: list[dict], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    labels_path = output_dir / "labels_image.json"
    manifest_path = output_dir / "manifest.csv"
    labels_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    fields = [
        "file_name", "label", "category", "difficulty", "source", "family",
        "review_status", "split",
    ]
    with manifest_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    return labels_path, manifest_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--target-class", type=int, default=0)
    args = parser.parse_args()

    records = build_records(args.images, args.labels, args.target_class)
    if not records:
        raise SystemExit("No images found")
    labels_path, manifest_path = write_records(records, args.output_dir)
    positives = sum(record["label"] for record in records)
    print(
        f"wrote {len(records)} records ({positives} positive, "
        f"{len(records) - positives} negative) to {labels_path} and {manifest_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
