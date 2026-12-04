"""Prepare the leakage-resistant N3 five-fold OOF manifest.

The official 1100 images are video-like and expose five stable filename source
families.  A family is kept wholly in one validation fold.  Exact SHA-256 and
64-bit pHash are also computed; a cross-family duplicate/near-duplicate aborts
the build instead of silently leaking across folds.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

SUPPORTED_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})
EXPECTED_IMAGES = 1100
EXPECTED_POSITIVES = 864
EXPECTED_NEGATIVES = 236
EXPECTED_FAMILIES = 5
PHASH_DISTANCE = 4


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inventory_sha256(rows: list[dict]) -> str:
    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda item: item["file_name"].casefold()):
        digest.update(row["file_name"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(row["sha256"].encode("ascii"))
        digest.update(b"\0")
        digest.update(str(row["label"]).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def source_family(file_name: str) -> str:
    stem = Path(file_name).stem
    patterns = (
        r"^(0[0-9a-f]{31})_[0-9]+$",
        r"^(20250526_firesmoke)_[0-9]+$",
        r"^(20260116_fs_sjt)_[0-9]+$",
        r"^(20260320_sjt_fs)_[0-9]+$",
        r"^(raw_fire_relabel_dp)_[0-9]+$",
    )
    for pattern in patterns:
        match = re.fullmatch(pattern, stem, flags=re.IGNORECASE)
        if match:
            return match.group(1).lower()
    raise ValueError(f"unrecognized official source family: {file_name}")


def _dct_matrix(size: int) -> np.ndarray:
    rows = np.arange(size, dtype=np.float64)[:, None]
    cols = np.arange(size, dtype=np.float64)[None, :]
    matrix = np.cos((math.pi / size) * (cols + 0.5) * rows)
    matrix[0, :] *= math.sqrt(1.0 / size)
    matrix[1:, :] *= math.sqrt(2.0 / size)
    return matrix


_DCT32 = _dct_matrix(32)


def phash64(path: Path) -> str:
    with Image.open(path) as image:
        gray = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
        pixels = np.asarray(gray, dtype=np.float64)
    low = (_DCT32 @ pixels @ _DCT32.T)[:8, :8]
    values = low.flatten()
    median = float(np.median(values[1:]))
    bits = values >= median
    number = 0
    for bit in bits:
        number = (number << 1) | int(bit)
    return f"{number:016x}"


def hamming_hex(left: str, right: str) -> int:
    return (int(left, 16) ^ int(right, 16)).bit_count()


def load_and_validate_labels(labels_json: Path) -> dict[str, int]:
    payload = json.loads(labels_json.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError("image-level labels must be a JSON object")
    labels = {str(name): int(label) for name, label in payload.items()}
    invalid = sorted(name for name, label in labels.items() if label not in (0, 1))
    if invalid:
        raise ValueError(f"labels must be 0/1: {invalid[:5]}")
    return labels


def validate_coco(coco_json: Path, image_names: set[str], labels: dict[str, int]) -> dict:
    coco = json.loads(coco_json.read_text(encoding="utf-8-sig"))
    images = coco.get("images", [])
    annotations = coco.get("annotations", [])
    coco_names = [str(row["file_name"]) for row in images]
    if len(coco_names) != len(set(coco_names)):
        raise ValueError("COCO image names are not unique")
    if set(coco_names) != image_names:
        raise ValueError("COCO members differ from the image directory")
    image_id_to_name = {int(row["id"]): str(row["file_name"]) for row in images}
    annotated = Counter()
    for ann in annotations:
        image_id = int(ann["image_id"])
        if image_id not in image_id_to_name:
            raise ValueError(f"annotation has unknown image_id={image_id}")
        bbox = ann.get("bbox", [])
        if len(bbox) != 4 or float(bbox[2]) <= 0 or float(bbox[3]) <= 0:
            raise ValueError(f"invalid bbox in annotation id={ann.get('id')}")
        annotated[image_id_to_name[image_id]] += 1
    mismatches = sorted(name for name in image_names if int(annotated[name] > 0) != labels[name])
    if mismatches:
        raise ValueError(f"COCO/image-level label mismatch: {mismatches[:10]}")
    return {"image_count": len(images), "annotation_count": len(annotations)}


def find_cross_family_near_duplicates(rows: list[dict], max_distance: int = PHASH_DISTANCE) -> list[dict]:
    hits: list[dict] = []
    for index, left in enumerate(rows):
        for right in rows[index + 1 :]:
            if left["source_family"] == right["source_family"]:
                continue
            if left["sha256"] == right["sha256"]:
                distance = 0
                kind = "exact_sha256"
            else:
                distance = hamming_hex(left["phash64"], right["phash64"])
                if distance > max_distance:
                    continue
                kind = "phash64"
            hits.append({
                "left": left["file_name"], "right": right["file_name"],
                "left_family": left["source_family"], "right_family": right["source_family"],
                "kind": kind, "distance": distance,
                "label_match": left["label"] == right["label"],
            })
    return hits


def build_manifest(images_dir: Path, labels_json: Path, coco_json: Path) -> tuple[list[dict], dict]:
    paths = sorted(
        (path for path in images_dir.iterdir() if path.is_file() and path.suffix.casefold() in SUPPORTED_SUFFIXES),
        key=lambda path: path.name.casefold(),
    )
    labels = load_and_validate_labels(labels_json)
    names = {path.name for path in paths}
    if names != set(labels):
        raise ValueError("image directory members differ from image-level labels")
    if len(paths) != EXPECTED_IMAGES:
        raise ValueError(f"expected {EXPECTED_IMAGES} official images, got {len(paths)}")
    counts = Counter(labels.values())
    if counts != Counter({1: EXPECTED_POSITIVES, 0: EXPECTED_NEGATIVES}):
        raise ValueError(f"unexpected label counts: {dict(counts)}")
    coco_stats = validate_coco(coco_json, names, labels)
    rows = []
    for path in paths:
        family = source_family(path.name)
        with Image.open(path) as image:
            width, height = image.size
            image.verify()
        rows.append({
            "file_name": path.name,
            "label": labels[path.name],
            "source_family": family,
            "fold": -1,
            "sha256": sha256_file(path),
            "phash64": phash64(path),
            "width": width,
            "height": height,
            "bytes": path.stat().st_size,
        })
    families = sorted({row["source_family"] for row in rows})
    if len(families) != EXPECTED_FAMILIES:
        raise ValueError(f"expected {EXPECTED_FAMILIES} source families, got {families}")
    # One complete source family per fold.  Sorting makes the contract independent
    # of filesystem enumeration and deliberately avoids random reassignment.
    family_to_fold = {family: fold for fold, family in enumerate(families)}
    for row in rows:
        row["fold"] = family_to_fold[row["source_family"]]
    hits = find_cross_family_near_duplicates(rows)
    stats = {
        "schema_version": 1,
        "protocol": "n3_official1100_source_family_five_fold_oof",
        "expected_images": EXPECTED_IMAGES,
        "members": len(rows),
        "positives": counts[1],
        "negatives": counts[0],
        "source_family_count": len(families),
        "family_to_fold": family_to_fold,
        "phash_algorithm": "64-bit DCT pHash, 32x32 grayscale, top-left 8x8, median excluding DC",
        "cross_family_phash_distance_gate": PHASH_DISTANCE,
        "cross_family_near_duplicate_hits": hits,
        "coco": coco_stats,
        "inventory_sha256": inventory_sha256(rows),
    }
    return rows, stats


def fold_summary(rows: list[dict]) -> list[dict]:
    result = []
    for fold in sorted({int(row["fold"]) for row in rows}):
        validation = [row for row in rows if int(row["fold"]) == fold]
        training = [row for row in rows if int(row["fold"]) != fold]
        result.append({
            "fold": fold,
            "held_out_source_families": sorted({row["source_family"] for row in validation}),
            "train_n": len(training),
            "train_positive": sum(int(row["label"]) for row in training),
            "train_negative": sum(1 - int(row["label"]) for row in training),
            "val_n": len(validation),
            "val_positive": sum(int(row["label"]) for row in validation),
            "val_negative": sum(1 - int(row["label"]) for row in validation),
        })
    return result


def write_outputs(rows: list[dict], stats: dict, output_dir: Path, *, allow_cross_family_hits: bool) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refuse non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    hits = stats["cross_family_near_duplicate_hits"]
    (output_dir / "cross_family_near_duplicates.json").write_text(
        json.dumps(hits, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if hits and not allow_cross_family_hits:
        raise ValueError(
            f"found {len(hits)} cross-family exact/pHash hits; review the JSON and rerun only after adjudication"
        )
    fields = ["file_name", "label", "source_family", "fold", "sha256", "phash64", "width", "height", "bytes"]
    with (output_dir / "official1100_grouped_folds.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(stats)
    summary["folds"] = fold_summary(rows)
    summary["fold_manifest_sha256"] = sha256_file(output_dir / "official1100_grouped_folds.csv")
    (output_dir / "fold_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir", type=Path, default=Path("train/images"))
    parser.add_argument("--labels-json", type=Path, default=Path("train/train_image.json"))
    parser.add_argument("--coco-json", type=Path, default=Path("train/train_coco.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/n3_20260820"))
    parser.add_argument("--allow-cross-family-hits", action="store_true")
    args = parser.parse_args(argv)
    rows, stats = build_manifest(args.images_dir, args.labels_json, args.coco_json)
    write_outputs(rows, stats, args.output_dir, allow_cross_family_hits=args.allow_cross_family_hits)
    print(json.dumps({
        "members": stats["members"],
        "families": stats["family_to_fold"],
        "cross_family_near_duplicate_hits": len(stats["cross_family_near_duplicate_hits"]),
        "inventory_sha256": stats["inventory_sha256"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
