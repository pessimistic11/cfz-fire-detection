"""Build the deterministic official880 + Indoor v2 YOLO pilot dataset."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import defaultdict, deque
from pathlib import Path

OFFICIAL_ROOT = Path(r"F:\AI\fire_project\datasets\fire_yolo")
INDOOR_ROOT = Path(r"F:\AI\fire_project\datasets\indoor_v2_20260810")
OUTPUT_ROOT = Path(r"F:\AI\fire_project\datasets\yolo_indoor_pilot_v1_20260813")
INDOOR_FIRE_COUNT = 220
INDOOR_SMOKE_COUNT = 73
EXPECTED_OFFICIAL_TRAIN = 880
EXPECTED_OFFICIAL_VAL = 220
SUPPORTED = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _image_files(path: Path) -> list[Path]:
    return sorted(
        (item for item in path.iterdir() if item.is_file() and item.suffix.casefold() in SUPPORTED),
        key=lambda item: item.name.casefold(),
    )


def select_family_round_robin(rows: list[dict[str, str]], count: int, salt: str) -> list[dict[str, str]]:
    """Select deterministically while spreading picks across source families."""
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[row["family"]].append(row)
    queues: dict[str, deque[dict[str, str]]] = {}
    for family, members in groups.items():
        members.sort(key=lambda row: hashlib.sha256(
            f"{salt}\0{row['sha256']}\0{row['file_name']}".encode("utf-8")
        ).hexdigest())
        queues[family] = deque(members)
    family_order = sorted(
        queues,
        key=lambda family: hashlib.sha256(f"{salt}\0{family}".encode("utf-8")).hexdigest(),
    )
    selected: list[dict[str, str]] = []
    while len(selected) < count:
        progressed = False
        for family in family_order:
            if queues[family]:
                selected.append(queues[family].popleft())
                progressed = True
                if len(selected) == count:
                    break
        if not progressed:
            raise ValueError(f"requested {count} rows, only {len(selected)} available")
    return selected


def choose_indoor_rows(manifest_path: Path) -> list[dict[str, str]]:
    with manifest_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    fire = [row for row in rows if row["label"] == "1"]
    smoke = [row for row in rows if row["label"] == "0"]
    selected = select_family_round_robin(fire, INDOOR_FIRE_COUNT, "phase-d-fire-v1")
    selected += select_family_round_robin(smoke, INDOOR_SMOKE_COUNT, "phase-d-smoke-v1")
    return sorted(selected, key=lambda row: (row["label"], row["family"], row["file_name"]))


def _link_or_copy(source: Path, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
        return "hardlink"
    except OSError:
        shutil.copy2(source, destination)
        return "copy"


def _write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_dataset(official_root: Path, indoor_root: Path, output_root: Path) -> dict:
    if output_root.exists():
        raise FileExistsError(f"refuse existing output: {output_root}")
    official_train = _image_files(official_root / "images" / "train")
    official_val = _image_files(official_root / "images" / "val")
    if len(official_train) != EXPECTED_OFFICIAL_TRAIN or len(official_val) != EXPECTED_OFFICIAL_VAL:
        raise ValueError(
            f"official split must be 880/220, got {len(official_train)}/{len(official_val)}"
        )
    indoor_rows = choose_indoor_rows(indoor_root / "train" / "manifest.csv")
    output_root.mkdir(parents=True)
    train_manifest: list[dict[str, object]] = []
    val_manifest: list[dict[str, object]] = []
    methods: dict[str, int] = defaultdict(int)

    for image in official_train:
        stem = f"official__{image.stem}"
        out_image = output_root / "images" / "train" / f"{stem}{image.suffix.lower()}"
        out_label = output_root / "labels" / "train" / f"{stem}.txt"
        label = official_root / "labels" / "train" / f"{image.stem}.txt"
        methods[_link_or_copy(image, out_image)] += 1
        methods[_link_or_copy(label, out_label)] += 1
        train_manifest.append({
            "file_name": out_image.relative_to(output_root).as_posix(),
            "label_file": out_label.relative_to(output_root).as_posix(),
            "source": "official", "image_label": int(bool(label.read_text(encoding="utf-8").strip())),
            "family": "official", "source_sha256": sha256_file(image),
        })

    indoor_image_root = indoor_root / "train"
    for row in indoor_rows:
        image = indoor_image_root / row["file_name"]
        label = indoor_image_root / "labels" / f"{Path(row['file_name']).stem}.txt"
        stem = f"indoor__{Path(row['file_name']).stem}"
        out_image = output_root / "images" / "train" / f"{stem}{image.suffix.lower()}"
        out_label = output_root / "labels" / "train" / f"{stem}.txt"
        methods[_link_or_copy(image, out_image)] += 1
        methods[_link_or_copy(label, out_label)] += 1
        train_manifest.append({
            "file_name": out_image.relative_to(output_root).as_posix(),
            "label_file": out_label.relative_to(output_root).as_posix(),
            "source": "indoor", "image_label": int(row["label"]),
            "family": row["family"], "source_sha256": row["sha256"],
        })

    for image in official_val:
        stem = f"official__{image.stem}"
        out_image = output_root / "images" / "val" / f"{stem}{image.suffix.lower()}"
        out_label = output_root / "labels" / "val" / f"{stem}.txt"
        label = official_root / "labels" / "val" / f"{image.stem}.txt"
        methods[_link_or_copy(image, out_image)] += 1
        methods[_link_or_copy(label, out_label)] += 1
        val_manifest.append({
            "file_name": out_image.relative_to(output_root).as_posix(),
            "label_file": out_label.relative_to(output_root).as_posix(),
            "source": "official_dev", "image_label": int(bool(label.read_text(encoding="utf-8").strip())),
            "family": "official_dev", "source_sha256": sha256_file(image),
        })

    _write_manifest(output_root / "train_manifest.csv", train_manifest)
    _write_manifest(output_root / "val_manifest.csv", val_manifest)
    (output_root / "data.yaml").write_text(
        f"path: {output_root.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: fire\n",
        encoding="utf-8",
    )
    train_hashes = {str(row["source_sha256"]) for row in train_manifest}
    val_hashes = {str(row["source_sha256"]) for row in val_manifest}
    indoor_holdout_hashes: set[str] = set()
    with (indoor_root / "holdout" / "manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        indoor_holdout_hashes = {row["sha256"] for row in csv.DictReader(handle)}
    summary = {
        "kind": "phase_d_yolo_indoor_pilot_dataset",
        "official_train": EXPECTED_OFFICIAL_TRAIN,
        "indoor_fire": sum(row["source"] == "indoor" and row["image_label"] == 1 for row in train_manifest),
        "indoor_smoke_only": sum(row["source"] == "indoor" and row["image_label"] == 0 for row in train_manifest),
        "train_total": len(train_manifest),
        "indoor_fraction": len(indoor_rows) / len(train_manifest),
        "official_val": len(val_manifest),
        "train_val_sha_intersection": len(train_hashes & val_hashes),
        "selected_indoor_holdout_sha_intersection": len(
            {str(row["source_sha256"]) for row in train_manifest if row["source"] == "indoor"}
            & indoor_holdout_hashes
        ),
        "materialization_methods": dict(methods),
        "train_manifest_sha256": sha256_file(output_root / "train_manifest.csv"),
        "val_manifest_sha256": sha256_file(output_root / "val_manifest.csv"),
        "data_yaml_sha256": sha256_file(output_root / "data.yaml"),
    }
    if summary["train_val_sha_intersection"] or summary["selected_indoor_holdout_sha_intersection"]:
        raise RuntimeError(f"dataset isolation failed: {summary}")
    (output_root / "build_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-root", type=Path, default=OFFICIAL_ROOT)
    parser.add_argument("--indoor-root", type=Path, default=INDOOR_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args(argv)
    result = build_dataset(args.official_root, args.indoor_root, args.output_root)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
