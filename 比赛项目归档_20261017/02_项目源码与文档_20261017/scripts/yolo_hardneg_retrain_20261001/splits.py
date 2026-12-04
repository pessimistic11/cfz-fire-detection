"""Pure split/dataset-list construction for the hard-negative round.

Kept free of I/O side effects where possible so tests can run without the
F-drive assets: functions take rows and return plain data.
"""
from __future__ import annotations

from pathlib import Path

from .protocol import HN_SUFFIX, SEEDS


def split_train_val(rows: list[dict], fold: int) -> tuple[list[dict], list[dict]]:
    train = [row for row in rows if row["fold"] != fold]
    val = [row for row in rows if row["fold"] == fold]
    if not val:
        raise ValueError(f"empty validation fold {fold}")
    train_sources = {row["source_family"] for row in train}
    val_sources = {row["source_family"] for row in val}
    if train_sources & val_sources:
        raise ValueError(f"source family leakage in fold {fold}")
    return train, val


def hard_negatives_in_train(train_rows: list[dict], hard_negative_set: set[str]) -> list[str]:
    return sorted(row["file_name"] for row in train_rows if row["file_name"] in hard_negative_set)


def hn_copy_names(names: list[str]) -> list[str]:
    return [f"{Path(name).stem}{HN_SUFFIX}.jpg" for name in names]


def image_path(dataset_root: Path, file_name: str) -> Path:
    """Regular images live under images/all; duplicates under images/hn."""
    if HN_SUFFIX in Path(file_name).stem:
        return dataset_root / "images" / "hn" / file_name
    return dataset_root / "images" / "all" / file_name


def label_path(dataset_root: Path, file_name: str) -> Path:
    if HN_SUFFIX in Path(file_name).stem:
        return dataset_root / "labels" / "hn" / f"{Path(file_name).stem}.txt"
    return dataset_root / "labels" / "all" / f"{Path(file_name).stem}.txt"


def train_list_entries(dataset_root: Path, train_rows: list[dict], hard_names: list[str], arm: str) -> list[Path]:
    """Ordered image paths for the train list; duplicates appended for the candidate arm."""
    entries = [image_path(dataset_root, row["file_name"]) for row in train_rows]
    if arm == "candidate":
        entries.extend(image_path(dataset_root, name) for name in hn_copy_names(hard_names))
    elif arm != "control":
        raise ValueError(f"unknown arm: {arm}")
    return entries


def val_list_entries(dataset_root: Path, val_rows: list[dict]) -> list[Path]:
    return [image_path(dataset_root, row["file_name"]) for row in val_rows]


def expected_train_count(train_rows: list[dict], hard_names: list[str], arm: str) -> int:
    extra = len(hard_names) if arm == "candidate" else 0
    return len(train_rows) + extra


def seed_order(seeds: tuple[int, ...] = SEEDS) -> tuple[int, ...]:
    assert seeds == (20260721, 20260722, 20260723), "seeds are frozen; no new seeds allowed"
    return seeds
