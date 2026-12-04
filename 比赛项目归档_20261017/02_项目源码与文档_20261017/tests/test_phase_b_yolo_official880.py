from __future__ import annotations

from pathlib import Path

import pytest

from scripts.phase_b_yolo_official880 import (
    _check_train_val_sha_intersection,
    _iter_image_files,
    run_seed,
)


def test_driver_image_inventory_includes_png(tmp_path: Path) -> None:
    directory = tmp_path / "images"
    directory.mkdir()
    (directory / "a.jpg").write_bytes(b"a")
    (directory / "b.png").write_bytes(b"b")
    assert [path.name for path in _iter_image_files(directory)] == ["a.jpg", "b.png"]


def test_sha_intersection_counts_all_supported_members(tmp_path: Path) -> None:
    images = tmp_path / "images"
    train = images / "train"
    val = images / "val"
    train.mkdir(parents=True)
    val.mkdir()
    (train / "a.jpg").write_bytes(b"a")
    (train / "b.png").write_bytes(b"b")
    (val / "c.png").write_bytes(b"c")

    result = _check_train_val_sha_intersection(images)

    assert result["train_members"] == 2
    assert result["val_members"] == 1
    assert result["intersection"] == 0


def test_run_seed_refuses_incomplete_official_split_before_gpu(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    for split in ("train", "val"):
        directory = dataset / "images" / split
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{split}.png").write_bytes(split.encode())
    data_yaml = dataset / "data.yaml"
    data_yaml.write_text("path: .\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="880 train / 220 val"):
        run_seed(
            20260721,
            base_model=tmp_path / "unused.pt",
            data_yaml=data_yaml,
            output_root=tmp_path / "runs",
            dry_run=True,
        )
