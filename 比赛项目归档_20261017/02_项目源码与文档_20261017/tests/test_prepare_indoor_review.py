from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from PIL import Image

from scripts.prepare_indoor_review import (
    _canonical_source_stem,
    prepare_review_package,
    scan_inventory,
)


def _image(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (96, 80)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="JPEG")


def _label(image_path: Path, text: str) -> None:
    label_dir = image_path.parent.parent / "labels"
    label_dir.mkdir(parents=True, exist_ok=True)
    (label_dir / f"{image_path.stem}.txt").write_text(text, encoding="utf-8")


def _make_pool(root: Path) -> None:
    smoke = root / "train" / "images" / "room-01_jpg.rf.aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.jpg"
    _image(smoke, (20, 80, 80))
    _label(smoke, "1 0.5 0.5 0.2 0.2\n")

    same_stem = root / "valid" / "images" / "room-01_jpg.rf.bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.jpg"
    _image(same_stem, (22, 82, 82))
    _label(same_stem, "0 0.5 0.5 0.01 0.01\n")

    oob = root / "test" / "images" / "room-02_jpeg.rf.cccccccccccccccccccccccccccccccc.jpg"
    _image(oob, (200, 50, 20))
    _label(oob, "0 0.98 0.5 0.1 0.1\n")


def test_canonical_source_stem_uses_original_stem_not_rf_hash() -> None:
    source, rf_hash = _canonical_source_stem(
        "Room-01_jpg.rf.AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    )
    assert source == "room_01"
    assert rf_hash == "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"


def test_scan_inventory_counts_labels_and_bbox_flags(tmp_path: Path) -> None:
    pool = tmp_path / "pool"
    _make_pool(pool)
    rows = scan_inventory(pool)
    by_name = {row.relative_image: row for row in rows}
    assert len(rows) == 3
    assert by_name["train/images/room-01_jpg.rf.aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.jpg"].label_kind == "smoke_only"
    assert by_name["valid/images/room-01_jpg.rf.bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.jpg"].min_fire_area == pytest.approx(0.0001)
    assert by_name["test/images/room-02_jpeg.rf.cccccccccccccccccccccccccccccccc.jpg"].bbox_out_of_bounds


def test_prepare_review_package_writes_queue_and_summary(tmp_path: Path) -> None:
    pool = tmp_path / "pool"
    out = tmp_path / "review"
    _make_pool(pool)
    summary = prepare_review_package(
        source_pool=pool,
        out_dir=out,
        cross_corpus_pool=(),
        batch_size=2,
        thumb_size=64,
    )
    assert summary["raw_image_count"] == 3
    assert summary["openfire_references"] == 0
    assert (out / "inventory.csv").is_file()
    assert (out / "review_queue.csv").is_file()
    assert (out / "summary.json").is_file()
    assert (out / "review_index.html").is_file()
    assert len(list((out / "contact_sheets").glob("*.jpg"))) == 2

    with (out / "review_queue.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    issues = "\n".join(row["issue_categories"] for row in rows)
    assert "smoke_only_no_fire_review" in issues
    assert "same_stem_conflict" in issues
    assert "tiny_fire_bbox_review" in issues
    assert "out_of_bounds_bbox_review" in issues
    assert all(row["review_status"] == "" for row in rows)

    payload = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert payload["pending_review_count"] == payload["review_queue_count"]


def test_prepare_review_package_refuses_non_empty_output(tmp_path: Path) -> None:
    pool = tmp_path / "pool"
    out = tmp_path / "review"
    _make_pool(pool)
    out.mkdir()
    (out / "old.txt").write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        prepare_review_package(
            source_pool=pool,
            out_dir=out,
            cross_corpus_pool=(),
            batch_size=10,
            thumb_size=64,
        )
