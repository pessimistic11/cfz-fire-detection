"""Tests for deriving image-level labels from YOLO annotations."""
import sys

sys.path.insert(0, ".")

from scripts.build_image_manifest_from_yolo import build_records, has_target


def test_has_target_handles_empty_and_missing_labels(tmp_path):
    missing = tmp_path / "missing.txt"
    empty = tmp_path / "empty.txt"
    empty.write_text("", encoding="utf-8")
    assert has_target(missing, 0) is False
    assert has_target(empty, 0) is False


def test_has_target_filters_class(tmp_path):
    label = tmp_path / "a.txt"
    label.write_text("1 0.5 0.5 0.2 0.2\n0 0.2 0.2 0.1 0.1\n", encoding="utf-8")
    assert has_target(label, 0) is True
    assert has_target(label, 2) is False


def test_build_records_matches_image_stems(tmp_path):
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    (images / "positive.jpg").write_bytes(b"image")
    (images / "negative.png").write_bytes(b"image")
    (labels / "positive.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (labels / "negative.txt").write_text("", encoding="utf-8")

    records = build_records(images, labels)
    assert [(row["file_name"], row["label"]) for row in records] == [
        ("negative.png", 0),
        ("positive.jpg", 1),
    ]
