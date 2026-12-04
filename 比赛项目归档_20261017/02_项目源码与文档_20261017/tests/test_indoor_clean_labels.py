"""Unit tests for scripts.indoor_clean.labels."""
from __future__ import annotations

import pytest

from scripts.indoor_clean.labels import (
    CLASS_FIRE,
    CLASS_SMOKE,
    QUARANTINE,
    YoloBox,
    YoloLabelError,
    image_level_label,
    parse_yolo_label,
    parse_yolo_label_row,
    rewrite_yolo_label,
)


def test_parse_yolo_label_row_valid_fire() -> None:
    box = parse_yolo_label_row("1 0.5 0.5 0.2 0.3")
    assert box == YoloBox(cls=1, cx=0.5, cy=0.5, w=0.2, h=0.3)


def test_parse_yolo_label_row_valid_smoke() -> None:
    box = parse_yolo_label_row("0 0.1 0.1 0.05 0.05")
    assert box.cls == 0
    assert box.cx == 0.1


def test_parse_yolo_label_row_rejects_empty() -> None:
    with pytest.raises(YoloLabelError):
        parse_yolo_label_row("")


def test_parse_yolo_label_row_rejects_wrong_field_count() -> None:
    with pytest.raises(YoloLabelError):
        parse_yolo_label_row("1 0.5 0.5")


def test_parse_yolo_label_row_rejects_invalid_class() -> None:
    with pytest.raises(YoloLabelError):
        parse_yolo_label_row("2 0.5 0.5 0.2 0.3")


def test_parse_yolo_label_row_rejects_non_int_class() -> None:
    with pytest.raises(YoloLabelError):
        parse_yolo_label_row("fire 0.5 0.5 0.2 0.3")


def test_parse_yolo_label_row_rejects_out_of_range() -> None:
    with pytest.raises(YoloLabelError):
        parse_yolo_label_row("1 1.5 0.5 0.2 0.3")
    with pytest.raises(YoloLabelError):
        parse_yolo_label_row("1 0.5 0.5 -0.1 0.3")


def test_parse_yolo_label_handles_blanks_and_comments() -> None:
    body = "\n".join([
        "1 0.5 0.5 0.2 0.3",
        "",
        "  ",
        "0 0.1 0.1 0.05 0.05",
    ])
    boxes = parse_yolo_label(body)
    assert len(boxes) == 2


def test_image_level_label_1_when_any_fire_bbox() -> None:
    rows = [
        YoloBox(cls=CLASS_FIRE, cx=0.5, cy=0.5, w=0.2, h=0.3),
        YoloBox(cls=CLASS_SMOKE, cx=0.1, cy=0.1, w=0.05, h=0.05),
    ]
    assert image_level_label(rows) == 1


def test_image_level_label_0_when_only_smoke() -> None:
    rows = [YoloBox(cls=CLASS_SMOKE, cx=0.1, cy=0.1, w=0.05, h=0.05)]
    assert image_level_label(rows) == 0


def test_image_level_label_quarantine_when_empty() -> None:
    assert image_level_label([]) == QUARANTINE


def test_rewrite_yolo_label_drops_smoke_remaps_fire_to_0() -> None:
    rows = [
        YoloBox(cls=CLASS_FIRE, cx=0.5, cy=0.5, w=0.2, h=0.3),
        YoloBox(cls=CLASS_SMOKE, cx=0.1, cy=0.1, w=0.05, h=0.05),
    ]
    out = rewrite_yolo_label(rows)
    assert out == ["0 0.500000 0.500000 0.200000 0.300000"]


def test_rewrite_yolo_label_preserves_order() -> None:
    rows = [
        YoloBox(cls=CLASS_FIRE, cx=0.1, cy=0.1, w=0.1, h=0.1),
        YoloBox(cls=CLASS_FIRE, cx=0.5, cy=0.5, w=0.2, h=0.2),
    ]
    out = rewrite_yolo_label(rows)
    assert len(out) == 2
    assert out[0].startswith("0 0.100000")
    assert out[1].startswith("0 0.500000")