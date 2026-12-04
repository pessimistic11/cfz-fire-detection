"""YOLO bbox parsing + image-level label mapping for the Indoor clean builder.

Indoor Fire Smoke ships 5000 YOLO-format ``*.txt`` files, one per image.
Each non-empty line has the shape::

    <class_id> <cx> <cy> <w> <h>

with ``class_id ∈ {0, 1}`` and ``cx/cy/w/h ∈ [0, 1]``.

This module is pure stdlib. It performs **only** string-level parsing and
the deterministic per-image image-level label mapping defined in
``docs/superpowers/specs/2026-07-26-indoor-clean-builder-design.md`` §2.5.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


#: Class id semantics re-audited visually on 2026-08-09. Class 0 boxes
#: consistently enclose flames; class 1 boxes enclose smoke. The exported
#: data.yaml only names the classes ``0`` and ``1``, so the prior inverse
#: mapping based on two thumbnails was not authoritative.
CLASS_FIRE = 0
CLASS_SMOKE = 1
VALID_CLASSES: frozenset[int] = frozenset({CLASS_SMOKE, CLASS_FIRE})

#: Sentinel returned by :func:`image_level_label` when the label file is
#: empty after parsing. The pipeline routes these samples to
#: ``quarantine.json``.
QUARANTINE = "quarantine"


@dataclass(frozen=True)
class YoloBox:
    """One YOLO bbox line."""

    cls: int
    cx: float
    cy: float
    w: float
    h: float


class YoloLabelError(ValueError):
    """Raised for malformed YOLO label rows or files."""


def parse_yolo_label_row(line: str) -> YoloBox:
    """Parse a single YOLO label row.

    * 5 whitespace-separated fields, exactly;
    * ``cls`` must be a stringified integer in ``{0, 1}``;
    * ``cx/cy/w/h`` must be floats in ``[0.0, 1.0]``.

    Raises :class:`YoloLabelError` on any deviation.
    """
    text = (line or "").strip()
    if not text:
        raise YoloLabelError("empty label row")
    parts = text.split()
    if len(parts) != 5:
        raise YoloLabelError(f"expected 5 fields, got {len(parts)}: {line!r}")
    try:
        cls = int(parts[0])
    except ValueError as exc:
        raise YoloLabelError(f"class not int: {parts[0]!r}") from exc
    if cls not in VALID_CLASSES:
        raise YoloLabelError(f"class {cls} not in {sorted(VALID_CLASSES)}")
    try:
        coords = tuple(float(p) for p in parts[1:])
    except ValueError as exc:
        raise YoloLabelError(f"non-float coord in {line!r}") from exc
    for idx, value in enumerate(coords):
        if not 0.0 <= value <= 1.0:
            raise YoloLabelError(
                f"coord[{idx}]={value} out of [0,1] in {line!r}"
            )
    return YoloBox(cls=cls, cx=coords[0], cy=coords[1], w=coords[2], h=coords[3])


def parse_yolo_label(text: str) -> list[YoloBox]:
    """Parse a full label file body. Blank / comment lines are skipped."""
    if text is None:
        return []
    boxes: list[YoloBox] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        boxes.append(parse_yolo_label_row(line))
    return boxes


def image_level_label(boxes: Iterable[YoloBox]) -> int | str:
    """Map an iterable of YOLO bboxes to an image-level label.

    Returns:

    * ``1`` if any bbox has ``cls == CLASS_FIRE``;
    * ``0`` if at least one bbox exists and none is fire;
    * :data:`QUARANTINE` if no bboxes (empty label file).

    The function does not mutate *boxes*.
    """
    seen = False
    for box in boxes:
        seen = True
        if box.cls == CLASS_FIRE:
            return 1
    if not seen:
        return QUARANTINE
    return 0


def rewrite_yolo_label(boxes: Iterable[YoloBox]) -> list[str]:
    """Drop smoke bboxes, remap fire class to ``0``, return canonical rows.

    Used to produce the YOLO training labels that downstream trainers
    consume. Order is preserved.
    """
    out: list[str] = []
    for box in boxes:
        if box.cls != CLASS_FIRE:
            continue
        out.append(
            f"0 {box.cx:.6f} {box.cy:.6f} {box.w:.6f} {box.h:.6f}".rstrip("0").rstrip(".")
            if False  # keep full 6 decimals for byte-identical reproducibility
            else f"0 {box.cx:.6f} {box.cy:.6f} {box.w:.6f} {box.h:.6f}"
        )
    return out


__all__ = [
    "CLASS_FIRE",
    "CLASS_SMOKE",
    "VALID_CLASSES",
    "QUARANTINE",
    "YoloBox",
    "YoloLabelError",
    "parse_yolo_label_row",
    "parse_yolo_label",
    "image_level_label",
    "rewrite_yolo_label",
]
