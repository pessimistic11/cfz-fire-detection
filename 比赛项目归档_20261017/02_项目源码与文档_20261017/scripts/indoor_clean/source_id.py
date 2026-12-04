"""Roboflow YOLO export source-ID parser.

Indoor Fire Smoke (Roboflow ``object-detection-7qn6l/indoor-fire-smoke`` v1)
follows the standard Roboflow YOLO export naming convention:

    <original_stem>_<original_ext>.rf.<32hex>.jpg

where ``<32hex>`` is the Roboflow-side hashing prefix and the entire
filename stem derives from the original upload. We extract the first
**16** characters of that 32-character hex as the canonical ``source_id``
for family-group splitting; the remaining 16 hex characters are kept
on the manifest row as a diagnostic discriminator.

A file that does not match ``.rf.[0-9a-f]{32}.`` is **never** accepted:
this builder refuses non-Roboflow exports so we cannot accidentally
ingest a hand-edited derivative.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


#: Regex matches ``.rf.<32hex>`` either at the end of the stem or
#: followed by another extension separator. The Roboflow YOLO export
#: pattern is ``<orig>_<ext>.rf.<32hex>.<final-ext>``, but tools sometimes
#: pass us the stem alone (e.g. ``fire_tlm_jpeg.rf.<32hex>``), so the
#: trailing ``.`` is optional.
_ROBOFLOW_RE = re.compile(r"\.rf\.([0-9a-f]{32})(?:\.|$)", re.IGNORECASE)


@dataclass(frozen=True)
class SourceId:
    """Roboflow source identity: full 32 hex + first-16 family id.

    ``family_id`` is what feeds the 80/20 split; ``full32`` is preserved
    on the manifest for forensic discrimination.
    """

    family_id: str  # length 16, lowercase hex
    full32: str  # length 32, lowercase hex

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[0-9a-f]{16}", self.family_id):
            raise ValueError(f"family_id must be 16 lowercase hex: {self.family_id!r}")
        if not re.fullmatch(r"[0-9a-f]{32}", self.full32):
            raise ValueError(f"full32 must be 32 lowercase hex: {self.full32!r}")


def parse_roboflow_stem(stem: str) -> SourceId:
    """Parse a Roboflow YOLO stem and return a :class:`SourceId`.

    Accepts stems like ``fire_tlm_1vv00037_jpeg.rf.50e6a1b56f6e17b6b0391c10cd0adb35``.
    Raises :class:`ValueError` when the ``.rf.<32hex>.`` marker is absent
    or the hex is malformed.
    """
    if not isinstance(stem, str) or not stem:
        raise ValueError("stem must be a non-empty string")
    match = _ROBOFLOW_RE.search(stem)
    if match is None:
        raise ValueError(f"stem missing Roboflow marker .rf.<32hex>.: {stem!r}")
    full32 = match.group(1).lower()
    family_id = full32[:16]
    return SourceId(family_id=family_id, full32=full32)


__all__ = ["SourceId", "parse_roboflow_stem"]