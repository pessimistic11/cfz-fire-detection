"""Fixed crop pHash candidates for human/AI review, never a release decision.

Images remain in their decoded original coordinate system: this module does not
apply EXIF orientation. Its six audit crops have no role in model preprocessing.
The 32-point DCT and 64-bit threshold match the existing manifest pHash protocol.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import re

import numpy as np
from PIL import Image


_N = 32
_A = np.arange(_N, dtype=np.float64)[:, None]
_B = np.arange(_N, dtype=np.float64)[None, :]
_DCT = np.cos((np.pi / _N) * (_B + 0.5) * _A)
_DCT[0] *= (1 / _N) ** 0.5
_DCT[1:] *= (2 / _N) ** 0.5


def phash_image(image: Image.Image) -> str:
    """Return the old protocol's pHash without reading a path or transposing EXIF."""
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a decoded PIL Image")
    if image.width < 1 or image.height < 1:
        raise ValueError("empty image")
    pixels = np.asarray(
        image.convert("L").resize((32, 32), Image.Resampling.LANCZOS),
        dtype=np.float64,
    )
    coefficients = (_DCT @ pixels @ _DCT.T)[:8, :8].flatten()
    bits = coefficients >= float(np.median(coefficients[1:]))
    return f"{int(''.join('1' if bit else '0' for bit in bits), 2):016x}"


def crop_hashes(image: Image.Image) -> list[dict]:
    """Hash center .8/.6 and four corner .6 crops in a fixed order.

    Each crop's width/height is floored to the requested fraction, with a minimum
    of one pixel. Center placement uses floor division. ``box`` uses PIL's
    inclusive left/top and exclusive right/bottom coordinates before any EXIF
    transformation. Small images can yield equal boxes; the six view names are
    still retained for an explicit audit trail.
    """
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a decoded PIL Image")
    width, height = image.size
    if width < 1 or height < 1:
        raise ValueError("empty image")
    boxes = []
    for numerator, view in ((4, "center_80"), (3, "center_60")):
        cw, ch = max(1, width * numerator // 5), max(1, height * numerator // 5)
        left, top = (width - cw) // 2, (height - ch) // 2
        boxes.append((view, (left, top, left + cw, top + ch)))
    cw, ch = max(1, width * 3 // 5), max(1, height * 3 // 5)
    for view, left, top in (
        ("top_left_60", 0, 0),
        ("top_right_60", width - cw, 0),
        ("bottom_left_60", 0, height - ch),
        ("bottom_right_60", width - cw, height - ch),
    ):
        boxes.append((view, (left, top, left + cw, top + ch)))
    return [
        {"view": view, "box": list(box), "phash64": phash_image(image.crop(box))}
        for view, box in boxes
    ]


def _hex(value: object, length: int, field: str) -> str:
    if not isinstance(value, str) or re.fullmatch(rf"[0-9a-fA-F]{{{length}}}", value) is None:
        raise ValueError(f"{field} must contain exactly {length} hexadecimal characters")
    return value.lower()


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def hamming64(first: str, second: str) -> int:
    return (int(_hex(first, 16, "first phash64"), 16) ^ int(_hex(second, 16, "second phash64"), 16)).bit_count()


@dataclass(frozen=True, order=True)
class _Reference:
    kind: str
    file_name: str
    sha256: str
    phash64: str
    view: str


class CropCandidateIndex:
    """Eight 8-bit bands followed by an exact Hamming <= 4 filter.

    At most four changed bits touch at most four of the eight bands, so every
    within-radius reference shares a band with the query. Band collisions are
    only retrieval candidates, not matches. Identical reference records are
    deduplicated; distinct files/views remain separate and results are sorted
    independently of input order. A match, even distance zero, always requires
    review and never proves duplication or authorizes training.
    """

    def __init__(self, references: Iterable[Mapping]):
        normalized = set()
        for ref in references:
            if not isinstance(ref, Mapping):
                raise ValueError("each reference must be a mapping")
            try:
                normalized.add(_Reference(
                    kind=_text(ref["kind"], "kind"),
                    file_name=_text(ref["file_name"], "file_name"),
                    sha256=_hex(ref["sha256"], 64, "sha256"),
                    phash64=_hex(ref["phash64"], 16, "phash64"),
                    view=_text(ref.get("view", "full"), "view"),
                ))
            except KeyError as error:
                raise ValueError(f"missing reference field: {error.args[0]}") from error
        self._references = tuple(sorted(normalized))
        self._values = tuple(int(ref.phash64, 16) for ref in self._references)
        buckets: dict[tuple[int, int], list[int]] = {}
        for index, value in enumerate(self._values):
            for band in range(8):
                buckets.setdefault((band, (value >> (8 * band)) & 255), []).append(index)
        self._buckets = buckets

    def __len__(self) -> int:
        return len(self._references)

    def query(
        self,
        phash64: str,
        *,
        query_view: str = "full",
        query_box: Iterable[int] | None = None,
    ) -> list[dict]:
        query_hash = _hex(phash64, 16, "query phash64")
        query_view = _text(query_view, "query_view")
        box = None
        if query_box is not None:
            box = list(query_box)
            if (
                len(box) != 4
                or any(type(coordinate) is not int for coordinate in box)
                or not (0 <= box[0] < box[2] and 0 <= box[1] < box[3])
            ):
                raise ValueError("query_box must be four ordered integer crop coordinates")
        value = int(query_hash, 16)
        possible = set()
        for band in range(8):
            possible.update(self._buckets.get((band, (value >> (8 * band)) & 255), ()))
        matched = []
        for index in possible:
            distance = (value ^ self._values[index]).bit_count()
            if distance <= 4:
                matched.append((distance, self._references[index]))
        return [
            {
                "query_phash64": query_hash,
                "query_view": query_view,
                "query_box": box.copy() if box is not None else None,
                "reference_kind": ref.kind,
                "reference_file_name": ref.file_name,
                "reference_sha256": ref.sha256,
                "reference_phash64": ref.phash64,
                "reference_view": ref.view,
                "distance": distance,
                "review_required": True,
                "decision": "pending",
            }
            for distance, ref in sorted(matched)
        ]
