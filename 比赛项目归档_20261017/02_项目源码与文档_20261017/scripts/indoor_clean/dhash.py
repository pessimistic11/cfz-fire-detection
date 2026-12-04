"""64-bit difference hash (dHash64) + Hamming distance for the Indoor clean builder.

Reuses :func:`scripts.build_validation_exclusion_index.dhash64_file` so the
hash rule stays consistent with the validation-exclusion index and the
lineage datasets layer. Pure stdlib + Pillow; never torch / ultralytics.
"""
from __future__ import annotations

from scripts.build_validation_exclusion_index import dhash64_file


def dhash64(path: str) -> str:
    """Lowercase 16-hex (64-bit) dHash for *path*.

    Thin wrapper around the existing dhash64_file helper so the
    indoor-clean module surface is short and stable; behaviorally
    identical to :func:`scripts.build_validation_exclusion_index.dhash64_file`.
    """
    return dhash64_file(path)


def hamming64(left: int | str, right: int | str) -> int:
    """Population count of the XOR of two 64-bit integers.

    Accepts either a plain int or a 16-hex-char string. Implemented in
    pure Python so the function does not depend on :mod:`numpy` /
    :mod:`bitarray`. Inputs are treated as 64-bit unsigned; negative
    values are masked into the 64-bit range first.
    """
    if isinstance(left, str):
        left = int(left, 16)
    if isinstance(right, str):
        right = int(right, 16)
    mask = 0xFFFFFFFFFFFFFFFF
    return bin(((int(left) & mask) ^ (int(right) & mask))).count("1")


def parse_hex64(value: str) -> int:
    """Parse a 16-hex-char string into the matching 64-bit integer."""
    if not isinstance(value, str) or len(value) != 16:
        raise ValueError(f"expected 16-hex-char string, got {value!r}")
    return int(value, 16)


def hamming64_hex(left: str, right: str) -> int:
    """Hamming distance between two 16-hex-char dHash strings."""
    return hamming64(parse_hex64(left), parse_hex64(right))


def is_near_duplicate(
    left_hash: int | str,
    right_hash: int | str,
    *,
    threshold: int = 4,
) -> bool:
    """Return True if Hamming distance between two dHashes is ≤ *threshold*.

    Either int or 16-hex string inputs are accepted. Threshold defaults
    to 4 per spec §2.3.
    """
    if threshold < 0:
        raise ValueError(f"threshold must be non-negative, got {threshold}")
    if isinstance(left_hash, str):
        left_hash = parse_hex64(left_hash)
    if isinstance(right_hash, str):
        right_hash = parse_hex64(right_hash)
    return hamming64(left_hash, right_hash) <= threshold


__all__ = [
    "dhash64",
    "hamming64",
    "hamming64_hex",
    "parse_hex64",
    "is_near_duplicate",
]