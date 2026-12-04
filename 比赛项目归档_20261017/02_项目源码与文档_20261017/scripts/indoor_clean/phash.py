"""DCT pHash (perceptual hash via 2D DCT-II) for the Indoor clean builder.

Per PROJECT_EXECUTION_PLAN §7.6.4 item 3, DCT pHash is the MAIN plan's
mandatory near-duplicate algorithm. The pre-existing dHash64
(:mod:`scripts.indoor_clean.dhash`) only does a single row of pixel
diffs at a small resolution; it remains valid as a high-recall
pre-screen (lower threshold, much faster) but it MUST NOT be the
sole gate before quarantining or merging candidates.

Algorithm (Marundale / Zauner / Christoph Zauner reference, pHash
"standard 32 -> 32 -> DCT32 -> 8x8 low-freq -> median" recipe):

  1. Open the image with Pillow.
  2. Resize to 32x32 grayscale (``Image.LANCZOS``).
  3. Apply an orthonormal 2D DCT-II using a cached basis matrix.
  4. Take the top-left 8x8 block, including DC, for 64 coefficients.
  5. Compute the median of those 64 values.
  6. Emit ``1`` for each coefficient strictly greater than the
     median, ``0`` otherwise. Pack MSB-first into 64 bits (the bit
     at row ``r`` col ``c`` lives at index ``r * 8 + c``).
  7. Return the value as a 16-hex-char (lowercase) string.

The function is deterministic for the same decoded pixels and numeric
runtime. Cross-runtime stability is established with regression vectors,
not assumed from floating-point matrix multiplication. It is stable under
quality ≥ 30 for trivial content edits.

Pure-stdlib + Pillow + numpy (no scipy). numpy is already in the
project environment and used by :mod:`scripts.indoor_clean.pipeline`
and the lineage package.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

# The project plan fixes the review trigger at Hamming distance <= 4.
# A different threshold requires a labelled calibration study and a
# plan revision; it must not be introduced as an undocumented heuristic.
DEFAULT_THRESHOLD = 4

# Resize dimensions for the pre-DCT step.
_PRESIZE = 32
_BLOCK = 8  # 8x8 = 64 bits = 16 hex chars
_MASK64 = 0xFFFFFFFFFFFFFFFF

PathOrImage = Union[str, Path, Image.Image]


def _load_grayscale_32(source: PathOrImage) -> np.ndarray:
    """Open *source* and return a 32x32 uint8 grayscale ndarray.

    Raises:
        FileNotFoundError: when *source* is a path that does not
          exist.
        (Pillow) UnidentifiedImageError: when *source* cannot be
          decoded as an image. Wrapped in ValueError so callers can
          catch one consistent type.
        TypeError: when *source* is neither a path-like nor a PIL
          Image.
    """
    if isinstance(source, Image.Image):
        img = source
        owns = False
    else:
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"phash input is not a file: {source!r}")
        try:
            img = Image.open(path)
            owns = True
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(
                f"cannot decode image at {source!r}: {exc}"
            ) from exc
    try:
        gray = ImageOps.grayscale(img)
        if gray.size != (_PRESIZE, _PRESIZE):
            gray = gray.resize((_PRESIZE, _PRESIZE), Image.Resampling.LANCZOS)
        arr = np.asarray(gray, dtype=np.float64)
    finally:
        if owns:
            img.close()
    return arr


def _dct_2d(matrix: np.ndarray) -> np.ndarray:
    """Return the orthonormal 2D DCT-II of a square matrix."""
    n = matrix.shape[0]
    if matrix.ndim != 2 or matrix.shape[1] != n:
        raise ValueError(f"DCT input must be square, got shape={matrix.shape!r}")

    basis = getattr(_dct_2d, "_basis32", None) if n == _PRESIZE else None
    if basis is None:
        frequencies = np.arange(n, dtype=np.float64)[:, None]
        positions = np.arange(n, dtype=np.float64)[None, :]
        basis = np.cos(
            np.pi * (2.0 * positions + 1.0) * frequencies / (2.0 * n)
        )
        basis[0, :] *= np.sqrt(1.0 / n)
        basis[1:, :] *= np.sqrt(2.0 / n)
        if n == _PRESIZE:
            _dct_2d._basis32 = basis  # type: ignore[attr-defined]
    return basis @ matrix @ basis.T


def _dct_phash_bits(gray32: np.ndarray) -> int:
    """Compute the 64-bit integer hash from a 32x32 grayscale array.

    Steps (canonical pHash / Marundale / Christoph Zauner recipe):
      1. Compute an orthonormal 2D DCT-II on 8-bit grayscale values.
      2. Take the top-left 8x8 block — 64 coefficients, INCLUDING the
         DC component at (0, 0).
      3. Compute the median over those 64 values.
      4. Emit ``1`` where the coefficient is strictly greater than
         the median, ``0`` otherwise.
      5. Pack MSB-first over the 8x8 grid: bit at row ``r`` col ``c``
         goes to index ``r * 8 + c`` of the 64-bit integer.
    """
    gray_f = np.asarray(gray32, dtype=np.float64)
    dct = _dct_2d(gray_f)
    block = dct[:_BLOCK, :_BLOCK].copy()  # 8x8 = 64 values, DC included
    # Matrix multiplication leaves tiny platform-dependent residuals where
    # the mathematical coefficient is zero (especially for flat images).
    # Do not let those residuals flip median-comparison bits.
    scale = max(1.0, float(np.max(np.abs(block))))
    block[np.abs(block) <= scale * 1e-12] = 0.0
    median = float(np.median(block))
    bits = (block > median).astype(np.uint8)
    flat = bits.reshape(_BLOCK * _BLOCK)
    if len(flat) < 64:
        # Defensive — 8x8 is exactly 64 cells.
        flat = np.concatenate(
            [flat, np.zeros(64 - len(flat), dtype=np.uint8)]
        )
    flat = flat[:64]
    out = 0
    for bit in flat.tolist():
        out = (out << 1) | int(bit)
    return out & _MASK64


def phash64(source: PathOrImage) -> str:
    """Lowercase 16-hex (64-bit) DCT pHash for *source*.

    *source* may be:
      * a filesystem path (str or Path) to an image;
      * a Pillow :class:`~PIL.Image.Image` already loaded.

    Raises:
        ValueError: when *source* cannot be decoded as an image.
        FileNotFoundError: when *source* is a missing path.
        TypeError: when *source* is neither a path-like nor a PIL
          Image.
    """
    arr = _load_grayscale_32(source)
    bits = _dct_phash_bits(arr)
    return f"{bits:016x}"


def parse_hex64(value: Union[str, int]) -> int:
    """Parse a 16-hex-char string OR a plain integer into the matching
    64-bit integer. Strings are masked to 64 bits and must be exactly
    16 hex characters; integers are accepted as-is (so callers can
    pass synthetic test fixtures without round-tripping through
    hex)."""
    if isinstance(value, str):
        if len(value) != 16:
            raise ValueError(f"expected 16-hex-char string, got {value!r}")
        return int(value, 16) & _MASK64
    if isinstance(value, int):
        return int(value) & _MASK64
    raise ValueError(f"expected str or int, got {type(value).__name__}")


def hamming64_phash(left: Union[str, int], right: Union[str, int]) -> int:
    """Hamming distance between two pHash values (16-hex strings or
    plain ints)."""
    return bin(parse_hex64(left) ^ parse_hex64(right)).count("1")


def is_phash_near_duplicate(
    left_hash: Union[str, int],
    right_hash: Union[str, int],
    *,
    threshold: int | None = None,
) -> bool:
    """Return True iff the Hamming distance between two pHashes is
    <= *threshold* (default :data:`DEFAULT_THRESHOLD` = 4).

    Accepts either 16-hex strings or plain 64-bit ints (the latter is
    useful for unit-test fixtures). Raises:
        ValueError: when *threshold* is negative.
    """
    if threshold is None:
        threshold = DEFAULT_THRESHOLD
    if threshold < 0:
        raise ValueError(f"threshold must be non-negative, got {threshold}")
    return hamming64_phash(left_hash, right_hash) <= threshold


def default_threshold() -> int:
    """Return the project-plan near-duplicate threshold (4)."""
    return DEFAULT_THRESHOLD


# ---------------------------------------------------------------------------
# Composite diagnostic fingerprint
# ---------------------------------------------------------------------------


def perceptual_fingerprint(source: PathOrImage) -> str:
    """Return a 320-bit diagnostic fingerprint.

    The value concatenates the 16-hex pHash and 64-hex SHA-256 of the
    resized grayscale pixels. It is not a Hamming-comparable pHash and
    must not replace either exact content SHA or :func:`phash64`.
    """
    arr = _load_grayscale_32(source)
    bits = _dct_phash_bits(arr)
    p = f"{bits:016x}"
    content = hashlib.sha256(arr.tobytes()).hexdigest()
    return p + content


__all__ = [
    "DEFAULT_THRESHOLD",
    "phash64",
    "perceptual_fingerprint",
    "hamming64_phash",
    "is_phash_near_duplicate",
    "parse_hex64",
    "default_threshold",
]
