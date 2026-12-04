"""Unit tests for scripts.indoor_clean.phash.

DCT pHash (per §7.6.4 item 3):
  * resize to 32x32 grayscale,
  * apply 2D DCT-II,
  * take the top-left 8x8 low-frequency block (excluding DC),
  * compute the median of those 64 coefficients,
  * emit 1 if coefficient > median, else 0,
  * pack into 64-bit / 16-hex string.

The 64-bit space allows Hamming distance with a permissive threshold
(default 10). dHash64 (DCT-free) is preserved as a high-recall
pre-screen in scripts/indoor_clean.dhash.

Pure stdlib + Pillow + numpy (no scipy). The pre-existing project
deps provide numpy 2.4.6 (per scripts/indoor_clean/pipeline.py and
the lineage package), so we use it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

# These tests are FAILING on commit (TDD red): scripts.indoor_clean.phash
# does not exist yet. Per PROJECT_EXECUTION_PLAN §7.6.4 item 3, this
# module must be added before v2 manifest can be produced.


def _write_jpeg(path: Path, color=(255, 0, 0), size=(64, 64)) -> None:
    img = Image.new("RGB", size, color)
    img.save(path, format="JPEG")


def _write_textured_jpeg(
    path: Path,
    *,
    base=(255, 0, 0),
    accent=(0, 0, 0),
    size=(64, 64),
) -> None:
    """JPEGs with real texture so DCT has variation (uniform-color
    images collapse to the same DCT pHash by definition; the spec
    doesn't promise the hash distinguishes two flat fields)."""
    img = Image.new("RGB", size, base)
    pixels = img.load()
    # Add a 4x4 checkerboard of accent cells so the DCT has structure.
    for r in range(0, size[0], 8):
        for c in range(0, size[1], 8):
            if ((r // 8) + (c // 8)) % 2 == 0:
                for dr in range(0, 4):
                    for dc in range(0, 4):
                        if r + dr < size[0] and c + dc < size[1]:
                            pixels[r + dr, c + dc] = accent
    img.save(path, format="JPEG")


def _write_smooth_pattern(path: Path, size=(128, 128), quality=95) -> None:
    """Low-frequency geometry suitable for pHash invariance checks."""
    width, height = size
    img = Image.new("L", size, 32)
    draw = ImageDraw.Draw(img)
    draw.rectangle(
        (width // 8, height // 6, width // 2, 5 * height // 6),
        fill=210,
    )
    draw.ellipse(
        (5 * width // 8, height // 4, 7 * width // 8, 3 * height // 4),
        fill=120,
    )
    img.save(path, format="JPEG", quality=quality)


# -- import contract -----------------------------------------------------------


def test_phash_module_importable() -> None:
    import scripts.indoor_clean.phash as phash  # noqa: F401


def test_phash_module_exposes_required_api() -> None:
    from scripts.indoor_clean import phash
    for name in ("phash64", "hamming64_phash", "is_phash_near_duplicate",
                 "parse_hex64", "default_threshold"):
        assert hasattr(phash, name), f"missing public name: {name}"


# -- shape & determinism ------------------------------------------------------


def test_phash64_returns_16_hex_chars(tmp_path: Path) -> None:
    from scripts.indoor_clean.phash import phash64
    p = tmp_path / "red.jpg"
    _write_jpeg(p)
    out = phash64(str(p))
    assert len(out) == 16
    assert all(c in "0123456789abcdef" for c in out)


def test_phash64_stable_across_runs(tmp_path: Path) -> None:
    from scripts.indoor_clean.phash import phash64
    p = tmp_path / "red.jpg"
    _write_jpeg(p)
    a = phash64(str(p))
    b = phash64(str(p))
    assert a == b


def test_phash64_deterministic_under_pil_input(
    tmp_path: Path,
) -> None:
    """Accepting a PIL.Image should yield the same hash as accepting
    the on-disk path to the same image (within re-encode tolerance)."""
    from scripts.indoor_clean.phash import phash64
    p = tmp_path / "blue.jpg"
    _write_jpeg(p, color=(40, 80, 200))
    img_a = Image.open(p)
    img_b = Image.open(p)
    a = phash64(img_a)
    b = phash64(img_b)
    assert a == b


# -- perceptual invariants ---------------------------------------------------


def test_phash64_near_duplicate_for_close_colors(tmp_path: Path) -> None:
    from scripts.indoor_clean.phash import (
        is_phash_near_duplicate, phash64,
    )
    a = tmp_path / "a.jpg"
    b = tmp_path / "b.jpg"
    _write_jpeg(a, color=(255, 0, 0))
    _write_jpeg(b, color=(250, 5, 5))
    ha = phash64(str(a))
    hb = phash64(str(b))
    assert is_phash_near_duplicate(ha, hb), (
        f"close-red pair should be near-duplicate: ha={ha} hb={hb}"
    )


def test_phash64_differs_for_clearly_different_images(tmp_path: Path) -> None:
    from scripts.indoor_clean.phash import (
        hamming64_phash, is_phash_near_duplicate, phash64,
    )
    a = tmp_path / "vertical.jpg"
    b = tmp_path / "horizontal.jpg"
    vertical = Image.new("L", (64, 64), 0)
    horizontal = Image.new("L", (64, 64), 0)
    ImageDraw.Draw(vertical).rectangle((4, 8, 20, 56), fill=255)
    ImageDraw.Draw(horizontal).rectangle((8, 4, 56, 20), fill=255)
    vertical.save(a, format="JPEG")
    horizontal.save(b, format="JPEG")
    ha = phash64(str(a))
    hb = phash64(str(b))
    d = hamming64_phash(ha, hb)
    # Clearly different spatial layouts must not be near-duplicates.
    assert not is_phash_near_duplicate(ha, hb), (
        f"red-pattern vs blue-pattern should NOT be near-duplicate "
        f"within default threshold; ha={ha} hb={hb} d={d}"
    )
    assert d > 0


def test_phash64_resize_invariant_within_tolerance(tmp_path: Path) -> None:
    """Same logical content saved at different input sizes should still
    land within the default pHash threshold (this is the whole point
    of pHash over content-hash)."""
    from scripts.indoor_clean.phash import (
        is_phash_near_duplicate, phash64,
    )
    p_small = tmp_path / "small.jpg"
    p_large = tmp_path / "large.jpg"
    _write_smooth_pattern(p_small, size=(64, 64))
    with Image.open(p_small) as source:
        source.resize((256, 256), Image.Resampling.LANCZOS).save(
            p_large, format="JPEG"
        )
    ha = phash64(str(p_small))
    hb = phash64(str(p_large))
    assert is_phash_near_duplicate(ha, hb), (
        f"identical content at different sizes should hash similarly: "
        f"ha={ha} hb={hb}"
    )


def test_phash64_jpeg_recompression_invariant(tmp_path: Path) -> None:
    """Ordinary JPEG recompression stays within the strict threshold."""
    from scripts.indoor_clean.phash import (
        is_phash_near_duplicate, phash64,
    )
    base = tmp_path / "base.jpg"
    recompressed = tmp_path / "recompressed.jpg"
    _write_smooth_pattern(base, size=(128, 128))
    Image.open(base).save(recompressed, format="JPEG", quality=70)
    ha = phash64(str(base))
    hb = phash64(str(recompressed))
    assert is_phash_near_duplicate(ha, hb), (
        f"ordinary recompression should not break near-duplicate: "
        f"ha={ha} hb={hb}"
    )


# -- threshold table ----------------------------------------------------------


def test_default_threshold_matches_spec() -> None:
    """The project plan fixes the DCT pHash review trigger at <= 4."""
    from scripts.indoor_clean.phash import default_threshold
    assert default_threshold() == 4


def test_dct_2d_matches_direct_orthonormal_definition() -> None:
    """Catch basis transposition: coefficients are indexed by (u, v)."""
    from scripts.indoor_clean.phash import _dct_2d

    matrix = np.arange(16, dtype=np.float64).reshape(4, 4)
    expected = np.zeros_like(matrix)
    n = matrix.shape[0]
    for u in range(n):
        alpha_u = np.sqrt(1 / n) if u == 0 else np.sqrt(2 / n)
        for v in range(n):
            alpha_v = np.sqrt(1 / n) if v == 0 else np.sqrt(2 / n)
            total = 0.0
            for x in range(n):
                for y in range(n):
                    total += (
                        matrix[x, y]
                        * np.cos(np.pi * (2 * x + 1) * u / (2 * n))
                        * np.cos(np.pi * (2 * y + 1) * v / (2 * n))
                    )
            expected[u, v] = alpha_u * alpha_v * total

    assert np.allclose(_dct_2d(matrix), expected, atol=1e-10)


def test_is_phash_near_duplicate_respects_threshold(
    tmp_path: Path,
) -> None:
    from scripts.indoor_clean.phash import (
        is_phash_near_duplicate,
    )
    # Two synthetic 64-bit ints: distance 5, threshold 4 -> False;
    # distance 5, threshold 6 -> True.
    a = 0x0000000000000000
    b = 0x000000000000001F  # 5 bits set
    assert not is_phash_near_duplicate(a, b, threshold=4)
    assert is_phash_near_duplicate(a, b, threshold=6)


# -- error discipline --------------------------------------------------------


def test_phash64_rejects_non_image(tmp_path: Path) -> None:
    from scripts.indoor_clean.phash import phash64
    p = tmp_path / "not_an_image.txt"
    p.write_text("hello world", encoding="utf-8")
    with pytest.raises((ValueError, OSError, TypeError)):
        phash64(str(p))


def test_hamming64_phash_accepts_hex_strings() -> None:
    from scripts.indoor_clean.phash import hamming64_phash
    assert hamming64_phash("0000000000000000", "ffffffffffffffff") == 64


def test_phash64_does_not_consume_network(tmp_path: Path, monkeypatch) -> None:
    """Per CLAUDE.md §9 / §10, the indoor builder must be pure
    offline. Refuse any path that resolves to a URL."""
    from scripts.indoor_clean.phash import phash64
    # no real network call; pathlib.urlopen is monkeypatched to fail
    # if anyone added a remote-fallback later.
    import urllib.request
    def _boom(*_a, **_k):
        raise AssertionError(
            "indoor_clean.phash must not call urllib"
        )
    monkeypatch.setattr(urllib.request, "urlopen", _boom)
    p = tmp_path / "red.jpg"
    _write_jpeg(p)
    phash64(str(p))  # must not raise
