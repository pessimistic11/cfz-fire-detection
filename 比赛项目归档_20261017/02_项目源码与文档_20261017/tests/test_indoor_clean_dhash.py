"""Unit tests for scripts.indoor_clean.dhash."""
from __future__ import annotations

import pytest
from PIL import Image

from scripts.indoor_clean.dhash import (
    dhash64,
    hamming64,
    hamming64_hex,
    is_near_duplicate,
    parse_hex64,
)


def test_hamming64_zero() -> None:
    assert hamming64(0, 0) == 0


def test_hamming64_all_set() -> None:
    assert hamming64(0x0000000000000000, 0xFFFFFFFFFFFFFFFF) == 64


def test_hamming64_one_bit() -> None:
    assert hamming64(0x0, 0x1) == 1


def test_hamming64_negative_treated_as_64bit() -> None:
    # -1 in two's-complement 64-bit is all-ones; hamming(-1, 0) == 64.
    assert hamming64(-1, 0) == 64


def test_parse_hex64_round_trip() -> None:
    assert parse_hex64("0123456789abcdef") == 0x0123456789ABCDEF


def test_parse_hex64_rejects_bad_length() -> None:
    with pytest.raises(ValueError):
        parse_hex64("abc")


def test_hamming64_hex_matches_int() -> None:
    assert hamming64_hex("0000000000000000", "ffffffffffffffff") == 64


def test_is_near_duplicate_at_threshold() -> None:
    assert is_near_duplicate(0x0, 0xF, threshold=4) is True
    assert is_near_duplicate(0x0, 0x1F, threshold=4) is False
    assert is_near_duplicate(0x0, 0xF, threshold=3) is False


def test_is_near_duplicate_accepts_hex_strings() -> None:
    assert is_near_duplicate("0000000000000000", "000000000000000f", threshold=4)
    assert not is_near_duplicate("0000000000000000", "000000000000001f", threshold=4)


def test_is_near_duplicate_rejects_negative_threshold() -> None:
    with pytest.raises(ValueError):
        is_near_duplicate(0, 0, threshold=-1)


def _write_jpeg(path, color=(255, 0, 0)) -> None:
    img = Image.new("RGB", (32, 32), color)
    img.save(path, format="JPEG")


def test_dhash64_returns_16_hex_chars(tmp_path: Path) -> None:
    p = tmp_path / "red.jpg"
    _write_jpeg(p)
    out = dhash64(p)
    assert len(out) == 16
    assert all(c in "0123456789abcdef" for c in out)


def test_dhash64_stable_across_runs(tmp_path: Path) -> None:
    p = tmp_path / "red.jpg"
    _write_jpeg(p)
    a = dhash64(p)
    b = dhash64(p)
    assert a == b


def test_dhash64_similar_colors_within_threshold(tmp_path: Path) -> None:
    a = tmp_path / "a.jpg"
    b = tmp_path / "b.jpg"
    _write_jpeg(a, color=(255, 0, 0))
    _write_jpeg(b, color=(250, 0, 0))
    assert is_near_duplicate(dhash64(a), dhash64(b), threshold=8)