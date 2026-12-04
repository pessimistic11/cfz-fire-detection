"""Unit tests for scripts.indoor_clean.source_id."""
from __future__ import annotations

import pytest

from scripts.indoor_clean.source_id import SourceId, parse_roboflow_stem


def test_parses_standard_roboflow_filename() -> None:
    stem = "fire_tlm_1vv00037_jpeg.rf.50e6a1b56f6e17b6b0391c10cd0adb35"
    sid = parse_roboflow_stem(stem)
    assert sid.family_id == "50e6a1b56f6e17b6"
    assert sid.full32 == "50e6a1b56f6e17b6b0391c10cd0adb35"


def test_parses_png_origin() -> None:
    stem = "1-9e32_png.rf.abcdef0123456789abcdef0123456789"
    sid = parse_roboflow_stem(stem)
    assert sid.family_id == "abcdef0123456789"
    assert sid.full32 == "abcdef0123456789abcdef0123456789"


def test_rejects_missing_rf_marker() -> None:
    with pytest.raises(ValueError):
        parse_roboflow_stem("foo.jpg")


def test_rejects_non_hex_32() -> None:
    with pytest.raises(ValueError):
        parse_roboflow_stem("foo.rf.zzzzzzz")


def test_rejects_short_hex() -> None:
    with pytest.raises(ValueError):
        parse_roboflow_stem("foo.rf.abc123")


def test_rejects_empty_input() -> None:
    with pytest.raises(ValueError):
        parse_roboflow_stem("")


def test_source_id_post_init_rejects_bad_family() -> None:
    with pytest.raises(ValueError):
        SourceId(family_id="zzz", full32="abc" * 10 + "abcd")


def test_source_id_post_init_rejects_bad_full32() -> None:
    with pytest.raises(ValueError):
        SourceId(family_id="a" * 16, full32="not-hex")