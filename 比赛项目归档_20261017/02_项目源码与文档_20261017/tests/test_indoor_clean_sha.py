"""Unit tests for scripts.indoor_clean.sha."""
from __future__ import annotations

import hashlib

import pytest

from scripts.indoor_clean.sha import (
    canonical_json_bytes,
    sha256_of_bytes,
    stream_sha256,
)


def test_stream_sha256_matches_hashlib(tmp_path: Path) -> None:
    f = tmp_path / "data.bin"
    payload = b"abc" * 4096
    f.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()
    assert stream_sha256(f) == expected


def test_stream_sha256_handles_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        stream_sha256(tmp_path / "no_such.bin")


def test_canonical_json_is_key_sorted_utf8_lf() -> None:
    out = canonical_json_bytes({"b": 1, "a": "火"})
    assert out == b'{"a":"\xe7\x81\xab","b":1}\n'


def test_canonical_json_strips_nan_inf() -> None:
    # NaN/Infinity are not valid JSON; should be rejected (allow_nan=False).
    import math
    with pytest.raises(ValueError):
        canonical_json_bytes({"x": math.nan})
    with pytest.raises(ValueError):
        canonical_json_bytes({"x": math.inf})


def test_sha256_of_bytes_known_value() -> None:
    # SHA-256("") is a stable well-known digest.
    assert sha256_of_bytes(b"") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"