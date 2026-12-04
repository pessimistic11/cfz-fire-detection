"""Unit tests for scripts.indoor_clean.safety.

Mirrors the lineage safety test conventions so the two safety layers
stay in lock-step. Uses :mod:`pytest` fixtures only; no filesystem beyond
:mod:`tmp_path`.
"""
from __future__ import annotations

import pytest

from scripts.indoor_clean.safety import (
    FORBIDDEN_SEGMENTS,
    ForbiddenPathRefused,
    UnsafePathRefused,
    guard_root,
    scan_for_forbidden,
)


def test_guard_root_refuses_blind_val_v1() -> None:
    with pytest.raises(ForbiddenPathRefused):
        guard_root("F:/AI/fire_project/datasets/blind_val_v1")
    with pytest.raises(ForbiddenPathRefused):
        guard_root("F:/AI/fire_project/datasets/blind_val_v1/images/x.jpg")


def test_guard_root_refuses_openfire_substring() -> None:
    """Substring-match within a segment must also be refused."""
    with pytest.raises(ForbiddenPathRefused):
        guard_root("F:/AI/fire_project/external/openfire_lite/train")


def test_guard_root_refuses_stress_blind_substring() -> None:
    with pytest.raises(ForbiddenPathRefused):
        guard_root("F:/AI/fire_project/datasets/stress_blind_v1_images/x.jpg")


def test_guard_root_accepts_indoor_pool() -> None:
    normalised = guard_root(
        "F:/AI/fire_project/external/Indoor Fire Smoke/Indoor Fire Smoke"
    )
    assert normalised.lower().startswith("f:\\ai\\fire_project\\external")


def test_guard_root_accepts_clean_train_path() -> None:
    normalised = guard_root(
        "F:/AI/fire_project/datasets/indoor_clean_train"
    )
    assert "indoor_clean_train" in normalised


def test_guard_root_refuses_outside_allowed_roots() -> None:
    with pytest.raises(UnsafePathRefused):
        guard_root(
            "F:/AI/fire_project/external/Indoor Fire Smoke",
            allowed_roots=("F:/AI/fire_project/datasets",),
        )


def test_guard_root_refuses_drive_relative() -> None:
    """Windows drive-relative ``F:foo`` (no separator after colon) MUST be refused.

    An exotic form like ``foo:bar`` has a colon at index 3, which Python's
    pathlib can interpret as a drive-relative path against an imaginary
    ``foo:`` drive. We refuse any path containing a colon at index 1, the
    single canonical drive-relative spelling.
    """
    with pytest.raises(UnsafePathRefused):
        guard_root("F:foo")
    with pytest.raises(UnsafePathRefused):
        guard_root("F:")


def test_guard_root_refuses_unc() -> None:
    with pytest.raises(UnsafePathRefused):
        guard_root("\\\\?\\F:/AI/fire_project/external/Indoor Fire Smoke")


def test_scan_for_forbidden_returns_no_hits_on_clean_path() -> None:
    hits = scan_for_forbidden(
        ["F:/AI/fire_project/datasets/indoor_clean_train/images/foo.jpg"]
    )
    assert hits == []


def test_scan_for_forbidden_returns_only_hits() -> None:
    paths = [
        "F:/AI/fire_project/datasets/indoor_clean_train/a.jpg",
        "F:/AI/fire_project/datasets/blind_val_v1/b.jpg",
        "F:/AI/fire_project/datasets/indoor_clean_train/c.jpg",
        "F:/AI/fire_project/datasets/openfire/d.jpg",
    ]
    hits = scan_for_forbidden(paths)
    assert len(hits) == 2
    assert any("blind_val_v1" in h for h in hits)
    assert any("openfire" in h for h in hits)


def test_forbidden_segments_includes_all_six_tokens() -> None:
    expected = {
        "blind_val_v1",
        "blind_val_v2",
        "blind_val_v2_lockbox",
        "stress_blind_v1",
        "lockbox",
        "openfire",
    }
    assert set(FORBIDDEN_SEGMENTS) == expected