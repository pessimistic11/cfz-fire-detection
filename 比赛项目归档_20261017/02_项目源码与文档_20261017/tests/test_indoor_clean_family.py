"""Unit tests for scripts.indoor_clean.family."""
from __future__ import annotations

from scripts.indoor_clean.family import FamilyMember, pick_canonical


def _m(path: str, w: int, h: int, *, can_open: bool = True, label_valid: bool = True,
       has_fire: bool = False, byte_size: int = 0) -> FamilyMember:
    return FamilyMember(
        path=path,
        can_open=can_open,
        label_valid=label_valid,
        has_fire=has_fire,
        width=w,
        height=h,
        byte_size=byte_size,
    )


def test_canonical_picks_highest_resolution() -> None:
    candidates = [
        _m("a.jpg", 100, 100),
        _m("b.jpg", 200, 200),
    ]
    assert pick_canonical(candidates) == "b.jpg"


def test_canonical_prefers_fire_when_resolution_equal() -> None:
    candidates = [
        _m("a.jpg", 100, 100, has_fire=False),
        _m("b.jpg", 100, 100, has_fire=True),
    ]
    assert pick_canonical(candidates) == "b.jpg"


def test_canonical_drops_unopenable() -> None:
    candidates = [
        _m("bad.jpg", 999, 999, can_open=False),
        _m("ok.jpg", 100, 100),
    ]
    assert pick_canonical(candidates) == "ok.jpg"


def test_canonical_drops_invalid_label() -> None:
    candidates = [
        _m("bad.jpg", 999, 999, label_valid=False),
        _m("ok.jpg", 100, 100),
    ]
    assert pick_canonical(candidates) == "ok.jpg"


def test_canonical_lexical_tiebreak() -> None:
    candidates = [
        _m("z.jpg", 100, 100, has_fire=True),
        _m("a.jpg", 100, 100, has_fire=True),
    ]
    assert pick_canonical(candidates) == "a.jpg"


def test_canonical_byte_size_tiebreak() -> None:
    candidates = [
        _m("small.jpg", 100, 100, byte_size=10),
        _m("big.jpg", 100, 100, byte_size=99),
    ]
    assert pick_canonical(candidates) == "big.jpg"


def test_canonical_rejects_empty_cluster() -> None:
    import pytest
    with pytest.raises(ValueError):
        pick_canonical([])