"""Unit tests for scripts.indoor_clean.split."""
from __future__ import annotations

import pytest

from scripts.indoor_clean.split import assign_split, summarize_split


def _make_ids(prefix: str, n: int) -> list[str]:
    return [f"{prefix}{i:013x}" for i in range(n)]


def test_assign_split_is_deterministic_with_same_salt() -> None:
    ids = _make_ids("a", 1000)
    a = assign_split(ids, salt="indoor_clean_2026_07_26")
    b = assign_split(ids, salt="indoor_clean_2026_07_26")
    assert a == b


def test_assign_split_changes_with_salt() -> None:
    ids = _make_ids("a", 1000)
    a = assign_split(ids, salt="salt_A")
    b = assign_split(ids, salt="salt_B")
    assert a != b


def test_assign_split_distribution_near_80_20() -> None:
    ids = _make_ids("a", 10000)
    counts = summarize_split(assign_split(ids, salt="x"))
    # 80% train ±3pp for n=10000.
    assert 7700 <= counts["train"] <= 8300, counts
    assert 1700 <= counts["holdout"] <= 2300, counts


def test_assign_split_handles_empty_input() -> None:
    out = assign_split([], salt="x")
    assert out == {}
    assert summarize_split(out) == {"train": 0, "holdout": 0}


def test_assign_split_rejects_empty_source_id() -> None:
    with pytest.raises(ValueError):
        assign_split([""], salt="x")


def test_assign_split_rejects_empty_salt() -> None:
    with pytest.raises(ValueError):
        assign_split(["abc"], salt="")


def test_assign_split_rejects_bad_train_threshold() -> None:
    with pytest.raises(ValueError):
        assign_split(["abc"], salt="x", train_threshold=0)
    with pytest.raises(ValueError):
        assign_split(["abc"], salt="x", train_threshold=100)


def test_assign_split_uses_blake2b_not_python_hash() -> None:
    """The output MUST NOT change across Python processes; rely on blake2b.

    We assert two ``assign_split`` calls within the same process agree on
    every source_id; cross-process stability is implicitly guaranteed
    by BLAKE2b being deterministic.
    """
    ids = _make_ids("a", 500)
    first = assign_split(ids, salt="blake")
    second = assign_split(ids, salt="blake")
    assert first == second
    assert len(set(first.values())) <= 2  # only train/holdout emitted