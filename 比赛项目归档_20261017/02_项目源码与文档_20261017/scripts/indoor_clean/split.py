"""Deterministic 80/20 family-group split for the Indoor clean builder.

Each Roboflow source_id family must land in **exactly one** of
``train`` / ``holdout``. The split is determined by a stable BLAKE2b
hash of ``source_id + salt`` (Python's built-in ``hash()`` is per-process
seed-random and must NOT be used).

Spec: ``docs/superpowers/specs/2026-07-26-indoor-clean-builder-design.md`` §2.7.
"""
from __future__ import annotations

import hashlib
from collections import Counter
from typing import Iterable


def _bucket(source_id: str, salt: str) -> int:
    """Map ``source_id`` to a stable 0-99 bucket under *salt*."""
    if not isinstance(source_id, str) or not source_id:
        raise ValueError(f"source_id must be a non-empty string: {source_id!r}")
    if not isinstance(salt, str) or not salt:
        raise ValueError(f"salt must be a non-empty string: {salt!r}")
    digest = hashlib.blake2b(
        (source_id + "\0" + salt).encode("utf-8"),
        digest_size=8,
    ).digest()
    value = int.from_bytes(digest, "big", signed=False)
    return value % 100


def assign_split(source_ids: Iterable[str], *, salt: str, train_threshold: int = 80) -> dict[str, str]:
    """Return ``{source_id: 'train'|'holdout'}`` per spec §2.7.

    Buckets ``[0, train_threshold)`` go to ``train``; the rest to
    ``holdout``. Default ``train_threshold=80`` matches the 80/20 ratio.
    """
    if not 0 < train_threshold < 100:
        raise ValueError(f"train_threshold must be in (0, 100), got {train_threshold}")
    out: dict[str, str] = {}
    for sid in source_ids:
        bucket = _bucket(sid, salt)
        out[sid] = "train" if bucket < train_threshold else "holdout"
    return out


def summarize_split(split: dict[str, str]) -> dict[str, int]:
    """Return ``{'train': N, 'holdout': M}`` counts for a split mapping."""
    counter: Counter[str] = Counter(split.values())
    return {"train": int(counter.get("train", 0)), "holdout": int(counter.get("holdout", 0))}


__all__ = ["assign_split", "summarize_split"]