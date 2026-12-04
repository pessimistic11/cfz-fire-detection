"""Streaming SHA-256 + canonical JSON for the Indoor clean builder.

Pure stdlib. Mirrors the contract used by
:mod:`scripts.yolo_lineage.core` so determinism + UTF-8 / LF / sort-keys
rules are identical across the two packages.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


CHUNK_SIZE = 1 << 20  # 1 MiB; matches lineage core.


def stream_sha256(path: str | Path) -> str:
    """Stream-hash *path* and return the lowercase hex SHA-256 digest."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_bytes(value: Any) -> bytes:
    """Encode *value* as deterministic JSON bytes.

    Guarantees (mirrors :func:`scripts.yolo_lineage.core.canonical_json_bytes`):

    * keys sorted lexicographically (deep, via :func:`json.dumps`);
    * non-ASCII preserved as UTF-8 (``ensure_ascii=False``);
    * compact separators, no whitespace inside the body;
    * terminated by a single ``\\n`` (LF, never CRLF).
    """
    body = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return body.encode("utf-8") + b"\n"


def sha256_of_bytes(data: bytes) -> str:
    """Lowercase hex SHA-256 of an in-memory ``bytes`` payload."""
    return hashlib.sha256(data).hexdigest()


__all__ = ["stream_sha256", "canonical_json_bytes", "sha256_of_bytes", "CHUNK_SIZE"]