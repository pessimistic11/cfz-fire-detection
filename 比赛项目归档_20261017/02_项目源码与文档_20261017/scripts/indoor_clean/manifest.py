"""Manifest CSV / JSON writers for the Indoor clean builder.

Spec: ``docs/superpowers/specs/2026-07-26-indoor-clean-builder-design.md`` §2.8.

Per-row CSV schema (sorted by ``relative_path`` ascending, byte-identical
between runs):

    relative_path,sha256,dhash64,label,source_id,family,split,imgsz,box_count

Manifest JSON shape::

    {
      "schema": "indoor_clean.v1",
      "source_pool": "...",
      "extracted_at_utc": "...",
      "counts": {"train": ..., "holdout": ..., "quarantine": ..., "total": ...},
      "train_manifest_sha256": "...",
      "holdout_manifest_sha256": "..."
    }

All SHA-256s are lowercase hex; ``split`` is one of ``train`` /
``holdout`` / ``quarantine``.
"""
from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from scripts.indoor_clean.sha import canonical_json_bytes, stream_sha256


MANIFEST_SCHEMA = "indoor_clean.v1"

# Ordered CSV header (spec §2.8).
CSV_HEADER: tuple[str, ...] = (
    "relative_path",
    "sha256",
    "dhash64",
    "label",
    "source_id",
    "family",
    "split",
    "imgsz",
    "box_count",
)


@dataclass(frozen=True)
class ManifestRow:
    """One row of the clean manifest."""

    relative_path: str
    sha256: str
    dhash64: str
    label: int | str  # 0 / 1 / "quarantine"
    source_id: str  # 16-hex family_id
    family: str  # e.g. "indoor" or "n/a" for quarantine
    split: str  # "train" / "holdout" / "quarantine"
    width: int
    height: int
    box_count: int
    full32: str = ""  # diagnostic only; not in CSV header


def to_csv_field(value: Any) -> str:
    """Stable string conversion for CSV cells.

    Floats go via Python's default ``repr``; ints and strs are coerced
    via ``str``; booleans become ``"0"`` / ``"1"``.
    """
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value)


def build_csv_line(row: ManifestRow) -> str:
    """Render one manifest row as a single CSV line (no trailing newline)."""
    imgsz = f"{int(row.width)}x{int(row.height)}"
    values = [
        row.relative_path,
        row.sha256,
        row.dhash64,
        to_csv_field(row.label),
        row.source_id,
        row.family,
        row.split,
        imgsz,
        to_csv_field(row.box_count),
    ]
    return ",".join(values)


def write_manifest_csv(
    path: Path | str,
    rows: Iterable[ManifestRow],
) -> tuple[str, int]:
    """Write *rows* (sorted by relative_path) to *path*.csv and .sha256.

    Returns ``(manifest_sha256, row_count)``. Existing files at *path*
    are overwritten only by this single function; the pipeline refuses
    to overwrite an existing output directory at the orchestrator level.
    """
    path = Path(path)
    sorted_rows = sorted(rows, key=lambda r: r.relative_path)
    lines = [",".join(CSV_HEADER)] + [build_csv_line(r) for r in sorted_rows]
    body = "\n".join(lines) + "\n"
    path.write_text(body, encoding="utf-8", newline="\n")
    digest = stream_sha256(path)
    (path.with_suffix(path.suffix + ".sha256")).write_text(digest + "  manifest.csv\n", encoding="utf-8")
    return digest, len(sorted_rows)


def write_split_summary(
    path: Path | str,
    *,
    source_pool: str,
    salt: str,
    extracted_at_utc: str,
    counts: dict[str, int],
    train_rows: list[ManifestRow],
    holdout_rows: list[ManifestRow],
    train_manifest_sha256: str,
    holdout_manifest_sha256: str,
    quarantined: list[ManifestRow],
    near_dup_clusters: list[list[str]] | None = None,
    dedup_log: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Write a JSON summary alongside the manifests and return its dict."""
    payload: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "source_pool": source_pool,
        "extracted_at_utc": extracted_at_utc,
        "salt": salt,
        "counts": dict(counts),
        "train_count": len(train_rows),
        "holdout_count": len(holdout_rows),
        "quarantine_count": len(quarantined),
        "train_manifest_sha256": train_manifest_sha256,
        "holdout_manifest_sha256": holdout_manifest_sha256,
        "train_source_ids": sorted({r.source_id for r in train_rows}),
        "holdout_source_ids": sorted({r.source_id for r in holdout_rows}),
    }
    if near_dup_clusters is not None:
        payload["near_dup_cluster_count"] = len(near_dup_clusters)
    if dedup_log is not None:
        payload["dedup_log_count"] = len(dedup_log)
    Path(path).write_bytes(canonical_json_bytes(payload))
    return payload


__all__ = [
    "MANIFEST_SCHEMA",
    "CSV_HEADER",
    "ManifestRow",
    "to_csv_field",
    "build_csv_line",
    "write_manifest_csv",
    "write_split_summary",
]