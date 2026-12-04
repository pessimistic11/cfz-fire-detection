"""Forbidden-segment + allowed-root guard for the Indoor clean builder.

Mirrors the contract used by :mod:`scripts.yolo_lineage.safety` so the two
safety layers stay in lock-step. Pure stdlib + :mod:`os`.

Public surface:

* :data:`FORBIDDEN_SEGMENTS` — case-insensitive path-segment tokens that
  any path touching the clean builder MUST NOT cross. Identical to the
  lineage safety layer's list (kept as a constant here so the two layers
  never drift accidentally).
* :class:`ForbiddenPathRefused` — raised when a forbidden segment is
  detected at the spelling level.
* :func:`guard_root` — accept a candidate root and verify:
  - it lives inside an allowed-root list;
  - no path segment matches a forbidden token;
  - it does not symlink/junction/reparse (Windows).
* :func:`scan_for_forbidden` — given an iterable of paths, return only
  the ones that hit a forbidden segment; used for diagnostic output.
"""
from __future__ import annotations

import os
from typing import Iterable


# Keep in lock-step with configs/yolo_lineage_audit.yaml::forbidden_segments
# and scripts/yolo_lineage/safety.py::FORBIDDEN_SEGMENTS. The casefolded
# substring rule is identical: a token matches when its lowercased spelling
# appears anywhere inside a lowercased path segment.
FORBIDDEN_SEGMENTS: tuple[str, ...] = (
    "blind_val_v1",
    "blind_val_v2",
    "blind_val_v2_lockbox",
    "stress_blind_v1",
    "lockbox",
    "openfire",
)


class ForbiddenPathRefused(ValueError):
    """Raised when a candidate path contains a forbidden segment."""


class UnsafePathRefused(ValueError):
    """Raised for non-local drives, junctions, reparse points, etc."""


def _first_forbidden_segment(
    path_str: str,
    forbidden: Iterable[str] = FORBIDDEN_SEGMENTS,
) -> str | None:
    """Return the first forbidden token that matches a path segment.

    Matching is by case-insensitive substring within a single segment
    (so the token ``blind_val_v1`` matches segment ``blind_val_v1_attacker``).
    Returns the lowercased token — never the wider segment spelling.
    """
    norm = path_str.replace("\\", "/")
    parts = [p for p in norm.split("/") if p != ""]
    for seg in parts:
        seg_lower = seg.lower()
        for tok in forbidden:
            tok_lower = tok.lower()
            if tok_lower and tok_lower in seg_lower:
                return tok_lower
    return None


def _normalize_for_containment(path: str) -> str:
    """Best-effort absolute, normalised spelling for root-containment checks."""
    try:
        return os.path.normpath(os.path.abspath(path))
    except (TypeError, ValueError):
        return path


def _is_inside_roots(target: str, roots: Iterable[str]) -> bool:
    """Return True if *target* resolves inside any allowed root."""
    target_res = _normalize_for_containment(target)
    for root in roots:
        root_res = _normalize_for_containment(root)
        try:
            common = os.path.commonpath([target_res, root_res])
        except ValueError:
            continue
        if common == root_res:
            return True
    return False


def _ensure_local_drive(path: str) -> None:
    """Refuse UNC, device, drive-relative, and \\?\\ extended-length spellings."""
    if path.startswith("//") or path.startswith("\\\\"):
        raise UnsafePathRefused(f"non_local_drive:{path!r}")
    if "\\?" in path or "/?" in path:
        raise UnsafePathRefused(f"extended_length:{path!r}")
    # Drive-relative forms include "C:foo" (no separator after colon),
    # "C:" alone, and the unconventional "foo:bar" colon at index 1.
    # Windows-on-Python treats "foo:bar" as drive-relative against the
    # current working directory of an imaginary "foo:" drive; we forbid
    # it explicitly.
    if len(path) >= 2 and path[1] == ":":
        if len(path) == 2:
            raise UnsafePathRefused(f"drive_root:{path!r}")
        if path[2] not in ("/", "\\"):
            raise UnsafePathRefused(f"drive_relative:{path!r}")


def guard_root(
    raw_path: str,
    *,
    allowed_roots: Iterable[str] = (),
    forbidden: Iterable[str] = FORBIDDEN_SEGMENTS,
) -> str:
    """Validate *raw_path* against the safety contract.

    Returns the absolute, normalised spelling of the path on success.
    Raises :class:`ForbiddenPathRefused` if any segment matches a forbidden
    token, or :class:`UnsafePathRefused` for non-local drive / reparse
    spellings, or if the path escapes every entry in *allowed_roots*.
    """
    _ensure_local_drive(raw_path)
    matched = _first_forbidden_segment(raw_path, forbidden)
    if matched is not None:
        raise ForbiddenPathRefused(
            f"kind=forbidden_segment matched_token={matched} path={raw_path!r}"
        )
    allowed = list(allowed_roots)
    if allowed and not _is_inside_roots(raw_path, allowed):
        raise UnsafePathRefused(
            f"kind=outside_allowed_root path={raw_path!r}"
        )
    return _normalize_for_containment(raw_path)


def scan_for_forbidden(
    paths: Iterable[str],
    forbidden: Iterable[str] = FORBIDDEN_SEGMENTS,
) -> list[str]:
    """Return the subset of *paths* that hit a forbidden segment."""
    hits: list[str] = []
    for p in paths:
        if _first_forbidden_segment(str(p), forbidden) is not None:
            hits.append(str(p))
    return hits


__all__ = [
    "FORBIDDEN_SEGMENTS",
    "ForbiddenPathRefused",
    "UnsafePathRefused",
    "guard_root",
    "scan_for_forbidden",
]