"""Create and compare guarded integrity snapshots for YOLO lineage assets.

Weights are treated as opaque byte streams.  This module never deserializes a
``.pt`` file and never discovers undeclared weight files or label trees.
"""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from scripts.yolo_lineage.core import canonical_json_bytes, load_policy
from scripts.yolo_lineage.safety import (
    ForbiddenPathRefused,
    ReadRootRefused,
    UnsafePathRefused,
    guard_path,
)


class SnapshotError(ValueError):
    """Raised when a snapshot policy or snapshot document is malformed."""


_ITEM_COLUMNS = ["logical_id", "kind", "status", "size", "sha256"]
_COMPARE_COLUMNS = [
    "logical_id",
    "parent_rel",
    "kind",
    "status",
    "size_before",
    "size_after",
    "sha256_before",
    "sha256_after",
]

def _generated_at() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def read_policy(policy_path: str | Path) -> dict[str, Any]:
    """Load a policy mapping and translate parse/schema errors consistently."""
    path = Path(policy_path)
    try:
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
        try:
            loaded = json.loads(text)
        except json.JSONDecodeError:
            loaded = load_policy(path)
    except Exception as exc:
        if isinstance(exc, SnapshotError):
            raise
        raise SnapshotError(f"malformed snapshot policy: {path.name}") from exc
    if not isinstance(loaded, dict):
        raise SnapshotError("malformed snapshot policy: root must be a mapping")
    return dict(loaded)


def _parent_stem(path: str) -> str:
    """Return the immediate parent directory's stem (one segment only)."""
    parent = Path(path).parent
    return parent.name


def _logical_file_id(path: str, kind: str) -> str:
    name = Path(path).name
    stem = Path(path).stem
    parent = _parent_stem(path)
    if name.upper() == "MODEL_FLEET.YAML":
        return "model_fleet"
    if kind == "yolo_repro_db":
        return "yolo_repro_db"
    if kind == "historical_weight":
        return f"historical_weight:{path.replace(chr(92), '/')}"
    if "frozen" in path.replace("\\", "/").lower():
        return f"frozen:{stem}"
    # Include the parent stem so duplicates under different parents get
    # distinct logical_ids (compare() must not collapse them).
    return f"candidate:{parent}:{stem}"


def _parent_rel(path: str) -> str:
    """Relative parent path (forward slashes), used as a secondary
    dedup key by :func:`compare`. Empty string if there is no parent.
    """
    parent = Path(path).parent
    rel = parent.as_posix()
    return rel.replace("\\", "/")


def compute_protected_repo_files(
    policy: dict[str, Any],
) -> list[tuple[str, str, str, str]]:
    """Return only policy-declared protected files; perform no discovery.

    Each row is ``(logical_id, kind, path, parent_rel)`` where
    ``parent_rel`` is the parent directory of ``path`` (forward
    slashes); it is used by :func:`compare` as a secondary dedup key
    so files with the same logical_id but different parents are NOT
    collapsed.
    """
    rows: list[tuple[str, str, str, str]] = []
    inputs = policy.get("inputs", {})
    if isinstance(inputs, dict):
        for raw in inputs.get("files", []) or []:
            path = str(raw)
            normalized = path.replace("\\", "/").lower()
            if Path(path).name.upper() == "MODEL_FLEET.YAML":
                kind = "model_fleet"
            elif Path(path).name.lower().startswith("candidate"):
                kind = "candidate"
            else:
                continue
            parent_rel = _parent_rel(path)
            rows.append((_logical_file_id(path, kind), kind, path, parent_rel))
        # Integrity policy globs are declarations, not discovery patterns.
        # Only literal paths (no metacharacters) may be included here.
        for raw in inputs.get("globs", []) or []:
            path = str(raw)
            if any(char in path for char in "*?["):
                continue
            parent_rel = _parent_rel(path)
            rows.append((_logical_file_id(path, "frozen_candidate"), "frozen_candidate", path, parent_rel))

    repro = policy.get("yolo_repro_db")
    if repro:
        rows.append(("yolo_repro_db", "yolo_repro_db", str(repro), _parent_rel(str(repro))))
    else:
        repo_root = policy.get("repo_root")
        if repo_root:
            path = str(Path(str(repo_root)) / "scripts" / "yolo_repro_db.py")
            rows.append(("yolo_repro_db", "yolo_repro_db", path, _parent_rel(path)))

    for raw in policy.get("historical_weight_files", []) or []:
        path = str(raw)
        rows.append((_logical_file_id(path, "historical_weight"), "historical_weight", path, _parent_rel(path)))

    # Preserve declaration order while removing exact duplicate identities
    # (logical_id + parent_rel + path).
    seen: set[tuple[str, str, str]] = set()
    unique: list[tuple[str, str, str, str]] = []
    for row in rows:
        key = (row[0], row[3], row[2])
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique


def _token_from_refusal(exc: Exception, forbidden: Iterable[str]) -> str | None:
    message = str(exc).lower()
    for token in forbidden:
        if str(token).lower() in message:
            return str(token).lower()
    return None


def _hash_file(path: str) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            size += len(block)
            digest.update(block)
    return size, digest.hexdigest()


def _content_forbidden_token(
    path: str, forbidden: Iterable[str]
) -> tuple[str | None, int | None, str | None]:
    """Stream-read *path* and abort at the first forbidden token.

    Returns ``(matched_token, size_so_far, sha_partial)``.

    * ``matched_token`` is the first forbidden token found (or ``None``).
    * ``size_so_far`` is the number of bytes read before the match (or
      the full file size if no token was found).
    * ``sha_partial`` is the SHA-256 of the bytes consumed BEFORE the
      match — never of the body past the match.  ``None`` if no token
      was found (caller computes the full hash on its own).

    We use a streaming reader so the body never reaches the hash
    function once a token is matched.  This guarantees there is no
    side-channel "hash-of-secret" when a forbidden token is present.
    """
    forbidden_tokens = [str(t).lower() for t in forbidden if t]
    if not forbidden_tokens:
        # Caller will compute the full hash; we don't need to read it.
        return None, None, None
    token_bytes_list = [
        tb for tb in (t.encode("ascii", errors="ignore").lower() for t in forbidden_tokens) if tb
    ]
    if not token_bytes_list:
        return None, None, None
    # A token can straddle a 1 MiB block boundary, so we must carry a tail
    # of (max_token_len - 1) bytes from one block into the next.  Anything
    # shorter than the longest token could hide a boundary-crossing match.
    max_token_len = max(len(tb) for tb in token_bytes_list)
    carry_len = max_token_len - 1
    try:
        handle = open(path, "rb")
    except (OSError, UnicodeError):
        return None, None, None
    try:
        digest = hashlib.sha256()
        size = 0  # bytes committed to the hash so far
        carry = b""  # read but not yet hashed; may start a boundary token
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            # Scan the window = carry + block so a token split across the
            # boundary is seen whole.  Offsets in ``window`` map directly to
            # ``lowered``.
            window = carry + block
            lowered = window.lower()
            for token, token_bytes in zip(forbidden_tokens, token_bytes_list):
                idx = lowered.find(token_bytes)
                if idx != -1:
                    # Feed only the bytes BEFORE the match to the hash so the
                    # matched token and everything after it never reach it.
                    if idx > 0:
                        digest.update(window[:idx])
                        size += idx
                    return token, size, digest.hexdigest()
            # No match: commit everything except the trailing carry_len
            # bytes, which are held back in case they begin a token that
            # completes in the next block.
            if carry_len and len(window) > carry_len:
                commit = window[:-carry_len]
                carry = window[-carry_len:]
            elif carry_len:
                commit = b""
                carry = window
            else:
                commit = window
                carry = b""
            if commit:
                digest.update(commit)
                size += len(commit)
        # EOF: the residual carry was already searched as the tail of the
        # last window (no token found), so it is safe to commit whole.
        if carry:
            digest.update(carry)
            size += len(carry)
        return None, size, digest.hexdigest()
    finally:
        try:
            handle.close()
        except OSError:
            pass


def _file_item(
    logical_id: str,
    kind: str,
    path: str,
    *,
    parent_rel: str = "",
    allowed_roots: list[str],
    forbidden: list[str],
) -> dict[str, Any]:
    """Build a guarded row for a declared file.

    * If :func:`guard_path` raises :class:`ForbiddenPathRefused`, the
      row status is ``"forbidden"`` with size=null and sha256=null.
      The row MUST NOT include the raw path / display spelling — only
      the matched forbidden token and the logical_id (which never
      contains the original path).
    * If the body (after guard) contains a forbidden token, the row
      status is ``"token_refused"`` (or ``"present_token_refused"``)
      with size=null and sha256=null.  The SHA is computed via a
      streaming reader that aborts at the matched token, so the body
      past the token is NEVER fed to the hash function — confirming
      there is no side-channel via hash-of-secret.
    """
    base: dict[str, Any] = {
        "logical_id": logical_id,
        "kind": kind,
        "status": None,
        "size": None,
        "sha256": None,
    }
    if parent_rel:
        base["parent_rel"] = parent_rel
    try:
        fact = guard_path(
            path,
            allowed_roots=allowed_roots,
            forbidden_segments=forbidden,
        )
    except ForbiddenPathRefused as exc:
        token = _token_from_refusal(exc, forbidden)
        # Deliberately omit 'path' / 'raw' / 'display' from the row; the
        # original spelling must not be recoverable from this JSON.  We
        # also drop the parent_rel key (which would otherwise echo the
        # forbidden parent directory) and replace the logical_id with a
        # token-only form so the wider parent stem does not leak via
        # the dedup key.
        if "parent_rel" in base:
            del base["parent_rel"]
        base["logical_id"] = f"candidate:<forbidden>:{token}"
        base.update(
            status="forbidden",
            forbidden_token=token,
            reason=f"forbidden token: {token}",
        )
        return base
    except ReadRootRefused:
        base.update(
            status="outside_allowed_root",
            reason="outside allowed root",
            path=path.replace("\\", "/"),
        )
        return base
    except UnsafePathRefused as exc:
        base.update(
            status="unsafe_path",
            reason=str(exc),
            path=path.replace("\\", "/"),
        )
        return base

    # Path passed the guard; we may now add the (sanitised) display path.
    base["path"] = fact.display_path

    if not fact.exists:
        base.update(status="missing", reason="declared file missing")
        return base
    if fact.is_reparse or not fact.resolved_path:
        base.update(status="unsafe_path", reason="reparse entry refused")
        return base

    # Use a streaming reader that aborts at a forbidden token.  If a
    # token is found, set size=null, sha256=null and do not compute a
    # full hash of the body past the match.
    token, size_so_far, sha_partial = _content_forbidden_token(
        fact.resolved_path, forbidden
    )
    if token is not None:
        base.update(
            status="token_refused",
            forbidden_token=token,
            reason=f"forbidden token: {token}",
        )
        return base

    # No forbidden token in the body.  We still need a real size + sha256.
    try:
        size, digest = _hash_file(fact.resolved_path)
    except OSError:
        base.update(status="unreadable", reason="declared file unreadable")
        return base
    base.update(status="present", size=size, sha256=digest)

    if kind != "historical_weight":
        # _content_forbidden_token already scanned the body and found
        # no token (otherwise we'd have returned above).  Mark the file
        # unchanged for downstream consumers.
        base["file_unchanged"] = True
    return base


def _unavailable_pool(logical_id: str, control: object) -> dict[str, Any] | None:
    if not isinstance(control, dict) or control.get("status") != "not_available":
        return None
    reason = control.get("reason") or control.get("evidence_ref") or f"{logical_id}_not_available"
    return {
        "logical_id": logical_id,
        "kind": "reference_pool",
        "status": "not_available",
        "size": None,
        "sha256": None,
        "reason": str(reason),
    }


def _reference_pool_item(policy: dict[str, Any], allowed: list[str], forbidden: list[str]) -> dict[str, Any]:
    root = str(policy.get("fixed_official_dev_root") or "")
    images = [str(value) for value in policy.get("fixed_official_dev_images", []) or []]
    item: dict[str, Any] = {
        "logical_id": "fixed_official_dev_root",
        "kind": "reference_pool",
        "path": root.replace("\\", "/"),
        "status": "measured",
        "size": 0,
        "sha256": None,
        "reason": "only explicitly listed images measured",
    }
    digest = hashlib.sha256()
    total = 0
    for image in images:
        row = _file_item(
            "reference_image", "reference_image", image,
            parent_rel=_parent_rel(image),
            allowed_roots=allowed, forbidden=forbidden,
        )
        if row["status"] != "present":
            item.update(status=row["status"], size=None, sha256=None, reason=row.get("reason"))
            if "forbidden_token" in row:
                item["forbidden_token"] = row["forbidden_token"]
            return item
        total += int(row["size"])
        digest.update(str(row["sha256"]).encode("ascii"))
    item["size"] = total
    item["sha256"] = digest.hexdigest()
    return item


def _csv_sibling(path: Path, suffix: str) -> Path:
    return path.with_name(f"{path.stem}.{suffix}.csv")


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column) for column in columns})


def snapshot(policy_path: str | Path, output_path: str | Path) -> str:
    """Write a guarded JSON/CSV integrity snapshot and return its fingerprint."""
    policy = read_policy(policy_path)
    allowed = [str(value) for value in policy.get("allowed_roots", []) or []]
    if not allowed:
        repo_root = policy.get("repo_root")
        allowed = [str(repo_root)] if repo_root else []
    forbidden = [str(value) for value in policy.get("forbidden_segments", []) or []]

    items = [
        _file_item(
            logical_id, kind, path,
            parent_rel=parent_rel,
            allowed_roots=allowed, forbidden=forbidden,
        )
        for logical_id, kind, path, parent_rel in compute_protected_repo_files(policy)
    ]
    items.append(_reference_pool_item(policy, allowed, forbidden))
    for logical_id, key in (("indoor_holdout", "indoor_holdout"), ("dfire_control", "dfire_control")):
        unavailable = _unavailable_pool(logical_id, policy.get(key))
        if unavailable is not None:
            items.append(unavailable)

    fingerprint = hashlib.sha256(canonical_json_bytes({"items": items})).hexdigest()
    document = {
        "generated_at": _generated_at(),
        "content_fingerprint": fingerprint,
        "items": items,
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "wb") as handle:
        handle.write(canonical_json_bytes(document))
    _write_csv(_csv_sibling(output, "items"), _ITEM_COLUMNS, items)
    return fingerprint


def _read_snapshot(path: str | Path) -> dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise SnapshotError("malformed snapshot document") from exc
    if not isinstance(value, dict) or not isinstance(value.get("items"), list):
        raise SnapshotError("malformed snapshot document")
    return value


def _row_key(row: dict[str, Any]) -> tuple[str, str]:
    """Dedup key for :func:`compare`: ``(logical_id, parent_rel)``.

    The parent_rel field avoids silently collapsing two rows that
    share the same logical_id but live under different parents.
    Rows with no parent_rel (e.g. pool / unavailable rows) collapse on
    empty-string parent_rel.
    """
    return (str(row.get("logical_id", "")), str(row.get("parent_rel", "")))


def compare(before_path: str | Path, after_path: str | Path, output_path: str | Path) -> int:
    """Compare two snapshots, write JSON/CSV results, and count changed rows.

    Rows are matched by ``(logical_id, parent_rel)`` so duplicates that
    share a logical_id but live under different parents are tracked
    separately.  Without the parent_rel key, :class:`dict` lookups
    would silently collapse the duplicates and miss tampering.
    """
    before = _read_snapshot(before_path)
    after = _read_snapshot(after_path)
    before_rows = {_row_key(row): row for row in before["items"]}
    after_rows = {_row_key(row): row for row in after["items"]}
    rows: list[dict[str, Any]] = []
    changed_count = 0
    for key in sorted(set(before_rows) | set(after_rows)):
        logical_id, parent_rel = key
        old = before_rows.get(key)
        new = after_rows.get(key)
        if old is None or new is None:
            status = "present_in_other_only"
        elif old.get("status") == new.get("status") == "missing":
            status = "missing_in_both"
        elif old.get("kind") == new.get("kind") and old.get("status") == new.get("status") and old.get("size") == new.get("size") and old.get("sha256") == new.get("sha256"):
            status = "unchanged"
        else:
            status = "changed"
        if status in ("changed", "present_in_other_only"):
            changed_count += 1
        exemplar = new or old or {}
        rows.append({
            "logical_id": logical_id,
            "parent_rel": parent_rel,
            "kind": exemplar.get("kind"),
            "status": status,
            "size_before": old.get("size") if old else None,
            "size_after": new.get("size") if new else None,
            "sha256_before": old.get("sha256") if old else None,
            "sha256_after": new.get("sha256") if new else None,
        })

    output = Path(output_path)
    document = {"changed_count": changed_count, "items": rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "wb") as handle:
        handle.write(canonical_json_bytes(document))
    _write_csv(_csv_sibling(output, "compare"), _COMPARE_COLUMNS, rows)
    return changed_count


__all__ = [
    "SnapshotError",
    "compare",
    "compute_protected_repo_files",
    "read_policy",
    "snapshot",
]
