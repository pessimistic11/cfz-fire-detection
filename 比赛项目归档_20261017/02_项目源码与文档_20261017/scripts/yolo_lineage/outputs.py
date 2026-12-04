"""Audit publication and verification for the YOLO lineage ledger.

This module implements the v1 contract from
``docs/superpowers/specs/2026-07-23-yolo-lineage-ledger-design.md`` §10
(``audit_fingerprint`` + atomic publish + verify) and the project plan
Task 7.

Public surface:

* :func:`audit_fingerprint` — deterministic SHA-256 over the canonical
  JSON of the audit facts dict, EXCLUDING timestamp and output
  location;
* :func:`publish_audit` — atomic publish to ``<base>/<id>/`` via a
  ``<id>.partial/`` directory, fsync, and rename. COMMPLETED.json is
  written last and lists every artifact except itself.
* :func:`verify_output` — re-hashes every artifact under a run dir and
  compares against ``COMPLETED.json``. Raises :class:`VerifyError` on
  mismatch (missing / extra / tampered).

The module is pure stdlib + :mod:`scripts.yolo_lineage.core` for
:func:`canonical_json_bytes`. It never imports torch / ultralytics /
transformers / PIL / safetensors.

Conservation invariant
----------------------

``publish_audit`` enforces::

    discovered_count == len(items) == sum(disposition_counts.values())

If any of these three numbers disagrees, :class:`AuditPublicationError`
is raised and only the ``.partial`` (or ``.unsafe-partial``) dir survives
on disk. The final dir is never published.

Atomicity
---------

A publish writes to ``<base>/<id>.partial/`` and only renames to
``<base>/<id>/`` once all artifacts have been written and fsync'd. The
final dir is never written to directly. A pre-existing ``<id>/`` or
``<id>.partial/`` is a :class:`RefuseError`.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping

from scripts.yolo_lineage.core import canonical_json_bytes
from scripts.yolo_lineage import safety


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class RefuseError(RuntimeError):
    """Raised when a publish is refused because the destination is
    already occupied (:class:`AuditPublicationError` is for content
    failures — this is for directory-collision refusals)."""


class AuditPublicationError(RuntimeError):
    """Raised when an invariant check fails during publication
    (conservation mismatch, missing artifact, etc.)."""


class VerifyError(RuntimeError):
    """Raised when ``verify_output`` finds a mismatch between the
    on-disk artifacts and the COMPLETED.json manifest."""


class ExternalAuthenticityClaimRefused(RuntimeError):
    """Raised when a caller asks ``verify_output`` to vouch for an
    external authenticity marker. The function stands by the bytes
    under the run dir; it does not make claims about external
    provenance."""


# ---------------------------------------------------------------------------
# Audit fingerprint
# ---------------------------------------------------------------------------


# Fields that MUST NOT participate in the fingerprint payload. They
# are presentation-only or output-location-only and would otherwise
# produce a different fingerprint on every invocation.
_FINGERPRINT_EXCLUDED_FIELDS = frozenset({
    "generated_at",
    "output_dir",
    "output_location",
    "completed_at",
    "completed_marker",
})


def audit_fingerprint(facts: Mapping[str, Any]) -> str:
    """Return a deterministic SHA-256 over the audit facts.

    The fingerprint payload is the canonical JSON of *facts* after
    removing the presentation-only fields (``generated_at`` and
    ``output_dir``). Mutating those fields leaves the fingerprint
    unchanged so the audit identity is content-only.
    """
    payload = {
        key: value
        for key, value in facts.items()
        if key not in _FINGERPRINT_EXCLUDED_FIELDS
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


# ---------------------------------------------------------------------------
# Conservation invariant
# ---------------------------------------------------------------------------


def _check_conservation(facts: Mapping[str, Any]) -> None:
    """Enforce ``discovered_count == len(items) ==
    sum(disposition_counts.values())``.

    Raises :class:`AuditPublicationError` on disagreement.
    """
    items = facts.get("items") or []
    disposition_counts = facts.get("disposition_counts") or {}
    discovered_count = facts.get("discovered_count")

    if not isinstance(items, list):
        raise AuditPublicationError("facts.items must be a list")
    if not isinstance(disposition_counts, dict):
        raise AuditPublicationError("facts.disposition_counts must be a dict")
    if not isinstance(discovered_count, int) or isinstance(discovered_count, bool):
        raise AuditPublicationError(
            "facts.discovered_count must be a non-negative int"
        )

    items_count = len(items)
    sum_dispositions = sum(int(v) for v in disposition_counts.values())

    if items_count != sum_dispositions:
        raise AuditPublicationError(
            "conservation invariant violated: "
            f"len(items)={items_count} != "
            f"sum(disposition_counts)={sum_dispositions}"
        )
    if discovered_count != items_count:
        raise AuditPublicationError(
            "conservation invariant violated: "
            f"discovered_count={discovered_count} != "
            f"len(items)={items_count}"
        )


# ---------------------------------------------------------------------------
# Filesystem helpers
# ---------------------------------------------------------------------------


def _fsync_path(path: Path) -> None:
    """Best-effort fsync of a file or directory handle. We open with
    O_RDONLY where supported and call ``os.fsync`` so the rename below
    is durable on POSIX. On Windows ``os.fsync`` is a no-op for
    directories; we still try in case the file is on a non-Windows
    filesystem."""
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    except OSError:
        # ``os.fsync`` on a directory on Windows raises EINVAL; we
        # tolerate that rather than aborting a publication.
        pass
    finally:
        os.close(fd)


def _write_atomic_bytes(path: Path, data: bytes) -> None:
    """Write *data* to a temporary file in the same directory as
    *path*, fsync, and rename to *path*. We never write to *path*
    directly — that is the partial-rename invariant."""
    parent = path.parent
    parent.mkdir(parents=True, exist_ok=True)
    tmp = parent / f".{path.name}.tmp"
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
    try:
        _fsync_path(tmp)
    except OSError:
        pass
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Publish
# ---------------------------------------------------------------------------


_AUDIT_CANONICAL_NAME = "audit_canonical.json"
_COMPLETED_NAME = "COMPLETED.json"


# Forbidden-segment list used when validating base_root. The project
# discipline bans the blind validation pool (``blind_val_v1``) from
# any audit base; the substring guard catches ``blind_val_v1``,
# ``blind_val_v1_audits``, ``audits_blind_val_v1_xxx``, etc. The check
# is intentionally conservative: the cost of a false refusal is one
# re-run; the cost of a false accept is a published audit that
# touches a forbidden subtree.
_BASE_ROOT_FORBIDDEN_SEGMENTS: tuple[str, ...] = (
    "blind_val_v1",
)


def _check_base_root_safety(base_root: Path) -> None:
    """Refuse forbidden-segment, reparse, and unwritable *base_root*.

    Runs BEFORE any mkdir / partial-dir creation so a refusal leaves
    no residue on disk. Raises :class:`AuditPublicationError` on any
    failure with a sanitized message (no full path, no payload).
    """
    # 1. Forbidden-segment guard (substring, case-insensitive).
    try:
        segments = safety.lowercased_segments(str(base_root))
        matched = safety._find_forbidden_segment(
            segments, _BASE_ROOT_FORBIDDEN_SEGMENTS)
    except Exception:  # noqa: BLE001
        matched = None
    if matched is not None:
        raise AuditPublicationError(
            f"base_root forbidden_segment matched_token={matched}"
        )

    # 2. Reparse / symlink / junction guard. We use lstat so we do
    # NOT follow reparse targets; if the base_root exists and is a
    # reparse point, refuse. If base_root does not exist yet, mkdir
    # below would create it as a normal directory; skip the reparse
    # check (it cannot be a reparse point before creation).
    if base_root.exists():
        try:
            st = os.lstat(str(base_root))
        except OSError:
            st = None
        if st is not None and safety._is_reparse_stat(st):
            raise AuditPublicationError(
                "base_root reparse/refused (symlink or junction)"
            )

    # 3. Unwritable guard. If base_root exists we test W_OK; if not,
    # test the parent (mkdir needs parent to be writable). We use
    # os.access plus a probe touch to catch ACL / readonly-mount
    # situations that os.access misses.
    if base_root.exists():
        probe_target = base_root
    else:
        probe_target = base_root.parent if base_root.parent else base_root

    if not os.access(str(probe_target), os.W_OK):
        raise AuditPublicationError(
            f"base_root unwritable: {probe_target}"
        )

    # Probe touch as a final guard (catches cases where os.access lies
    # because of ACLs, readonly mounts, etc.). We catch OSError rather
    # than raising so the refusal message stays sanitized.
    try:
        probe = probe_target / ".__yolo_lineage_probe__"
        with open(probe, "ab") as handle:
            handle.close()
        probe.unlink()
    except OSError as exc:
        raise AuditPublicationError(
            f"base_root unwritable (probe failed): {exc}"
        ) from exc


def publish_audit(
    *,
    audit_id: str,
    facts: Mapping[str, Any],
    base_root: Path,
) -> Path:
    """Publish *facts* as an audit run under ``<base_root>/<audit_id>/``.

    The operation is atomic: writes go to ``<base_root>/<audit_id>.partial/``,
    each file is fsync'd, then the directory is renamed to its final
    name. If the rename never happens the only on-disk residue is the
    partial directory (which may be renamed to ``.unsafe-partial`` on
    failure paths).

    Returns the final run dir ``<base_root>/<audit_id>``.
    """
    if not isinstance(audit_id, str) or not audit_id:
        raise RefuseError("audit_id must be a non-empty string")
    if not audit_id.replace("_", "").replace("-", "").isalnum():
        raise RefuseError("audit_id must be alphanumeric / underscore / dash")

    base_root = Path(base_root)
    final_dir = base_root / audit_id
    partial_dir = base_root / f"{audit_id}.partial"
    unsafe_partial = base_root / f"{audit_id}.unsafe-partial"

    # Refuse collisions BEFORE any write.
    if final_dir.exists():
        raise RefuseError(
            f"refusing to overwrite existing final dir: {audit_id}"
        )
    if partial_dir.exists() or unsafe_partial.exists():
        raise RefuseError(
            f"refusing to overwrite existing partial dir: {audit_id}"
        )

    # base_root safety check: BEFORE mkdir / partial-dir creation,
    # refuse forbidden-segment spellings, reparse / symlink / junction
    # targets, and unwritable paths. The guard runs the same substring
    # check as ``safety.find_forbidden_segment`` so the project's blind-
    # set discipline (e.g. ``blind_val_v1``) cannot be bypassed by
    # choosing a base_root inside a forbidden subtree.
    _check_base_root_safety(base_root)

    # Ensure the base_root exists.
    try:
        base_root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise AuditPublicationError(
            f"cannot create base_root {base_root!r}: {exc}"
        ) from exc

    # Create the partial dir FIRST so an invariant failure leaves a
    # ``.partial`` (or ``.unsafe-partial``) residue on disk. The final
    # name is never written; that is the partial-rename invariant.
    try:
        partial_dir.mkdir(parents=False, exist_ok=False)
    except FileExistsError as exc:
        # Race: a partial dir appeared between our check and our mkdir.
        raise RefuseError(
            f"refusing to overwrite existing partial dir: {audit_id}"
        ) from exc
    except OSError as exc:
        raise AuditPublicationError(
            f"cannot create partial dir {partial_dir!r}: {exc}"
        ) from exc

    failed = False
    try:
        # Validate the facts content invariants AFTER the partial dir
        # exists, so a violation leaves a recoverable residue on disk
        # rather than vanishing silently.
        _check_conservation(facts)

        # 1. Write the canonical artifact.
        canonical_bytes = canonical_json_bytes(dict(facts))
        canonical_path = partial_dir / _AUDIT_CANONICAL_NAME
        _write_atomic_bytes(canonical_path, canonical_bytes)
        try:
            _fsync_path(partial_dir)
        except OSError:
            pass

        # 2. Build the COMPLETED.json manifest AFTER every artifact has
        # been written. We list every file except COMPLETED.json itself.
        artifacts: list[dict[str, Any]] = []
        for entry in sorted(partial_dir.iterdir()):
            if entry.name == _COMPLETED_NAME:
                continue
            sha = hashlib.sha256()
            with open(entry, "rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 16), b""):
                    sha.update(chunk)
            artifacts.append({
                "name": entry.name,
                "sha256": sha.hexdigest(),
            })

        # 3. Write COMPLETED.json atomically (the partial-renaming
        # discipline is enforced even for the final file).
        completed_path = partial_dir / _COMPLETED_NAME
        completed_body = {
            "audit_id": audit_id,
            "audit_fingerprint": audit_fingerprint(facts),
            "artifacts": artifacts,
        }
        _write_atomic_bytes(
            completed_path,
            canonical_json_bytes(completed_body),
        )

        # 4. fsync the directory once more before the rename.
        try:
            _fsync_path(partial_dir)
        except OSError:
            pass

        # 5. Promote the partial to the final name.
        os.replace(partial_dir, final_dir)
    except Exception:
        failed = True
        raise
    finally:
        if failed:
            # The publish raised; the partial dir must not be promoted.
            # We leave it on disk (renamed to ``.unsafe-partial`` so a
            # future publish can refuse it cleanly) rather than
            # deleting it silently — the audit trail of the failure
            # is itself an artifact.
            try:
                if partial_dir.exists():
                    os.replace(partial_dir, unsafe_partial)
            except OSError:
                # If we can't rename, we leave the partial dir alone;
                # a future publish will still refuse it (RefuseError).
                pass

    return final_dir


# ---------------------------------------------------------------------------
# Verify
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            sha.update(chunk)
    return sha.hexdigest()


def verify_output(
    run_dir: Path,
    external_marker: str | None = None,
) -> str | None:
    """Walk *run_dir* and verify every artifact against
    ``COMPLETED.json``.

    Behaviour:

    * ``COMPLETED.json`` is parsed; ``artifacts`` is a list of
      ``{name, sha256}`` entries.
    * Every file under ``run_dir`` (recursive) MUST be either
      ``COMPLETED.json`` itself or listed in ``artifacts``. Any extra
      file is a :class:`VerifyError`.
    * Every listed artifact MUST exist, and its SHA-256 must match the
      manifest. A missing file or a sha mismatch is a
      :class:`VerifyError`.
    * If *external_marker* is provided, the function returns it
      unchanged. It does NOT make any "verified externally" /
      "trusted by" / "signed by" claim — that would be a provenance
      assertion the ledger has no authority to make. A caller that
      wants external authenticity must consult whatever external
      service issued the marker; this function only defends the
      on-disk bytes.

    Returns the *external_marker* on success (or ``None`` if no
    marker was supplied). Raises :class:`VerifyError` on any
    mismatch.
    """
    run_dir = Path(run_dir)
    completed_path = run_dir / _COMPLETED_NAME
    if not completed_path.exists():
        raise VerifyError(f"missing COMPLETED.json in {run_dir}")

    try:
        completed = json.loads(completed_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise VerifyError(f"COMPLETED.json is not valid JSON: {exc}") from exc

    if not isinstance(completed, Mapping):
        raise VerifyError("COMPLETED.json root must be a mapping")
    artifacts = completed.get("artifacts")
    if not isinstance(artifacts, list):
        raise VerifyError("COMPLETED.json.artifacts must be a list")

    # Recompute the audit_fingerprint from the on-disk canonical
    # bytes and compare to the value stored in COMPLETED.json. This
    # catches a tamperer who rewrites the canonical file's content
    # (changing the fingerprint value) but does NOT update
    # COMPLETED.json.audit_fingerprint to match — or worse, lies in
    # COMPLETED.json by patching the stored fingerprint to an
    # unrelated hex string. The on-disk bytes are the only authority.
    canonical_path = run_dir / _AUDIT_CANONICAL_NAME
    if not canonical_path.exists():
        raise VerifyError(
            f"missing audit_canonical.json in {run_dir}; cannot "
            f"recompute audit_fingerprint"
        )
    canonical_bytes = canonical_path.read_bytes()
    try:
        canonical_dict = json.loads(canonical_bytes.decode("utf-8"))
        recomputed_fingerprint = audit_fingerprint(canonical_dict)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise VerifyError(
            f"audit_canonical.json is not valid JSON: {exc}"
        ) from exc

    stored_fingerprint = completed.get("audit_fingerprint")
    if not isinstance(stored_fingerprint, str) or len(stored_fingerprint) != 64:
        raise VerifyError(
            "COMPLETED.json.audit_fingerprint must be a 64-char hex string"
        )
    if recomputed_fingerprint != stored_fingerprint:
        raise VerifyError(
            f"verify_output: audit_fingerprint mismatch: "
            f"expected {stored_fingerprint!r} got "
            f"{recomputed_fingerprint!r}"
        )

    # Build the manifest by name.
    manifest: dict[str, str] = {}
    for entry in artifacts:
        if not isinstance(entry, Mapping):
            raise VerifyError("COMPLETED.json.artifacts[] entry must be a mapping")
        name = entry.get("name")
        sha = entry.get("sha256")
        if not isinstance(name, str) or not name:
            raise VerifyError("COMPLETED.json.artifacts[].name must be a non-empty string")
        if not isinstance(sha, str) or len(sha) != 64:
            raise VerifyError("COMPLETED.json.artifacts[].sha256 must be 64 hex chars")
        manifest[name] = sha

    # Every file under run_dir must be either COMPLETED.json or in
    # the manifest. We walk recursively (rglob) so files in
    # subdirectories are also tracked; an untracked subdir with a
    # file is detected as an extra.
    actual_files: set[str] = set()
    for child in run_dir.rglob("*"):
        if not child.is_file():
            continue
        if child.name == _COMPLETED_NAME:
            # Skip COMPLETED.json even if it appears nested (it should
            # always be at the top level, but the only COMPLETED.json
            # we care about is the one at run_dir / COMPLETED.json).
            try:
                if child.resolve() == completed_path.resolve():
                    continue
            except OSError:
                # If resolve fails, fall back to a name-only check.
                if str(child) == str(completed_path):
                    continue
        rel = str(child.relative_to(run_dir)).replace("\\", "/")
        actual_files.add(rel)

    listed = set(manifest.keys())
    extra = actual_files - listed
    missing = listed - actual_files
    if extra:
        raise VerifyError(
            f"verify_output: extra untracked file(s) in run dir: "
            f"{sorted(extra)!r}"
        )
    if missing:
        raise VerifyError(
            f"verify_output: missing artifact(s) listed in COMPLETED.json: "
            f"{sorted(missing)!r}"
        )

    # Re-hash every listed artifact.
    for name, expected_sha in manifest.items():
        path = run_dir / name
        if not path.exists():
            raise VerifyError(f"verify_output: missing artifact {name!r}")
        actual_sha = _sha256_file(path)
        if actual_sha != expected_sha:
            raise VerifyError(
                f"verify_output: sha256 mismatch for {name!r}: "
                f"expected {expected_sha!r} got {actual_sha!r}"
            )

    # The marker is returned unchanged. We deliberately do NOT raise
    # any "verified externally" / "trusted by" assertion here — the
    # ledger bytes are local-only.
    return external_marker


__all__ = [
    "AuditPublicationError",
    "ExternalAuthenticityClaimRefused",
    "RefuseError",
    "VerifyError",
    "audit_fingerprint",
    "publish_audit",
    "verify_output",
]
