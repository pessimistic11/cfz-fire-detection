"""Independent reviewer for a published YOLO lineage audit.

This is a deliberately *independent*, pure-stdlib re-implementation of the
schema / invariant / fingerprint checks that
:mod:`scripts.yolo_lineage.outputs` and ``scripts.audit_yolo_lineage``
apply when they publish an audit. It exists to be a second pair of eyes:
if the producer and this reviewer share code, a bug in the shared code
passes both. So this file imports NOTHING from ``scripts.yolo_lineage``
and re-derives every check in-line.

What it checks (all from the on-disk bytes, no external authority):

* ``audit_canonical.json`` parses, carries every required top-level key,
  and satisfies the conservation invariant
  ``discovered_count == len(items) == sum(disposition_counts.values())``.
* the status axis is read *before* the count: a dataset / overlap record
  whose ``status`` is not ``measured`` MUST carry ``count == None`` (never
  a folded-in ``0``).
* the ``audit_fingerprint`` re-derived from the canonical bytes matches
  the value stored in ``COMPLETED.json`` (catches a lying manifest).
* every regular file under the run dir is listed in
  ``COMPLETED.json.artifacts[]`` with a matching SHA-256; no extra, no
  missing (catches tamper / untracked drops).

Forbidden-path discipline: a candidate whose ``path`` carries a forbidden
token (e.g. ``blind_val_v1``) is refused, and the error echoes ONLY the
matched token, never the original spelling.

Exit codes (documented in ``--help``):

  0  OK — the published audit verifies
  2  the canonical/fingerprint/artifact content failed verification
  3  the run dir is missing / unreadable / not a directory

Pure stdlib. Never imports torch / ultralytics / transformers / PIL /
safetensors / scripts.yolo_lineage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class VerifyFailed(RuntimeError):
    """Raised when the reviewer finds a content / invariant / schema
    failure in the published audit. Carries an ``error_kind`` for the
    JSON summary and (for forbidden-path refusals) only the matched
    token — never the original path."""

    def __init__(self, message: str, *, error_kind: str = "verify_failed") -> None:
        self.error_kind = error_kind
        super().__init__(message)


# ---------------------------------------------------------------------------
# Constants (re-derived, NOT imported from scripts.yolo_lineage)
# ---------------------------------------------------------------------------


_AUDIT_CANONICAL_NAME = "audit_canonical.json"
_COMPLETED_NAME = "COMPLETED.json"

# The richer canonical top-level schema the reviewer independently
# validates. This is the second-pair-of-eyes contract; publishers must
# emit every one of these keys.
REQUIRED_TOP_LEVEL_KEYS: tuple[str, ...] = (
    "schema_version",
    "generated_at",
    "candidates",
    "model_assets",
    "datasets",
    "validation_references",
    "registries",
    "reconciliation",
    "summary",
    "audit_fingerprint",
)

# Fields excluded from the fingerprint payload. MUST match
# scripts.yolo_lineage.outputs._FINGERPRINT_EXCLUDED_FIELDS so the
# re-derived fingerprint equals the one publish_audit wrote.
_FINGERPRINT_EXCLUDED_FIELDS = frozenset({
    "generated_at",
    "output_dir",
    "output_location",
    "completed_at",
    "completed_marker",
})

# Canonical candidate status axis.
_CANONICAL_STATUSES = frozenset({
    "eligible_engineering_dev",
    "dev_contaminated",
    "independent_eval_only",
    "provenance_unknown",
    "not_available",
})

# Project blind-set discipline: these tokens must never appear in an
# echoed path. See CLAUDE.md §11 / §2.
_FORBIDDEN_TOKENS: tuple[str, ...] = (
    "blind_val_v1",
    "lockbox",
    "openfire",
)

_MEASURED_STATUS = "measured"

# Phase A-R4 (§7.6.7 item 4) reviewer semantic invariants. The 5-key
# ``allowed_uses`` axis and the per-status gate table are the second
# pair of eyes against the rich canonical producer; they MUST agree
# with the adjudicator's outputs when ``allowed_uses`` is present.
_ALLOWED_USES_KEYS: frozenset[str] = frozenset({
    "asset_recompute",
    "official_dev_diagnostic",
    "official_dev_engineering_comparison",
    "independent_eval",
    "promotion_candidate",
})
_SELECTION_PROVENANCE_VALUES = frozenset({
    "preregistered",
    "train_derived",
    "dev_derived",
    "reconstructed",
    "unknown",
})

# ``None`` means candidate-specific, but the value must still be bool.
_ALLOWED_USES_EXPECTED: dict[str, dict[str, bool | None]] = {
    "eligible_engineering_dev": {
        "asset_recompute": True,
        "official_dev_diagnostic": True,
        "official_dev_engineering_comparison": True,
        "independent_eval": True,
        "promotion_candidate": None,
    },
    "independent_eval_only": {
        "asset_recompute": True,
        "official_dev_diagnostic": False,
        "official_dev_engineering_comparison": False,
        "independent_eval": True,
        "promotion_candidate": False,
    },
    "dev_contaminated": {
        "asset_recompute": True,
        "official_dev_diagnostic": False,
        "official_dev_engineering_comparison": False,
        "independent_eval": True,
        "promotion_candidate": False,
    },
    "provenance_unknown": {
        "asset_recompute": True,
        "official_dev_diagnostic": False,
        "official_dev_engineering_comparison": False,
        "independent_eval": False,
        "promotion_candidate": False,
    },
    "not_available": {
        "asset_recompute": True,
        "official_dev_diagnostic": False,
        "official_dev_engineering_comparison": False,
        "independent_eval": False,
        "promotion_candidate": False,
    },
}
# selection_provenance -> statuses the row is FORBIDDEN from carrying
# (the inverse of the adjudicator's dev_derived->independent_eval_only
# rule and the unknown->provenance_unknown rule).
_SELECTION_PROVENANCE_FORBIDDEN_STATUSES: dict[str, frozenset[str]] = {
    "dev_derived": frozenset({
        "eligible_engineering_dev",
    }),
    "reconstructed": frozenset({
        "eligible_engineering_dev",
    }),
    "unknown": frozenset({
        "eligible_engineering_dev",
        "dev_contaminated",
        "independent_eval_only",
    }),
}


# ---------------------------------------------------------------------------
# Canonical JSON (re-implemented, identical bytes to core.canonical_json_bytes)
# ---------------------------------------------------------------------------


def canonical_json_bytes(value: object) -> bytes:
    """Deterministic JSON bytes: sorted keys, UTF-8, compact separators,
    single trailing LF. Re-implemented here so the reviewer shares no
    code with the producer."""
    body = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return body.encode("utf-8") + b"\n"


def audit_fingerprint(facts: Mapping[str, Any]) -> str:
    """Re-derive the SHA-256 audit fingerprint over the canonical JSON of
    *facts* with the presentation-only fields removed."""
    payload = {
        key: value
        for key, value in facts.items()
        if key not in _FINGERPRINT_EXCLUDED_FIELDS
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


# ---------------------------------------------------------------------------
# Forbidden-token guard (echoes token only, never the full path)
# ---------------------------------------------------------------------------


def _find_forbidden_token(raw: object) -> str | None:
    """Return the first forbidden token found in *raw* (case-insensitive
    substring over path segments), or ``None``. The original spelling is
    never returned — only the matched token — so a caller may safely put
    the return value in an error message."""
    if not isinstance(raw, str):
        return None
    segments = raw.replace("\\", "/").casefold().split("/")
    for segment in segments:
        for token in _FORBIDDEN_TOKENS:
            if token in segment:
                return token
    return None


# ---------------------------------------------------------------------------
# Schema / invariant validation (re-implemented in-line)
# ---------------------------------------------------------------------------


def validate_canonical(doc: Mapping[str, Any]) -> None:
    """Independently validate the canonical audit document.

    Raises :class:`VerifyFailed` on any schema / invariant / status-axis
    / forbidden-path violation.
    """
    if not isinstance(doc, Mapping):
        raise VerifyFailed(
            "audit_canonical.json root must be a mapping",
            error_kind="schema",
        )

    # 1. Required top-level keys.
    missing = [key for key in REQUIRED_TOP_LEVEL_KEYS if key not in doc]
    if missing:
        raise VerifyFailed(
            "audit_canonical.json missing required keys: "
            + ", ".join(sorted(missing)),
            error_kind="schema",
        )

    # 2. Conservation invariant.
    items = doc.get("items")
    if not isinstance(items, list):
        raise VerifyFailed("facts.items must be a list", error_kind="conservation")
    disposition_counts = doc.get("disposition_counts")
    if not isinstance(disposition_counts, Mapping):
        raise VerifyFailed(
            "facts.disposition_counts must be a mapping",
            error_kind="conservation",
        )
    discovered_count = doc.get("discovered_count")
    if not isinstance(discovered_count, int) or isinstance(discovered_count, bool):
        raise VerifyFailed(
            "facts.discovered_count must be an int",
            error_kind="conservation",
        )
    items_count = len(items)
    try:
        sum_dispositions = sum(int(v) for v in disposition_counts.values())
    except (TypeError, ValueError) as exc:
        raise VerifyFailed(
            "disposition_counts values must be ints",
            error_kind="conservation",
        ) from exc
    if not (discovered_count == items_count == sum_dispositions):
        raise VerifyFailed(
            "conservation invariant violated: "
            f"discovered_count={discovered_count} len(items)={items_count} "
            f"sum(disposition_counts)={sum_dispositions}",
            error_kind="conservation",
        )

    # 3. Status-axis semantics on datasets / overlap records: read status
    #    BEFORE count. A non-measured status must carry count == None.
    datasets = doc.get("datasets")
    if not isinstance(datasets, list):
        raise VerifyFailed("facts.datasets must be a list", error_kind="schema")
    for record in datasets:
        if not isinstance(record, Mapping):
            raise VerifyFailed(
                "datasets[] entry must be a mapping", error_kind="schema"
            )
        status = record.get("status")
        count = record.get("count")
        if status != _MEASURED_STATUS and count is not None:
            raise VerifyFailed(
                "status-axis violation: an unmeasured dataset record "
                f"(status={status!r}) must carry count=None, not "
                f"{count!r}; consumers must read status before count",
                error_kind="status_axis",
            )
        if status == _MEASURED_STATUS and not (
            isinstance(count, int) and not isinstance(count, bool) and count >= 0
        ):
            raise VerifyFailed(
                "status-axis violation: a measured dataset record must "
                "carry a non-negative int count",
                error_kind="status_axis",
            )

    # 4. Forbidden-path discipline over candidates (and their assets).
    candidates = doc.get("candidates")
    if not isinstance(candidates, list):
        raise VerifyFailed("facts.candidates must be a list", error_kind="schema")
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            raise VerifyFailed(
                "candidates[] entry must be a mapping", error_kind="schema"
            )
        for field in ("path", "resolved_path", "display_path"):
            token = _find_forbidden_token(candidate.get(field))
            if token is not None:
                # Echo ONLY the matched token; never the original spelling.
                raise VerifyFailed(
                    f"forbidden token in candidate path: matched_token={token}",
                    error_kind="forbidden_path",
                )
        status = candidate.get("status")
        if status is not None and status not in _CANONICAL_STATUSES:
            raise VerifyFailed(
                f"unknown candidate status: {status!r}",
                error_kind="schema",
            )

    # 5. Phase A-R4 semantic invariants apply to rich schema v2+.
    schema_version = doc.get("schema_version")
    is_rich_v2 = (
        isinstance(schema_version, int)
        and not isinstance(schema_version, bool)
        and schema_version >= 2
    )
    if is_rich_v2:
        _check_semantic_invariants(candidates)

    # A globally safe audit cannot contain an unresolved candidate.
    # The reverse is intentionally not required: a globally unsafe
    # audit may still contain individually usable candidates.
    if is_rich_v2 and doc.get("safe_for_evaluation") is True:
        for candidate in candidates:
            if candidate.get("status") in {"provenance_unknown", "not_available"}:
                raise VerifyFailed(
                    "safe_for_evaluation=True conflicts with unresolved "
                    f"candidate_id={candidate.get('candidate_id')!r}",
                    error_kind="semantic",
                )


def _check_semantic_invariants(candidates: list) -> None:
    """Enforce the four A-R4 reviewer semantic invariants.

    (i)  candidate_id uniqueness across ``candidates[].candidate_id``
         (or ``logical_id`` when ``candidate_id`` is absent).
    (ii) status<->selection_provenance correspondence.
    (iii) status<->allowed_uses consistency.
    (iv) allowed_uses completeness (5 canonical keys).

    On any violation raise :class:`VerifyFailed` with the appropriate
    ``error_kind``. ``status_axis`` for schema-shape issues, ``semantic``
    for cross-field consistency.
    """
    seen_ids: dict[str, str] = {}
    for idx, candidate in enumerate(candidates):
        if not isinstance(candidate, Mapping):
            continue
        # (i) candidate_id uniqueness ---------------------------------
        cid = candidate.get("candidate_id")
        if not isinstance(cid, str) or not cid.strip():
            raise VerifyFailed(
                f"candidates[{idx}].candidate_id must be a non-empty string",
                error_kind="schema",
            )
        if cid in seen_ids:
            raise VerifyFailed(
                f"duplicate candidate_id: {cid!r} "
                f"(first seen at index {seen_ids[cid]}; "
                f"duplicated at index {idx})",
                error_kind="semantic",
            )
        seen_ids[cid] = str(idx)

        status = candidate.get("status")
        if status not in _CANONICAL_STATUSES:
            raise VerifyFailed(
                f"candidate_id={cid!r} has invalid status={status!r}",
                error_kind="schema",
            )

        # (ii) status<->selection_provenance --------------------------
        selection_provenance = candidate.get("selection_provenance")
        if selection_provenance not in _SELECTION_PROVENANCE_VALUES:
            raise VerifyFailed(
                f"candidate_id={cid!r} must carry canonical "
                f"selection_provenance, got {selection_provenance!r}",
                error_kind="schema",
            )
        forbidden = _SELECTION_PROVENANCE_FORBIDDEN_STATUSES.get(
            selection_provenance
        )
        if forbidden is not None and status in forbidden:
            raise VerifyFailed(
                f"semantic violation: candidate_id={cid!r} carries "
                f"status={status!r} but selection_provenance="
                f"{selection_provenance!r} forces a stricter status "
                f"(allowed: {sorted(_CANONICAL_STATUSES - forbidden)!r})",
                error_kind="semantic",
            )

        # (iii, iv) allowed_uses consistency + completeness -----------
        allowed_uses = candidate.get("allowed_uses")
        if not isinstance(allowed_uses, Mapping):
            raise VerifyFailed(
                f"candidate_id={cid!r}: allowed_uses must be a mapping",
                error_kind="schema",
            )
        actual_keys = set(allowed_uses.keys())
        if actual_keys != _ALLOWED_USES_KEYS:
            missing_keys = _ALLOWED_USES_KEYS - actual_keys
            extra_keys = actual_keys - _ALLOWED_USES_KEYS
            raise VerifyFailed(
                f"candidate_id={cid!r}: allowed_uses keys differ from "
                f"canonical set; missing={sorted(missing_keys)!r} "
                f"extra={sorted(extra_keys)!r}",
                error_kind="schema",
            )
        expected = _ALLOWED_USES_EXPECTED[status]
        for key, expected_value in expected.items():
            actual_value = allowed_uses[key]
            if not isinstance(actual_value, bool):
                raise VerifyFailed(
                    f"candidate_id={cid!r}: allowed_uses[{key!r}] "
                    f"must be bool, got {actual_value!r}",
                    error_kind="schema",
                )
            if expected_value is not None and actual_value is not expected_value:
                raise VerifyFailed(
                    f"semantic violation: candidate_id={cid!r} "
                    f"status={status!r} requires allowed_uses[{key!r}]="
                    f"{expected_value!r}, got {actual_value!r}",
                    error_kind="semantic",
                )


def summarize_canonical(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Validate *doc* and return a compact review summary.

    Surfaces every candidate status seen and the list of candidate_ids
    carrying ``cross_ledger_audit_pending == True``.
    """
    validate_canonical(doc)
    candidates = doc.get("candidates") or []
    statuses = sorted({
        str(c.get("status")) for c in candidates
        if isinstance(c, Mapping) and c.get("status") is not None
    })
    pending = [
        str(c.get("candidate_id") or c.get("logical_id"))
        for c in candidates
        if isinstance(c, Mapping) and bool(c.get("cross_ledger_audit_pending"))
    ]
    return {
        "candidate_statuses": statuses,
        "cross_ledger_audit_pending": pending,
        "discovered_count": int(doc.get("discovered_count") or 0),
    }


# ---------------------------------------------------------------------------
# On-disk readers
# ---------------------------------------------------------------------------


def read_canonical(run_dir: Path) -> dict[str, Any]:
    """Read + validate ``audit_canonical.json`` under *run_dir*."""
    canonical_path = run_dir / _AUDIT_CANONICAL_NAME
    if not canonical_path.exists():
        raise VerifyFailed(
            f"missing {_AUDIT_CANONICAL_NAME} in run dir",
            error_kind="missing_canonical",
        )
    try:
        doc = json.loads(canonical_path.read_bytes().decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise VerifyFailed(
            f"{_AUDIT_CANONICAL_NAME} is not valid JSON: {exc}",
            error_kind="canonical_parse",
        ) from exc
    if not isinstance(doc, dict):
        raise VerifyFailed(
            f"{_AUDIT_CANONICAL_NAME} root must be a mapping",
            error_kind="schema",
        )
    validate_canonical(doc)
    return doc


def check_completed(run_dir: Path) -> dict[str, Any]:
    """Read ``COMPLETED.json`` and cross-check its ``audit_fingerprint``
    against the value re-derived from the on-disk canonical bytes."""
    completed_path = run_dir / _COMPLETED_NAME
    if not completed_path.exists():
        raise VerifyFailed(
            f"missing {_COMPLETED_NAME} in run dir",
            error_kind="missing_completed",
        )
    try:
        completed = json.loads(completed_path.read_bytes().decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise VerifyFailed(
            f"{_COMPLETED_NAME} is not valid JSON: {exc}",
            error_kind="completed_parse",
        ) from exc
    if not isinstance(completed, dict):
        raise VerifyFailed(
            f"{_COMPLETED_NAME} root must be a mapping", error_kind="schema"
        )

    # Re-derive the fingerprint from the on-disk canonical bytes.
    canonical_path = run_dir / _AUDIT_CANONICAL_NAME
    if not canonical_path.exists():
        raise VerifyFailed(
            f"missing {_AUDIT_CANONICAL_NAME}; cannot recompute fingerprint",
            error_kind="missing_canonical",
        )
    try:
        canonical_doc = json.loads(canonical_path.read_bytes().decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise VerifyFailed(
            f"{_AUDIT_CANONICAL_NAME} is not valid JSON: {exc}",
            error_kind="canonical_parse",
        ) from exc
    recomputed = audit_fingerprint(canonical_doc)

    stored = completed.get("audit_fingerprint")
    if not isinstance(stored, str) or len(stored) != 64:
        raise VerifyFailed(
            f"{_COMPLETED_NAME}.audit_fingerprint must be 64 hex chars",
            error_kind="fingerprint",
        )
    if recomputed != stored:
        raise VerifyFailed(
            "audit_fingerprint mismatch: the COMPLETED.json manifest does "
            "not match the on-disk canonical bytes",
            error_kind="fingerprint",
        )
    return completed


def scan_run_dir(run_dir: Path, completed: Mapping[str, Any]) -> None:
    """Walk *run_dir* recursively; every regular file (except
    ``COMPLETED.json``) MUST be listed in ``completed.artifacts[]`` with a
    matching SHA-256. Extra / missing / mismatched -> :class:`VerifyFailed`.

    Forbidden-residue discipline: any directory (or extra-file relative
    path) whose spelling contains a forbidden token (substring,
    case-insensitive) is refused with ``error_kind='forbidden_residue'``
    and the message echoes ONLY the matched token — never the original
    spelling.
    """
    artifacts = completed.get("artifacts")
    if not isinstance(artifacts, list):
        raise VerifyFailed(
            f"{_COMPLETED_NAME}.artifacts must be a list", error_kind="schema"
        )
    manifest: dict[str, str] = {}
    for entry in artifacts:
        if not isinstance(entry, Mapping):
            raise VerifyFailed(
                "artifacts[] entry must be a mapping", error_kind="schema"
            )
        name = entry.get("name")
        sha = entry.get("sha256")
        if not isinstance(name, str) or not name:
            raise VerifyFailed(
                "artifacts[].name must be a non-empty string", error_kind="schema"
            )
        if not isinstance(sha, str) or len(sha) != 64:
            raise VerifyFailed(
                "artifacts[].sha256 must be 64 hex chars", error_kind="schema"
            )
        manifest[name] = sha

    completed_path = (run_dir / _COMPLETED_NAME).resolve()
    actual: set[str] = set()
    for child in run_dir.rglob("*"):
        if child.is_dir():
            # Refuse any directory whose name contains a forbidden token
            # (case-insensitive substring match). Echo ONLY the matched
            # token in the error message; never the original spelling.
            token = _find_forbidden_token(child.name)
            if token is not None:
                raise VerifyFailed(
                    f"forbidden residue in run dir: matched_token={token}",
                    error_kind="forbidden_residue",
                )
            continue
        if not child.is_file():
            continue
        if child.name == _COMPLETED_NAME:
            try:
                if child.resolve() == completed_path:
                    continue
            except OSError:
                if str(child) == str(run_dir / _COMPLETED_NAME):
                    continue
        rel = str(child.relative_to(run_dir)).replace("\\", "/")
        actual.add(rel)

    listed = set(manifest.keys())
    extra = actual - listed
    missing = listed - actual
    if extra:
        # For each extra artifact, run its relative path through the
        # forbidden-token substring check. If matched, echo ONLY the
        # matched token and emit 'forbidden_residue'; otherwise the
        # relative path is allowed in the message.
        redacted: list[str] = []
        for rel in sorted(extra):
            token = _find_forbidden_token(rel)
            if token is not None:
                redacted.append(token)
            else:
                redacted.append(rel)
        # If any redaction happened, prefer 'forbidden_residue'.
        kind = (
            "forbidden_residue"
            if any(_find_forbidden_token(rel) is not None for rel in sorted(extra))
            else "extra_artifact"
        )
        raise VerifyFailed(
            f"extra untracked file(s) in run dir: {redacted!r}",
            error_kind=kind,
        )
    if missing:
        raise VerifyFailed(
            f"missing artifact(s) listed in {_COMPLETED_NAME}: {sorted(missing)!r}",
            error_kind="missing_artifact",
        )
    for name, expected_sha in manifest.items():
        path = run_dir / name
        sha = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 16), b""):
                sha.update(chunk)
        if sha.hexdigest() != expected_sha:
            raise VerifyFailed(
                f"sha256 mismatch for artifact {name!r}",
                error_kind="tampered_artifact",
            )


# ---------------------------------------------------------------------------
# Top-level review
# ---------------------------------------------------------------------------


def review(run_dir: Path) -> dict[str, Any]:
    """Independently review the published audit under *run_dir*.

    Returns an OK summary dict, or raises :class:`VerifyFailed`.
    """
    run_dir = Path(run_dir)
    doc = read_canonical(run_dir)
    completed = check_completed(run_dir)
    scan_run_dir(run_dir, completed)
    summary = summarize_canonical(doc)
    summary["ok"] = True
    summary["run_dir"] = str(run_dir)
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


_EXIT_OK = 0
_EXIT_VERIFY_FAILED = 2
_EXIT_MISSING = 3


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="review_yolo_lineage_audit.py",
        description=(
            "Independent stdlib-only reviewer for a published YOLO lineage "
            "audit run dir. Re-derives every schema / invariant / "
            "fingerprint check without importing the producer package."
        ),
        epilog=(
            "Exit codes:\n"
            "  0  OK — the published audit verifies\n"
            "  2  content verification failed (canonical/fingerprint/artifact)\n"
            "  3  run dir missing / unreadable / not a directory"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--run-dir",
        required=True,
        help="Path to the published run dir (e.g. <base>/<audit_id>/).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print a JSON summary on stdout.",
    )
    return parser


def _emit(summary: Mapping[str, Any], as_json: bool) -> None:
    if as_json:
        sys.stdout.write(json.dumps(summary, sort_keys=True) + "\n")
    else:
        if summary.get("ok"):
            sys.stdout.write("OK\n")
        else:
            sys.stdout.write(
                f"FAIL error_kind={summary.get('error_kind')}\n"
            )


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    run_dir = Path(args.run_dir)

    if not run_dir.exists() or not run_dir.is_dir():
        _emit(
            {
                "ok": False,
                "error_kind": "missing_run_dir",
                "error_message": f"run_dir does not exist or is not a dir: {run_dir}",
                "exit_code": _EXIT_MISSING,
            },
            args.json,
        )
        return _EXIT_MISSING

    try:
        summary = review(run_dir)
    except VerifyFailed as exc:
        _emit(
            {
                "ok": False,
                "error_kind": exc.error_kind,
                "error_message": str(exc),
                "exit_code": _EXIT_VERIFY_FAILED,
            },
            args.json,
        )
        return _EXIT_VERIFY_FAILED

    summary.setdefault("exit_code", _EXIT_OK)
    _emit(summary, args.json)
    return _EXIT_OK


__all__ = [
    "VerifyFailed",
    "REQUIRED_TOP_LEVEL_KEYS",
    "canonical_json_bytes",
    "audit_fingerprint",
    "validate_canonical",
    "summarize_canonical",
    "read_canonical",
    "check_completed",
    "scan_run_dir",
    "review",
    "main",
]


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
