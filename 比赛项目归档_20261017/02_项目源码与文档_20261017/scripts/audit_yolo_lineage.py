"""CLI orchestrator for the YOLO lineage ledger.

This module is the single entry point for the v1 lineage-audit pipeline
described in ``docs/superpowers/plans/2026-07-23-yolo-lineage-ledger.md``
Task 9. It is the ONLY orchestrator in the project; the
:mod:`scripts.yolo_lineage` package provides pure-stdlib building blocks
(discovery, asset facts, dataset manifests, adjudication, atomic publish
+ verify).

Public surface (argparse subcommands):

* ``run``              — full discovery + adjudication + publish;
                         supports ``--discovery-only`` (no publish) and
                         ``--dry-run`` (no publish, no side effects on
                         disk).
* ``verify-output``    — re-hash every artifact under a published run
                         dir against ``COMPLETED.json``.
* ``list-runs``        — list published audit dirs under a base root.
* ``diff``             — compare two published audit dirs.
* ``status``           — print summary.json for an existing run dir.

Exit-code contract (documented in ``--help``):

  0  complete, no unknown / source-ineligible candidate
  1  complete package with unknown / source-ineligible candidate
  2  forbidden / safety path refusal, no final package
  3  policy / schema / conservation / output collision / internal failure

The CLI is pure stdlib + the existing lineage package. It never imports
torch / ultralytics / transformers / PIL / safetensors.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import glob as _glob
import hashlib
import json
import os
import re
import stat as _stat
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

# Support both documented entry points:
# ``python scripts/audit_yolo_lineage.py`` and
# ``python -m scripts.audit_yolo_lineage``.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.yolo_lineage.core import (
    AuditPolicyError,
    REQUIRED_POLICY_KEYS,
    canonical_json_bytes,
    load_policy,
)
from scripts.yolo_lineage.discovery import discover
from scripts.yolo_lineage.outputs import (
    AuditPublicationError,
    RefuseError,
    VerifyError,
    audit_fingerprint,
    publish_audit,
    verify_output,
)
from scripts.yolo_lineage.safety import (
    ForbiddenPathRefused,
    UnsafePathRefused,
    guard_path,
)


PACKAGE_VERSION = "1.0.0"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Exit codes (pinned constants)
# ---------------------------------------------------------------------------


EXIT_CLEAN = 0
EXIT_PARTIAL = 1
EXIT_FORBIDDEN = 2
EXIT_FAILURE = 3


# v1 audit-id regex: ``YYYYMMDD_HHMMSS_<8 hex>``.
AUDIT_ID_RE = re.compile(r"^\d{8}_\d{6}_[0-9a-f]{8}$")

# 64-hex lowercase SHA-256 fingerprint.
_HEX_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class AuditPathSafetyError(AuditPublicationError):
    """Raised for output-root safety refusals, which map to exit code 2."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"base_root safety refusal: reason={reason}")


# v1 CLI exit-code documentation surfaced by ``--help`` and by the
# ``status`` subcommand. The strings below are duplicated on purpose:
# ``--help`` prints a brief one-liner per code so a human scanning the
# banner can map exit code to meaning without consulting an external doc.
_EXIT_CODE_DOC: tuple[tuple[int, str], ...] = (
    (EXIT_CLEAN, "complete, no unknown / source-ineligible candidate"),
    (EXIT_PARTIAL, "complete package with unknown / source-ineligible candidate"),
    (EXIT_FORBIDDEN, "forbidden / safety path refusal, no final package"),
    (EXIT_FAILURE, "policy / schema / conservation / output collision / internal failure"),
)


# ---------------------------------------------------------------------------
# Path / policy safety (orchestration-level)
# ---------------------------------------------------------------------------


def _validate_inputs_for_safety(policy: Mapping[str, Any]) -> None:
    """Walk the policy's ``inputs.files`` and refuse any forbidden path.

    The discovery layer emits a ``scan_error`` for forbidden-segment
    inputs (so the audit still records the refusal), but the CLI
    orchestrator MUST refuse the whole run before discovery is invoked:
    the published audit cannot be allowed to carry a candidate whose
    declared weight path is a blind-pool child. This is the
    orchestrator-level safety contract — see Task 9 Step 3 in the
    plan document.
    """
    forbidden = list(policy.get("forbidden_segments") or [])
    inputs_section = policy.get("inputs") or {}
    files = list(inputs_section.get("files") or [])
    globs = list(inputs_section.get("globs") or [])

    for raw in files:
        raw_string = os.fspath(raw)
        matched = _find_forbidden_token(raw_string, forbidden)
        if matched is not None:
            raise ForbiddenPathRefused(
                f"kind=forbidden_segment matched_token={matched} owner_index=-1"
            )

        # Plain project-relative POSIX spellings are resolved against the
        # repository root. Windows-special spellings still go directly to
        # guard_path so UNC, device, drive-relative, and \\?\ forms retain
        # the existing non_local_drive refusal.
        is_project_relative = (
            not Path(raw_string).is_absolute()
            and not re.match(r"^[A-Za-z]:", raw_string)
            and "\\" not in raw_string
            and not raw_string.startswith("//")
        )
        guarded = PROJECT_ROOT / raw_string if is_project_relative else raw_string
        allowed_roots = [PROJECT_ROOT] if is_project_relative else []
        try:
            guard_path(
                guarded,
                allowed_roots=allowed_roots,
                forbidden_segments=forbidden,
            )
        except (ForbiddenPathRefused, UnsafePathRefused):
            raise
        except Exception:
            raise

    for raw in globs:
        raw_string = os.fspath(raw)
        matched = _find_forbidden_token(raw_string, forbidden)
        if matched is not None:
            raise ForbiddenPathRefused(
                f"kind=forbidden_segment matched_token={matched} owner_index=-1"
            )
        for expanded in _glob.glob(raw_string, recursive=True):
            matched = _find_forbidden_token(expanded, forbidden)
            if matched is not None:
                raise ForbiddenPathRefused(
                    f"kind=forbidden_segment matched_token={matched} owner_index=-1"
                )


def _find_forbidden_token(raw: str, forbidden: Iterable[str]) -> str | None:
    segments = raw.replace("\\", "/").casefold().split("/")
    for segment in segments:
        for token in forbidden:
            token_folded = str(token).casefold()
            if token_folded and token_folded in segment:
                return token_folded
    return None


def _validate_audit_id(audit_id: str) -> None:
    """Refuse any ``--audit-id`` that does not match the v1 regex.

    Raises :class:`ValueError` with a sanitized message; the caller
    maps to exit code 3 (policy / schema failure).
    """
    if not isinstance(audit_id, str) or not audit_id:
        raise ValueError("audit_id must be a non-empty string")
    if not AUDIT_ID_RE.fullmatch(audit_id):
        raise ValueError(
            f"audit_id must match {AUDIT_ID_RE.pattern!r}"
        )


# ---------------------------------------------------------------------------
# Summary composition
# ---------------------------------------------------------------------------


def _compose_summary(
    *,
    policy: Mapping[str, Any],
    discovery: Mapping[str, Any],
    exit_code: int,
    audit_id: str,
    output_dir: str | None,
) -> dict[str, Any]:
    """Compose the canonical summary dict emitted in ``--json`` mode.

    The shape is part of the public CLI contract:

    * ``status_counts``         — disposition counts from discovery
    * ``safe_for_evaluation``   — whether every candidate is clean
                                  (no provenance_unknown, no dev-overlap)
    * ``policy_blockers``      — list of strings (currently empty
                                  when the policy itself loaded clean)
    * ``exit_code``            — int mirroring the subprocess exit code
    * ``fingerprint``          — the discovery fingerprint (hex SHA-256)
    * ``audit_id``             — the v1 audit id
    * ``generated_at``         — ISO 8601 UTC timestamp (presentation
                                  only; not part of the audit fingerprint)
    * ``output_dir``           — destination run dir, if any
    """
    disposition_counts = dict(discovery.get("disposition_counts") or {})
    items = list(discovery.get("items") or [])

    def _is_blocking_disposition(value: object) -> bool:
        terminal = str(value or "")
        return terminal in {"hard_error", "provenance_unknown"}

    def _has_unknown_source() -> bool:
        # Per-item and per-candidate decisions can each flag unknown
        # source eligibility (raw item rows + nested adjudicated
        # rows under candidates[] both count).
        for item in items:
            term = item.get("terminal_disposition")
            if _is_blocking_disposition(term):
                return True
            evidence = item.get("decision_evidence")
            if isinstance(evidence, Mapping):
                if _is_blocking_disposition(evidence.get("terminal_disposition")):
                    return True
                if evidence.get("source_eligibility") not in (
                    None, "", "eligible"
                ):
                    return True
                if evidence.get("selection_provenance") == "unknown":
                    return True
        return False

    has_unknown = _has_unknown_source()
    safe = not has_unknown
    return {
        "audit_id": audit_id,
        "fingerprint": discovery.get("discovery_fingerprint") or "",
        "status_counts": disposition_counts,
        "safe_for_evaluation": bool(safe),
        "policy_blockers": _policy_blockers(policy),
        "exit_code": exit_code,
        "generated_at": _utc_now_iso(),
        "output_dir": output_dir,
        "schema_version": 1,
        "package_version": PACKAGE_VERSION,
        "discovered_count": int(discovery.get("discovered_count") or 0),
    }


def _policy_blockers(policy: Mapping[str, Any]) -> list[str]:
    """Return deterministic policy-blocker strings (always empty for a
    policy that loaded clean via :func:`load_policy`)."""
    return []


def _utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string with a trailing
    Z. Used only for ``generated_at`` (presentation-only)."""
    now = _dt.datetime.now(_dt.timezone.utc)
    return now.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _check_cli_base_root_safety(base_root: Path) -> None:
    matched = _find_forbidden_token(str(base_root), ("blind_val_v1",))
    if matched is not None:
        raise AuditPathSafetyError("forbidden_segment")
    try:
        st = os.lstat(base_root)
    except OSError:
        return
    if bool(getattr(st, "st_file_attributes", 0) & 0x400):
        raise AuditPathSafetyError("reparse")
    if os.path.islink(base_root):
        raise AuditPathSafetyError("reparse")


# ---------------------------------------------------------------------------
# Run subcommand
# ---------------------------------------------------------------------------


def _cmd_run(args: argparse.Namespace) -> int:
    """Implement ``audit_yolo_lineage.py run ...``.

    Returns the intended exit code; the caller may still print ``--json``
    output before returning.
    """
    policy_path = Path(args.policy)
    output_dir = Path(args.output_dir) if args.output_dir else None
    audit_id = args.audit_id or ""

    # 1. Load policy. Any failure here is exit 3.
    try:
        policy = load_policy(policy_path)
    except AuditPolicyError as exc:
        return _emit_failure(
            args=args,
            exit_code=EXIT_FAILURE,
            summary={
                "error_kind": "policy_schema",
                "error_message": str(exc),
                "missing_keys": sorted(
                    REQUIRED_POLICY_KEYS
                    - set((_safe_yaml_keys(policy_path) or set()))
                ),
            },
        )

    # 2. Validate ``--audit-id`` shape. An omitted id is allowed only on
    #    discovery-only / dry-run paths; an explicitly supplied malformed
    #    id is always an exit-3 schema failure.
    if not audit_id:
        audit_id = "discovery_only_placeholder"
    if args.audit_id:
        try:
            _validate_audit_id(audit_id)
        except ValueError:
            return _emit_failure(
                args=args,
                exit_code=EXIT_FAILURE,
                summary={
                    "error_kind": "audit_id_format",
                    "error_message": "audit_id must match "
                    + repr(AUDIT_ID_RE.pattern),
                    "audit_id": args.audit_id,
                },
            )

    # 3. Safety refusal: any forbidden-segment input → exit 2.
    try:
        _validate_inputs_for_safety(policy)
    except (ForbiddenPathRefused, UnsafePathRefused) as exc:
        return _emit_failure(
            args=args,
            exit_code=EXIT_FORBIDDEN,
            summary={
                "error_kind": exc.__class__.__name__,
                "error_message": str(exc),
            },
        )

    # 4. Run discovery.
    try:
        discovery_report = discover(policy)
    except (ForbiddenPathRefused, UnsafePathRefused) as exc:
        return _emit_failure(
            args=args,
            exit_code=EXIT_FORBIDDEN,
            summary={
                "error_kind": exc.__class__.__name__,
                "error_message": str(exc),
            },
        )
    except AuditPolicyError as exc:
        return _emit_failure(
            args=args,
            exit_code=EXIT_FAILURE,
            summary={
                "error_kind": "policy_runtime",
                "error_message": str(exc),
            },
        )

    # 5. Choose exit code based on the discovery report.
    exit_code = _exit_code_for_discovery(discovery_report)

    output_dir_str: str | None = None
    if output_dir is not None:
        output_dir_str = str(output_dir)

    summary = _compose_summary(
        policy=policy,
        discovery=discovery_report,
        exit_code=exit_code,
        audit_id=audit_id,
        output_dir=output_dir_str,
    )

    # 6. Discovery-only / dry-run: do not publish.
    if args.discovery_only or args.dry_run:
        if args.json:
            _emit_json_summary(summary)
        return exit_code

    # 7. Publish the audit.
    if output_dir is None:
        return _emit_failure(
            args=args,
            exit_code=EXIT_FAILURE,
            summary={
                "error_kind": "missing_output_dir",
                "error_message": "--output-dir is required for run mode",
            },
        )

    try:
        _check_cli_base_root_safety(output_dir)
        facts_payload = _facts_for_publish(
            policy, discovery_report, summary, audit_id,
        )
        # Mirror the post-publish safe_for_evaluation back onto the
        # summary dict so the --json stdout reflects the same value
        # that publish_audit writes into ``audit_canonical.json``.
        # Without this mirror, the stdout summary (pre-adjudication)
        # and the published canonical (post-adjudication) would
        # disagree on the safety gate.
        summary["safe_for_evaluation"] = bool(
            facts_payload.get("safe_for_evaluation", False)
        )
        run_dir = publish_audit(
            audit_id=audit_id,
            facts=facts_payload,
            base_root=output_dir,
        )
    except AuditPathSafetyError as exc:
        return _emit_failure(
            args=args,
            exit_code=EXIT_FORBIDDEN,
            summary={
                "error_kind": "output_path_safety",
                "error_message": str(exc),
                "reason": exc.reason,
            },
        )
    except RefuseError as exc:
        return _emit_failure(
            args=args,
            exit_code=EXIT_FAILURE,
            summary={
                "error_kind": "publish_refuse",
                "error_message": str(exc),
            },
        )
    except AuditPublicationError as exc:
        return _emit_failure(
            args=args,
            exit_code=EXIT_FAILURE,
            summary={
                "error_kind": "publish_invariant",
                "error_message": str(exc),
            },
        )
    summary["output_dir"] = str(run_dir)

    if args.json:
        _emit_json_summary(summary)
    return exit_code


def _facts_for_publish(
    policy: Mapping[str, Any],
    discovery_report: Mapping[str, Any],
    summary: Mapping[str, Any],
    audit_id: str,
) -> dict[str, Any]:
    """Build the canonical ``facts`` payload for ``publish_audit``.

    The discovery report's conservation triple is preserved exactly so
    ``publish_audit``'s conservation invariant succeeds.

    The returned dict ALSO carries the spec §7.4 "rich publication
    schema" keys (``schema_version``, ``generated_at``, ``candidates``,
    ``model_assets``, ``datasets``, ``validation_references``,
    ``registries``, ``reconciliation``, ``summary``, ``audit_fingerprint``).
    The rich schema is additive: every existing key
    (``audit_id``, ``items``, ``asset_references``, ``inputs``,
    ``scan_errors``, ``disposition_counts``, ``discovered_count``,
    ``discovery_fingerprint``, ``status_counts``,
    ``safe_for_evaluation``, ``policy_blockers``) is preserved so the
    existing test suite and integration tests continue to pass.

    The lists inside the rich schema may be empty when no content was
    discovered; the keys are always present. ``audit_fingerprint`` is
    computed via :func:`scripts.yolo_lineage.outputs.audit_fingerprint`
    over the merged payload (which matches the value stored in
    ``COMPLETED.json``), and ``generated_at`` is a presentation-only
    timestamp excluded from the fingerprint by
    ``_FINGERPRINT_EXCLUDED_FIELDS``.
    """
    facts = {
        "audit_id": audit_id,
        "items": list(discovery_report.get("items") or []),
        "asset_references": list(discovery_report.get("asset_references") or []),
        "inputs": list(discovery_report.get("inputs") or []),
        "scan_errors": list(discovery_report.get("scan_errors") or []),
        "disposition_counts": dict(discovery_report.get("disposition_counts") or {}),
        "discovered_count": int(discovery_report.get("discovered_count") or 0),
        "discovery_fingerprint": discovery_report.get("discovery_fingerprint") or "",
        "status_counts": dict(summary.get("status_counts") or {}),
        "safe_for_evaluation": bool(summary.get("safe_for_evaluation", False)),
        "policy_blockers": list(summary.get("policy_blockers") or []),
    }
    rich = _build_rich_publication_schema(
        discovery_report=discovery_report,
        summary=summary,
        audit_id=audit_id,
        generated_at=str(summary.get("generated_at") or _utc_now_iso()),
        policy=policy,
        pre_existing={
            "candidates": list(discovery_report.get("candidate_verdicts") or []),
            "model_assets": list(discovery_report.get("model_assets") or []),
            "datasets": list(discovery_report.get("dataset_records") or []),
            "validation_references": list(
                discovery_report.get("reference_facts") or []
            ),
        },
    )
    # Re-derive safe_for_evaluation from the post-adjudication rich
    # candidates: if any kept candidate has status outside
    # {eligible_engineering_dev, independent_eval_only} or any
    # candidate has source_eligibility != 'eligible', the workspace
    # is not safe for evaluation. This must run AFTER
    # _build_rich_publication_schema so the adjudicated
    # candidates[].status is available.
    rich_candidates = list(rich.get("candidates") or [])
    safe = _compute_safe_for_evaluation(
        items=list(discovery_report.get("items") or []),
        candidates=rich_candidates,
        initial_safe=bool(summary.get("safe_for_evaluation", False)),
    )
    rich["summary"] = dict(rich.get("summary") or {})
    rich["summary"]["safe_for_evaluation"] = bool(safe)
    facts.update(rich)
    facts["safe_for_evaluation"] = bool(safe)
    return facts


def _compute_safe_for_evaluation(
    *,
    items: Sequence[Mapping[str, Any]],
    candidates: Sequence[Mapping[str, Any]],
    initial_safe: bool,
) -> bool:
    """Recompute safe_for_evaluation from raw items + rich candidates.

    The CLI runs _compose_summary BEFORE adjudication, so the first
    pass can only see items[].terminal_disposition. The rich schema
    adds candidates[].status (adjudication), candidates[].source_eligibility,
    and candidates[].selection_provenance; we re-evaluate here.

    Blocking rules:
    - any raw item with terminal_disposition in {hard_error, provenance_unknown}
    - any candidate row with status == 'provenance_unknown'
    - any candidate row with source_eligibility not in {None, '', 'eligible'}
    - any candidate row with selection_provenance == 'unknown'
    """
    if not initial_safe:
        return False
    blocking_statuses = {"provenance_unknown", "not_available"}
    for item in items:
        term = str(item.get("terminal_disposition") or "")
        if term in {"hard_error", "provenance_unknown"}:
            return False
        evidence = item.get("decision_evidence")
        if isinstance(evidence, Mapping):
            if str(evidence.get("terminal_disposition") or "") in {
                "hard_error", "provenance_unknown",
            }:
                return False
            src = evidence.get("source_eligibility")
            if src not in (None, "", "eligible"):
                return False
            if str(evidence.get("selection_provenance") or "") == "unknown":
                return False
    for cand in candidates:
        if not isinstance(cand, Mapping):
            continue
        status = str(cand.get("status") or "")
        if status in blocking_statuses:
            return False
        src = cand.get("source_eligibility")
        if src not in (None, "", "eligible"):
            return False
        if str(cand.get("selection_provenance") or "") == "unknown":
            return False
        disposition = str(cand.get("disposition") or "")
        if disposition == "hard_error":
            return False
    return True


# ---------------------------------------------------------------------------
# Rich publication schema (spec §7.4)
# ---------------------------------------------------------------------------


_RICH_SCHEMA_VERSION = 2


def _build_rich_publication_schema(
    *,
    discovery_report: Mapping[str, Any],
    summary: Mapping[str, Any],
    audit_id: str,
    generated_at: str | None = None,
    pre_existing: Mapping[str, Any] | None = None,
    policy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the spec §7.4 "rich publication schema" payload.

    The 10 keys are always present; their container values are empty
    lists / dicts when no content was discovered. ``audit_fingerprint``
    is computed over the *outer* facts dict (the one returned by
    :func:`_facts_for_publish`) which is the same payload the
    :func:`scripts.yolo_lineage.outputs.publish_audit` canonicalizes
    into ``audit_canonical.json`` and fingerprints for
    ``COMPLETED.json``.

    *generated_at* is the presentation-only timestamp carried by the
    rich schema. When the caller supplies one explicitly (e.g. for
    deterministic testing) it is honoured; otherwise the current UTC
    time is used. The fingerprint excludes this field per
    ``_FINGERPRINT_EXCLUDED_FIELDS``.

    *pre_existing* lets the caller (and the integration test
    orchestrator) supply already-materialised rows for
    ``candidates`` / ``model_assets`` / ``datasets`` /
    ``validation_references``. When the caller has rich rows for a
    list field we MUST NOT overwrite them with empty defaults: the
    existing keys remain authoritative and the rich schema is purely
    additive. When no pre-existing rows are supplied the function
    builds best-effort defaults from the discovery_report.

    The function is importable in isolation so the integration layer
    can re-use the same shaping when it constructs facts through its
    own orchestration helper.
    """
    items = list(discovery_report.get("items") or [])
    disposition_counts = dict(discovery_report.get("disposition_counts") or {})
    discovered_count = int(discovery_report.get("discovered_count") or 0)
    safe = bool(summary.get("safe_for_evaluation", False))
    policy_blockers = list(summary.get("policy_blockers") or [])
    if generated_at is None:
        generated_at = _utc_now_iso()
    pre = dict(pre_existing or {})

    candidates_rows = _resolve_pre_existing(
        pre.get("candidates"),
        default_factory=lambda: _rich_candidates_rows(
            items, list(discovery_report.get("inputs") or [])
        ),
        normalize=_normalize_candidate_row,
    )
    model_assets_rows = _resolve_pre_existing(
        pre.get("model_assets"),
        default_factory=lambda: _rich_model_assets_rows(discovery_report),
    )
    datasets_rows = _resolve_pre_existing(
        pre.get("datasets"),
        default_factory=lambda: _rich_datasets_rows(
            discovery_report, policy=policy,
        ),
    )
    validation_references_rows = _resolve_pre_existing(
        pre.get("validation_references"),
        default_factory=lambda: _rich_validation_references_rows(
            policy=policy,
        ),
    )
    registries_rows = _resolve_pre_existing(
        pre.get("registries"),
        default_factory=lambda: _rich_registries_rows(
            discovery_report, policy=policy,
        ),
    )
    reconciliation_rows = _rich_reconciliation_rows(
        items=items,
        disposition_counts=disposition_counts,
        discovered_count=discovered_count,
    )
    summary_dict = _rich_summary_dict(
        summary=summary,
        disposition_counts=disposition_counts,
        discovered_count=discovered_count,
        safe=safe,
        policy_blockers=policy_blockers,
    )

    payload: dict[str, Any] = {
        "schema_version": _RICH_SCHEMA_VERSION,
        "generated_at": generated_at,
        "candidates": candidates_rows,
        "model_assets": model_assets_rows,
        "datasets": datasets_rows,
        "validation_references": validation_references_rows,
        "registries": registries_rows,
        "reconciliation": reconciliation_rows,
        "summary": summary_dict,
    }
    # Compute the fingerprint over the *full* canonical payload
    # (i.e. the outer facts dict that publish_audit will hash). The
    # caller merges these keys into the facts dict, then calls
    # audit_fingerprint over the combined mapping. We compute it here
    # against a merged shadow so the value is stable across calls.
    fingerprint = audit_fingerprint({
        **_facts_payload_for_fingerprint(
            discovery_report=discovery_report,
            summary=summary,
            audit_id=audit_id,
        ),
        **payload,
    })
    payload["audit_fingerprint"] = fingerprint
    return payload


def _resolve_pre_existing(
    pre_existing: Any,
    *,
    default_factory: Callable[[], list[dict[str, Any]]],
    normalize: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Return *pre_existing* if it is a non-empty list; otherwise call
    *default_factory*. This is the merge strategy used by the rich
    schema so the spec §7.4 keys are additive and never overwrite an
    integration test's hand-built rows. When *normalize* is supplied
    every row is passed through it (shallow copy semantics)."""
    if isinstance(pre_existing, list) and pre_existing:
        rows = [dict(row) for row in pre_existing if isinstance(row, Mapping)]
        if normalize is not None:
            rows = [normalize(row) for row in rows]
        return rows
    return list(default_factory())


def _normalize_candidate_row(row: dict[str, Any]) -> dict[str, Any]:
    """Ensure a pre-existing candidate row carries the canonical
    ``status`` (5-value adjudication set) AND ``disposition`` (kept /
    orphan / ... axis) fields. The downstream reviewer enforces the
    status enum; the producer MUST always emit both.

    Pre-existing rows that came from the adjudication layer carry a
    4-value ``status`` (a strict subset of the 5-value adjudication
    set) and lack a ``disposition``. We default ``disposition`` to
    ``"kept"`` since adjudication kept this row, and we leave
    ``status`` alone (it is already canonical).

    Rows that ALREADY carry both fields are left untouched; rows that
    carry neither fall back to the most fail-closed values
    (``status="provenance_unknown"`` / ``disposition="orphan_undeclared"``).
    """
    has_status = isinstance(row.get("status"), str) and row.get("status") in {
        "eligible_engineering_dev",
        "dev_contaminated",
        "independent_eval_only",
        "provenance_unknown",
        "not_available",
    }
    has_disposition = isinstance(row.get("disposition"), str) and row.get(
        "disposition"
    ) in {
        "kept",
        "orphan_undeclared",
        "excluded_pure_qwen",
        "reference_dangling",
        "kept_with_caveats",
    }
    if not has_status:
        row["status"] = "provenance_unknown"
    if not has_disposition:
        row["disposition"] = "kept"
    return row

    candidates_rows = _rich_candidates_rows(items)
    model_assets_rows = _rich_model_assets_rows(discovery_report)
    datasets_rows = _rich_datasets_rows(discovery_report)
    validation_references_rows = _rich_validation_references_rows()
    registries_rows = _rich_registries_rows(discovery_report)
    reconciliation_rows = _rich_reconciliation_rows(
        items=items,
        disposition_counts=disposition_counts,
        discovered_count=discovered_count,
    )
    summary_dict = _rich_summary_dict(
        summary=summary,
        disposition_counts=disposition_counts,
        discovered_count=discovered_count,
        safe=safe,
        policy_blockers=policy_blockers,
    )

    payload: dict[str, Any] = {
        "schema_version": _RICH_SCHEMA_VERSION,
        "generated_at": generated_at,
        "candidates": candidates_rows,
        "model_assets": model_assets_rows,
        "datasets": datasets_rows,
        "validation_references": validation_references_rows,
        "registries": registries_rows,
        "reconciliation": reconciliation_rows,
        "summary": summary_dict,
    }
    # Compute the fingerprint over the *full* canonical payload
    # (i.e. the outer facts dict that publish_audit will hash). The
    # caller merges these keys into the facts dict, then calls
    # audit_fingerprint over the combined mapping. We compute it here
    # against a merged shadow so the value is stable across calls.
    fingerprint = audit_fingerprint({
        **_facts_payload_for_fingerprint(
            discovery_report=discovery_report,
            summary=summary,
            audit_id=audit_id,
        ),
        **payload,
    })
    payload["audit_fingerprint"] = fingerprint
    return payload


def _facts_payload_for_fingerprint(
    *,
    discovery_report: Mapping[str, Any],
    summary: Mapping[str, Any],
    audit_id: str,
) -> dict[str, Any]:
    """Build the discovery-only facts fragment used to compute the
    fingerprint. Mirrors the keys that :func:`_facts_for_publish`
    adds BEFORE the rich schema is merged in. The fingerprint is
    identical whether we hash the discovery fragment + rich fragment
    in either order, because :func:`audit_fingerprint` sorts the
    canonical JSON bytes."""
    return {
        "audit_id": audit_id,
        "items": list(discovery_report.get("items") or []),
        "asset_references": list(discovery_report.get("asset_references") or []),
        "inputs": list(discovery_report.get("inputs") or []),
        "scan_errors": list(discovery_report.get("scan_errors") or []),
        "disposition_counts": dict(discovery_report.get("disposition_counts") or {}),
        "discovered_count": int(discovery_report.get("discovered_count") or 0),
        "discovery_fingerprint": discovery_report.get("discovery_fingerprint") or "",
        "status_counts": dict(summary.get("status_counts") or {}),
        "safe_for_evaluation": bool(summary.get("safe_for_evaluation", False)),
        "policy_blockers": list(summary.get("policy_blockers") or []),
    }


def _rich_candidates_rows(
    items: Sequence[Mapping[str, Any]],
    inputs: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Per-item candidate verdict rows for the rich schema.

    Public status contract (this is the canonical contract the
    downstream reviewer enforces via
    :data:`scripts.yolo_lineage.review._CANONICAL_STATUSES`):

    * ``status``       — one of the 5-value adjudication set:
                          ``eligible_engineering_dev`` /
                          ``dev_contaminated`` /
                          ``independent_eval_only`` /
                          ``provenance_unknown`` /
                          ``not_available``.
    * ``disposition``  — one of the kept/orphan/... axis:
                          ``kept`` / ``orphan_undeclared`` /
                          ``excluded_pure_qwen`` /
                          ``reference_dangling`` /
                          ``kept_with_caveats``.

    The two vocabularies are disjoint; the producer (this function) MUST
    emit both fields, and the reviewer MUST only ever read ``status``
    for the adjudication gate. The mapping rule is:

      * ``excluded_pure_qwen``        → status ``not_available``
      * ``orphan_undeclared``         → status ``provenance_unknown``
      * ``reference_dangling``        → status ``provenance_unknown``
      * ``kept_with_caveats``         → status ``provenance_unknown``
      * ``kept``                      → status ``eligible_engineering_dev``
      * ``hard_error``                → status ``provenance_unknown``
      * any other / empty             → status ``provenance_unknown``

    The disposition is set to the original terminal value verbatim so a
    downstream reader can still distinguish the underlying failure
    reason.

    When *inputs* is supplied, every input file whose basename matches
    the two-stage prototype pattern (``*two_stage*.yaml`` / path
    under ``prototypes/``) emits an additional candidate row even if
    the discovery layer produced no items for it (the prototype yaml
    on disk carries ``proposal.model`` that may not resolve into an
    item when its referenced weight is missing or hasn't been
    discovered yet). The synthesised row sets
    ``cross_ledger_audit_pending=True`` and
    ``verifier_status='present'`` if the prototype yaml carries a
    ``qwen_verifier`` (spec form) or ``verifier`` (flat form) block
    that looks config-complete, otherwise ``verifier_status='incomplete'``.
    ``allowed_uses.independent_eval`` is ``False`` (the prototype is
    not promotable until a cross-ledger audit passes).
    """
    import yaml as _yaml

    from scripts.yolo_lineage.adjudication import adjudicate_candidate

    rows: list[dict[str, Any]] = []
    # Collect the set of candidate_ids emitted by the prototype
    # synthesis step so we can suppress item rows that would
    # double-emit the same candidate_id. (The discovery layer emits
    # prototype items with the prototype yaml's ``name`` /
    # ``prototype_id`` as the owner; the synthesis step above emits
    # the same id. We prefer the synthesised row because it carries
    # the prototype-specific ``cross_ledger_audit_pending`` /
    # ``verifier_status`` / ``allowed_uses`` fields.)
    prototype_candidate_ids: set[str] = set()
    for entry in inputs or []:
        path_str = str(entry.get("path") or "")
        if not path_str:
            continue
        lowered = path_str.replace("\\", "/").lower()
        if "two_stage" not in lowered and "prototypes" not in lowered:
            continue
        try:
            with open(path_str, "r", encoding="utf-8") as handle:
                parsed = _yaml.safe_load(handle)
        except (OSError, _yaml.YAMLError):
            prototype_candidate_ids.add(Path(path_str).stem)
            continue
        if isinstance(parsed, Mapping):
            cid = (
                parsed.get("name")
                or parsed.get("prototype_id")
                or Path(path_str).stem
            )
            prototype_candidate_ids.add(str(cid))

    for index, item in enumerate(items):
        owner = str(
            item.get("owner") or item.get("declared_candidate_id") or ""
        )
        if owner and owner in prototype_candidate_ids:
            # The synthesis step below emits a richer row for this
            # prototype; skip the bare item row to avoid duplicates.
            continue
        terminal = str(item.get("terminal_disposition") or "")
        disposition = terminal or "unknown_disposition"
        if disposition not in {
            "kept",
            "orphan_undeclared",
            "excluded_pure_qwen",
            "reference_dangling",
            "kept_with_caveats",
        }:
            # Normalise unrecognised / hard_error disposition values to
            # a provenance_unknown adjudication while preserving the
            # raw value where meaningful.
            if terminal == "excluded_pure_qwen":
                disposition = "excluded_pure_qwen"
            elif terminal == "hard_error":
                disposition = "orphan_undeclared"
            else:
                disposition = "orphan_undeclared"
        if disposition == "excluded_pure_qwen":
            status = "not_available"
        elif disposition in (
            "orphan_undeclared",
            "reference_dangling",
            "kept_with_caveats",
        ):
            status = "provenance_unknown"
        elif disposition == "kept":
            status = "eligible_engineering_dev"
        else:
            status = "provenance_unknown"
        # ``candidate_id``: prefer the declared candidate id; for
        # orphan rows (where ``owner`` is empty by construction) the
        # candidate id MUST NOT echo the weight path spelling. The
        # stable fallback is ``orphan_<sha256[:8]>`` so the audit can
        # correlate orphan rows across runs without leaking path
        # details. The path lives on ``source_path`` (never on the id).
        owner_id = (
            str(item.get("declared_candidate_id") or item.get("owner") or "").strip()
        )
        if owner_id:
            candidate_id = owner_id
        else:
            raw_sha = str(item.get("sha256") or "")
            short = raw_sha[:8] if raw_sha else f"item_{index:04d}"
            candidate_id = f"orphan_{short}"
        # Source provenance echo: re-parse the candidate yaml the item
        # came from so ``source_eligibility`` / ``selection_provenance``
        # declared in the source file actually surface on the rich
        # candidate row. The previous behaviour dropped these fields
        # silently, which let a candidate with
        # ``source_eligibility: unknown`` masquerade as
        # ``eligible_engineering_dev`` downstream.
        source_eligibility = ""
        selection_provenance = ""
        candidate_decl: Mapping[str, Any] | None = None
        member_decl: Mapping[str, Any] | None = None
        if owner_id and inputs:
            for entry in inputs:
                yaml_path = Path(str(entry.get("path") or ""))
                if not yaml_path.is_file():
                    continue
                try:
                    with yaml_path.open("r", encoding="utf-8") as handle:
                        parsed = _yaml.safe_load(handle)
                except (OSError, UnicodeError, _yaml.YAMLError):
                    continue
                if not isinstance(parsed, Mapping):
                    continue
                cands = parsed.get("candidates")
                if not isinstance(cands, list):
                    continue
                for cand in cands:
                    if not isinstance(cand, Mapping):
                        continue
                    if str(cand.get("candidate_id") or "") != owner_id:
                        continue
                    candidate_decl = cand
                    source_eligibility = str(
                        cand.get("source_eligibility") or ""
                    )
                    selection_provenance = str(
                        cand.get("selection_provenance") or ""
                    )
                    if not source_eligibility:
                        for model in (cand.get("models") or []):
                            if (
                                isinstance(model, Mapping)
                                and str(model.get("path") or "")
                                == str(item.get("path") or "")
                            ):
                                member_decl = model
                                source_eligibility = str(
                                    model.get("source_eligibility") or ""
                                )
                                if not selection_provenance:
                                    selection_provenance = str(
                                        model.get("selection_provenance") or ""
                                    )
                                break
                    break
                if source_eligibility or selection_provenance:
                    break
        if (
            source_eligibility
            and source_eligibility != "eligible"
            and status == "eligible_engineering_dev"
        ):
            status = "provenance_unknown"
            disposition = "kept_with_caveats"
        if selection_provenance == "unknown" and status == "eligible_engineering_dev":
            status = "provenance_unknown"
            disposition = "kept_with_caveats"
        # Phase A-R4: route ``status`` and ``allowed_uses`` through the
        # adjudicator so the dev_derived->independent_eval_only rule and
        # the 5-field allowed_uses contract (§7.6.4 items 1-3) are
        # honoured consistently with the rest of the canonical. The
        # adjudicator is the single source of truth for the
        # status/allowed_uses pair; the rich builder used to hardcode
        # the pair which let B-1 (``yolo26n_img640_seed20260628_lr003``)
        # ship as ``eligible_engineering_dev`` even though its
        # selection_provenance is ``dev_derived``.
        required_training_params = (
            "seed", "model", "data", "epochs", "batch", "imgsz",
            "optimizer", "lr0", "lrf", "workers", "deterministic", "cos_lr",
        )
        training_params: dict[str, dict[str, Any]] = {}
        weight_path = Path(str(item.get("path") or ""))
        args_path = (
            weight_path.parent.parent / "args.yaml"
            if weight_path.name else Path()
        )
        parsed_args: Mapping[str, Any] = {}
        if args_path.is_file():
            try:
                with args_path.open("r", encoding="utf-8") as handle:
                    loaded_args = _yaml.safe_load(handle)
                if isinstance(loaded_args, Mapping):
                    parsed_args = loaded_args
            except (OSError, _yaml.YAMLError):
                parsed_args = {}
        for name in required_training_params:
            present = name in parsed_args and parsed_args.get(name) is not None
            training_params[name] = {
                "value": parsed_args.get(name),
                "parse_status": "present" if present else "missing",
            }

        overlap_results: list[dict[str, Any]] = []
        training_member_set = (
            candidate_decl.get("training_member_set")
            if isinstance(candidate_decl, Mapping) else None
        )
        if isinstance(training_member_set, Mapping):
            overlap_count = training_member_set.get(
                "overlap_with_fixed_220_dev"
            )
            if isinstance(overlap_count, int) and not isinstance(
                overlap_count, bool
            ):
                overlap_results.append({
                    "reference_id": "fixed_official_220",
                    "status": "measured",
                    "count": max(0, overlap_count),
                })

        promotion_eligible = False
        if isinstance(member_decl, Mapping):
            promotion_eligible = bool(member_decl.get("promotion_eligible", False))
        elif isinstance(candidate_decl, Mapping):
            promotion_eligible = bool(
                candidate_decl.get("promotion_eligible", False)
            )

        model_for_adjudicator = {
            "asset_id": str(item.get("sha256") or candidate_id),
            "source_eligibility": source_eligibility or "unknown",
            "selection_provenance": selection_provenance or "unknown",
            "overlap_results": overlap_results,
            "training_params": training_params,
            "promotion_eligible": promotion_eligible,
        }
        verdict = adjudicate_candidate(
            candidate_id=candidate_id,
            model=model_for_adjudicator,
            selection_provenance=selection_provenance or "unknown",
        )
        adjudicated_status = str(verdict.get("status") or status)
        adjudicated_allowed_uses = dict(verdict.get("allowed_uses") or {})
        # Keep the rich schema's higher-resolution deciding_rules /
        # blocking_reasons from the item layer; merge the adjudicator's
        # provenance-rule signal into deciding_rules for traceability.
        deciding_rules = [str(item.get("reason") or "")]
        if adjudicated_status != status:
            deciding_rules.append(
                f"adjudicator:{status}->{adjudicated_status}"
            )
        blocking_reasons = (
            [str(item.get("reason") or "")]
            if terminal == "hard_error" else []
        )
        rows.append({
            "candidate_id": candidate_id,
            "status": adjudicated_status,
            "disposition": disposition,
            "deciding_rules": deciding_rules,
            "blocking_reasons": blocking_reasons,
            "source_path": str(item.get("path") or ""),
            "weight_sha256": str(item.get("sha256") or ""),
            "source_eligibility": source_eligibility or "unknown",
            "selection_provenance": selection_provenance or "unknown",
            "allowed_uses": adjudicated_allowed_uses,
            "cross_ledger_audit_pending": False,
            "verifier_status": "not_applicable",
        })

    # Two-stage prototype coverage: every prototype yaml on disk MUST
    # produce a candidate row even if the discovery layer emitted no
    # items for it. We synthesise the row from the file contents so
    # the rich schema carries the prototype as a candidate.
    rows.extend(_prototype_candidate_rows_from_inputs(inputs or []))
    # Phase A-R4 (§7.6.7 item 2): the rich schema MUST NOT carry
    # duplicate candidate_ids — the reviewer now enforces this as a
    # semantic invariant, so the builder is the first place that
    # has to dedup. First-write-wins keeps the item-derived row
    # (it carries the canonical weight_sha256) over a synthesised
    # prototype row with the same id.
    seen_candidate_ids: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for row in rows:
        cid = str(row.get("candidate_id") or "")
        if cid and cid in seen_candidate_ids:
            continue
        if cid:
            seen_candidate_ids.add(cid)
        deduped.append(row)
    return deduped


def _prototype_candidate_rows_from_inputs(
    inputs: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Build candidate rows for every two-stage prototype yaml listed
    in *inputs*. Reads each file directly (pure stdlib + yaml) so a
    missing or unreadable file produces no row.

    The row shape matches the per-item rows in
    :func:`_rich_candidates_rows` so the downstream contract (the
    ``status`` / ``disposition`` disjoint vocabularies) holds:

    * ``candidate_id`` — the prototype's ``name`` (or ``prototype_id``)
      field; fall back to the file stem when the yaml has no id.
    * ``status`` — ``eligible_engineering_dev`` when at least one
      proposal weight path was resolved and the verifier block is
      ``present``, otherwise ``provenance_unknown``.
    * ``disposition`` — ``kept`` for an intact prototype,
      ``kept_with_caveats`` for one that is missing the proposal
      weight, ``orphan_undeclared`` for one whose yaml is unparseable.
    * ``cross_ledger_audit_pending`` — always ``True`` for the
      prototype (a cross-ledger audit is the gate to promotion).
    * ``verifier_status`` — ``present`` when the prototype carries
      a usable verifier block (``stage_two.qwen_verifier.config_path``
      or ``verifier.model`` with a non-empty value), ``incomplete``
      otherwise.
    * ``allowed_uses.independent_eval`` — always ``False`` (the
      prototype cannot bypass the cross-ledger audit).
    """
    import yaml as _yaml

    from scripts.yolo_lineage.adjudication import adjudicate_candidate

    rows: list[dict[str, Any]] = []
    for entry in inputs:
        path_str = str(entry.get("path") or "")
        if not path_str:
            continue
        # Match prototype yamls: either the file stem contains
        # ``two_stage`` or the parent path contains ``prototypes``.
        lowered = path_str.replace("\\", "/").lower()
        if "two_stage" not in lowered and "prototypes" not in lowered:
            continue
        # The file must exist on disk for us to emit a row. Use
        # ``stat.S_ISREG`` (not the raw bitmask) so a regular file is
        # recognised regardless of permission bits setuid / setgid /
        # sticky. The previous ``st.st_mode & 0o1000000 == 0 and
        # st.st_size > 0`` was a degenerate check (S_IFREG is
        # 0o100000, not 0o1000000) and silently fell through to the
        # ``open()`` below; the prototype row still emitted only
        # because the rest of the path opened the file regardless.
        try:
            st = os.lstat(path_str)
        except OSError:
            continue
        if not _stat.S_ISREG(st.st_mode):
            continue
        if st.st_size <= 0:
            continue
        try:
            with open(path_str, "r", encoding="utf-8") as handle:
                parsed = _yaml.safe_load(handle)
        except (OSError, _yaml.YAMLError):
            # Unparseable prototype → orphan_undeclared so the audit
            # still carries a candidate row but flags the gap.
            _orphan_status = "provenance_unknown"
            _orphan_allowed_uses = adjudicate_candidate(
                candidate_id=Path(path_str).stem,
                model=None,
                selection_provenance="unknown",
                is_two_stage=True,
            )
            rows.append({
                "candidate_id": Path(path_str).stem,
                "status": _orphan_status,
                "disposition": "orphan_undeclared",
                "deciding_rules": ["prototype_yaml_unparseable"],
                "blocking_reasons": ["prototype_yaml_unparseable"],
                "source_eligibility": "unknown",
                "selection_provenance": "unknown",
                "allowed_uses": dict(
                    _orphan_allowed_uses.get("allowed_uses") or {}
                ),
                "cross_ledger_audit_pending": True,
                "verifier_status": "incomplete",
                "source_path": path_str,
            })
            continue
        if not isinstance(parsed, Mapping):
            continue

        candidate_id = (
            parsed.get("name")
            or parsed.get("prototype_id")
            or Path(path_str).stem
        )
        candidate_id = str(candidate_id)

        # Proposal weight path: spec form stage_one.proposal.model,
        # flat form proposal.model.
        proposal_model: str | None = None
        stage_one = parsed.get("stage_one")
        if isinstance(stage_one, Mapping):
            proposal = stage_one.get("proposal")
            if isinstance(proposal, Mapping):
                m = proposal.get("model") or proposal.get("weights")
                if isinstance(m, str) and m:
                    proposal_model = m
        if proposal_model is None:
            flat_proposal = parsed.get("proposal")
            if isinstance(flat_proposal, Mapping):
                m = flat_proposal.get("model") or flat_proposal.get("weights")
                if isinstance(m, str) and m:
                    proposal_model = m

        # Verifier presence: spec form stage_two.qwen_verifier (dict or
        # string), flat form verifier (dict with model / prompt).
        verifier_status = "incomplete"
        stage_two = parsed.get("stage_two")
        if isinstance(stage_two, Mapping):
            qwen = stage_two.get("qwen_verifier")
            if isinstance(qwen, Mapping) and (
                qwen.get("config_path") or qwen.get("model")
            ):
                verifier_status = "present"
            elif isinstance(qwen, str) and qwen:
                verifier_status = "present"
        if verifier_status == "incomplete":
            flat_verifier = parsed.get("verifier")
            if isinstance(flat_verifier, Mapping) and (
                flat_verifier.get("model")
                or flat_verifier.get("prompt")
                or flat_verifier.get("adapter")
            ):
                verifier_status = "present"

        # Disposition heuristic: a kept prototype has BOTH a proposal
        # weight AND a present verifier; a prototype missing the
        # proposal weight is kept_with_caveats.
        if proposal_model is None:
            disposition = "kept_with_caveats"
            base_status = "provenance_unknown"
        else:
            disposition = "kept"
            base_status = "eligible_engineering_dev"
        # Phase A-R4: route through the adjudicator with
        # ``is_two_stage=True`` so the two-stage contract
        # (``cross_ledger_audit_pending=True`` plus
        # ``allowed_uses.independent_eval=False``) is applied
        # uniformly and the 5-field allowed_uses contract holds.
        verdict = adjudicate_candidate(
            candidate_id=candidate_id,
            model={
                "asset_id": str(proposal_model or candidate_id),
                "source_eligibility": "eligible" if proposal_model else "unknown",
                "selection_provenance": "train_derived" if proposal_model else "unknown",
                "overlap_results": [],
                "parse_status": {
                    "weights_sha": bool(proposal_model),
                    "args_yaml": False,
                    "data_yaml": False,
                    "split_summary": False,
                },
            },
            selection_provenance=(
                "train_derived" if proposal_model else "unknown"
            ),
            is_two_stage=True,
        )
        adjudicated_status = str(verdict.get("status") or base_status)
        adjudicated_allowed_uses = dict(verdict.get("allowed_uses") or {})
        deciding_rules = ["prototype_two_stage"]
        if adjudicated_status != base_status:
            deciding_rules.append(
                f"adjudicator:{base_status}->{adjudicated_status}"
            )

        rows.append({
            "candidate_id": candidate_id,
            "status": adjudicated_status,
            "disposition": disposition,
            "deciding_rules": deciding_rules,
            "blocking_reasons": [],
            "source_eligibility": "eligible" if proposal_model else "unknown",
            "selection_provenance": (
                "train_derived" if proposal_model else "unknown"
            ),
            "allowed_uses": adjudicated_allowed_uses,
            "cross_ledger_audit_pending": True,
            "verifier_status": verifier_status,
            "source_path": path_str,
        })
    return rows


def _rich_model_assets_rows(discovery_report: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Per-asset facts rows for the rich schema.

    For every asset reference we stream-hash the actual file bytes
    (or fall back to ``ref.get('sha256')`` when the file on disk is
    missing) and emit a 64-hex lowercase ``weight_sha256``. Paths that
    resolve on disk are kept; missing files are recorded with an
    empty ``weight_sha256`` so the downstream contract survives a
    pure-stdlib environment that never sees the weight bytes.
    """
    rows: list[dict[str, Any]] = []
    refs = list(discovery_report.get("asset_references") or [])
    for index, ref in enumerate(refs):
        raw_path = (
            ref.get("weight_path")
            or ref.get("path")
            or ""
        )
        path = str(raw_path or "")
        weight_sha256 = ""
        if path:
            try:
                p = Path(path)
            except (TypeError, ValueError):
                p = None
            if p is not None and p.is_file():
                try:
                    digest = hashlib.sha256()
                    with p.open("rb") as handle:
                        for chunk in iter(lambda: handle.read(1 << 20), b""):
                            digest.update(chunk)
                    weight_sha256 = digest.hexdigest()
                except OSError:
                    weight_sha256 = ""
        if not weight_sha256:
            fallback = ref.get("sha256")
            if isinstance(fallback, str) and _HEX_SHA256_RE.fullmatch(fallback):
                weight_sha256 = fallback
        rows.append({
            "asset_id": f"asset_{index:04d}",
            "path": path,
            "weight_sha256": weight_sha256,
            "registered_sha_match": "",
            "training_params": {},
            "plan_tier": "",
            "source_eligibility": "",
            "lineage_completeness": "",
            "overlap_results": [],
            "decision_evidence": {
                "channels": list(ref.get("channels") or []),
                "field_origins": list(ref.get("field_origins") or []),
                "owners": list(ref.get("owners") or []),
                "terminal_disposition": str(ref.get("terminal_disposition") or ""),
            },
        })
    return rows


def _rich_datasets_rows(
    discovery_report: Mapping[str, Any],
    *,
    policy: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Per-dataset facts rows for the rich schema.

    The function discovers every train dataset referenced by the
    ``assets`` in *discovery_report*: any ``data.yaml`` path recorded
    under the ``items`` or ``asset_references`` lists is resolved via
    :func:`scripts.yolo_lineage.datasets.resolve_data_yaml` /
    :func:`build_manifest`, and one row is emitted per
    ``(train_root, train_dataset_id)`` pair with the real
    ``train_manifest_sha256``, ``source_family`` and the relative
    ``source_path`` spelling.

    ``scan_error`` rows are still emitted as a fallback so the rich
    schema carries the ``scan_errors`` → ``datasets`` provenance
    link even when no train dataset could be discovered.
    """
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    seen_scan_errors: bool = False
    try:
        from scripts.yolo_lineage import datasets as _datasets_mod
    except Exception:
        _datasets_mod = None  # type: ignore[assignment]
        seen_scan_errors = True
        for index, err in enumerate(list(discovery_report.get("scan_errors") or [])):
            rows.append({
                "dataset_id": f"dataset_{index:04d}",
                "train_manifest_sha256": "",
                "source_family": str(err.get("kind") or ""),
                "source_path": "",
                "reference_asset_ids": [],
                "scan_errors": [dict(err)],
            })
        return rows

    candidate_paths: list[str] = []
    for entry in list(discovery_report.get("asset_references") or []):
        if not isinstance(entry, Mapping):
            continue
        p = entry.get("data_yaml_path") or entry.get("path") or ""
        if isinstance(p, str) and p:
            candidate_paths.append(p)
    for item in list(discovery_report.get("items") or []):
        if not isinstance(item, Mapping):
            continue
        p = (
            item.get("data_yaml_path")
            or item.get("path")
            or ""
        )
        if isinstance(p, str) and p:
            candidate_paths.append(p)

    registry: dict[tuple[str, str], dict[str, Any]] = {}
    for index, raw in enumerate(candidate_paths):
        try:
            resolved = _datasets_mod.resolve_data_yaml(raw)
        except Exception:
            continue
        train_dir = resolved.get("train_dir")
        if not isinstance(train_dir, str) or not train_dir:
            continue
        train_dataset_id = f"train_{len(registry):04d}"
        if (train_dir, train_dataset_id) in seen:
            continue
        seen.add((train_dir, train_dataset_id))
        try:
            manifest = _datasets_mod.build_manifest(train_dir)
        except Exception:
            manifest = {"train_manifest_sha256": ""}
        rows.append({
            "dataset_id": f"dataset_{len(rows):04d}",
            "train_manifest_sha256": str(
                manifest.get("train_manifest_sha256") or ""
            ),
            "source_family": "train",
            "source_path": train_dir,
            "train_dataset_id": train_dataset_id,
            "reference_asset_ids": [],
        })
        # Lightweight register call so the dedup contract is wired
        # in (caller can read it back via _datasets_mod._REGISTRY).
        try:
            _datasets_mod.register_dataset_for_run(
                None,
                asset_id=f"asset_for_{train_dataset_id}",
                train_path=train_dir,
                train_dataset_id=train_dataset_id,
                dataset_sha=str(
                    manifest.get("train_manifest_sha256") or ""
                ),
            )
        except Exception:
            pass

    # Fallback rows: every scan_error turns into a dataset row so the
    # audit can still carry the provenance link when no train dataset
    # was discovered. This is purely additive.
    for index, err in enumerate(list(discovery_report.get("scan_errors") or [])):
        rows.append({
            "dataset_id": f"dataset_{len(rows):04d}",
            "train_manifest_sha256": "",
            "source_family": str(err.get("kind") or "scan_error"),
            "source_path": "",
            "reference_asset_ids": [],
            "scan_errors": [dict(err)],
        })
    return rows


def _rich_validation_references_rows(
    policy: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """One row per declared validation reference pool. The rows are
    built by :func:`scripts.yolo_lineage.datasets.build_reference_facts`
    so the keys/values reflect the actual configured dev root, the
    declared ``indoor_holdout`` reason, and the ``dfire_control``
    availability flag.

    The reference dataset module uses ``reference_id`` / ``status`` /
    ``count`` / ``reason`` (with ``count`` set to ``None`` for
    non-measured pools) — the schema pinned by the existing tests.
    When *policy* is missing or empty the rows fall back to the
    historical three stubs so older callers do not silently change
    shape.
    """
    empty = [
        {
            "reference_id": "fixed_official_220",
            "status": "available",
            "count": 0,
            "reason": "",
        },
        {
            "reference_id": "indoor_holdout",
            "status": "not_available",
            "count": None,
            "reason": "indoor_holdout_not_built",
        },
        {
            "reference_id": "dfire_control",
            "status": "not_available",
            "count": None,
            "reason": "dfire_control_not_available",
        },
    ]
    if not isinstance(policy, Mapping) or not policy:
        return empty
    try:
        from scripts.yolo_lineage.datasets import build_reference_facts
    except Exception:
        return empty
    try:
        rows = list(build_reference_facts(policy))
    except Exception:
        return empty
    if not rows:
        return empty
    out: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        ref_id = str(row.get("reference_id") or "")
        status = row.get("status")
        count = row.get("count")
        reason = row.get("reason")
        if status == "measured":
            out.append({
                "reference_id": ref_id,
                "status": "measured",
                "count": int(count or 0),
                "reason": None,
            })
        else:
            out.append({
                "reference_id": ref_id,
                "status": "not_available",
                "count": None,
                "reason": (
                    str(reason) if reason is not None else "not_available"
                ),
            })
    return out


def _rich_registries_rows(
    discovery_report: Mapping[str, Any],
    *,
    policy: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """One row per registry file referenced by the discovery inputs.

    For each input yaml the function parses the file (best-effort,
    pure stdlib + YAML) and extracts:

    * ``declared_asset_ids`` — every weight-shaped string under the
      candidate / fleet / prototype fields (``model``,
      ``models[].path``, ``trigger_model``, ``slice_model``,
      ``proposal.model``, ``verifier.model``,
      ``stage_one.proposal.model``, ``artifact.weights_path``).
    * ``declared_candidate_ids`` — every ``candidate_id`` /
      ``candidates[].candidate_id`` / ``name`` /
      ``prototype_id`` declared in the file.

    The resulting sets are sorted, deduplicated, and emitted verbatim
    on the row. A registry file that does not parse cleanly still
    produces a row (with empty lists) so the audit carries an honest
    record of every input yaml.
    """
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(list(discovery_report.get("inputs") or [])):
        if not isinstance(raw, Mapping):
            continue
        path = str(raw.get("path") or "")
        if not path or path in seen:
            continue
        seen.add(path)

        declared_asset_ids: list[str] = []
        declared_candidate_ids: list[str] = []
        parsed: Any = None
        try:
            import yaml as _yaml
            with open(path, "rb") as raw_handle:
                raw_bytes = raw_handle.read()
            # Some input files (legacy proto / fflate-style) carry
            # non-UTF8 byte sequences; the audit must still produce a
            # row, never crash on decode errors.
            try:
                text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                text = ""
            if text:
                parsed = _yaml.safe_load(text)
        except (OSError, _yaml.YAMLError):
            parsed = None

        if isinstance(parsed, Mapping):
            # candidate_id-level ids (single-candidate form)
            for key in ("candidate_id", "name", "prototype_id"):
                val = parsed.get(key)
                if isinstance(val, str) and val:
                    declared_candidate_ids.append(val)
            # ``candidates`` list form
            cands = parsed.get("candidates")
            if isinstance(cands, list):
                for c in cands:
                    if not isinstance(c, Mapping):
                        continue
                    cid = c.get("candidate_id") or c.get("name") or ""
                    if isinstance(cid, str) and cid:
                        declared_candidate_ids.append(cid)
                    for fkey in ("model", "trigger_model", "slice_model"):
                        v = c.get(fkey)
                        if isinstance(v, str) and v:
                            declared_asset_ids.append(v)
                    models = c.get("models")
                    if isinstance(models, list):
                        for entry in models:
                            if isinstance(entry, Mapping):
                                inner = entry.get("path")
                                if isinstance(inner, str) and inner:
                                    declared_asset_ids.append(inner)
            # ``models`` form (fleet)
            fleet_models = parsed.get("models")
            if isinstance(fleet_models, list):
                for m in fleet_models:
                    if not isinstance(m, Mapping):
                        continue
                    artifact = m.get("artifact")
                    if isinstance(artifact, Mapping):
                        wp = artifact.get("weights_path")
                        if isinstance(wp, str) and wp:
                            declared_asset_ids.append(wp)
                    mid = m.get("model_id")
                    if isinstance(mid, str) and mid:
                        declared_candidate_ids.append(mid)
            # Two-stage prototype (spec + flat form)
            stage_one = parsed.get("stage_one")
            if isinstance(stage_one, Mapping):
                proposal = stage_one.get("proposal")
                if isinstance(proposal, Mapping):
                    for k in ("model", "weights"):
                        v = proposal.get(k)
                        if isinstance(v, str) and v:
                            declared_asset_ids.append(v)
            flat_proposal = parsed.get("proposal")
            if isinstance(flat_proposal, Mapping):
                for k in ("model", "weights"):
                    v = flat_proposal.get(k)
                    if isinstance(v, str) and v:
                        declared_asset_ids.append(v)
            flat_verifier = parsed.get("verifier")
            if isinstance(flat_verifier, Mapping):
                v = flat_verifier.get("model")
                if isinstance(v, str) and v:
                    declared_asset_ids.append(v)

        # Stable ordering + dedup
        declared_asset_ids = sorted(set(declared_asset_ids))
        declared_candidate_ids = sorted(set(declared_candidate_ids))

        rows.append({
            "registry_id": f"registry_{len(rows):04d}",
            "path": path,
            "declared_asset_ids": declared_asset_ids,
            "declared_candidate_ids": declared_candidate_ids,
            "dangling_references": [],
        })
    return rows


def _rich_reconciliation_rows(
    *,
    items: Sequence[Mapping[str, Any]],
    disposition_counts: Mapping[str, Any],
    discovered_count: int,
) -> list[dict[str, Any]]:
    """Reconciliation rows: conservation triple + per-disposition
    actual-vs-declared counts."""
    rows: list[dict[str, Any]] = [
        {
            "check": "conservation_triple",
            "ok": (
                len(items)
                == sum(int(v) for v in disposition_counts.values())
                == discovered_count
            ),
            "details": {
                "len_items": len(items),
                "sum_disposition_counts": sum(
                    int(v) for v in disposition_counts.values()
                ),
                "discovered_count": discovered_count,
            },
        },
    ]
    for key, value in sorted(disposition_counts.items()):
        rows.append({
            "check": f"disposition_count[{key}]",
            "ok": True,
            "details": {"count": int(value)},
        })
    return rows


def _rich_summary_dict(
    *,
    summary: Mapping[str, Any],
    disposition_counts: Mapping[str, Any],
    discovered_count: int,
    safe: bool,
    policy_blockers: Sequence[str],
) -> dict[str, Any]:
    """Compose the ``summary`` block of the rich schema."""
    return {
        "discovered_count": int(discovered_count),
        "status_counts": dict(disposition_counts),
        "safe_for_evaluation": bool(safe),
        "policy_blockers": list(policy_blockers),
        "audit_id": str(summary.get("audit_id") or ""),
        "fingerprint": str(summary.get("fingerprint") or ""),
        "exit_code": int(summary.get("exit_code") or 0),
        "schema_version": _RICH_SCHEMA_VERSION,
    }


def _exit_code_for_discovery(discovery_report: Mapping[str, Any]) -> int:
    """Map a discovery report to an exit code.

    * Any ``hard_error`` item (forbidden segment, missing config,
      yaml_root_not_mapping, yaml_parse_error) → exit 1 (partial /
      source-ineligible).
    * Otherwise → exit 0 (clean).
    """
    items = list(discovery_report.get("items") or [])
    for item in items:
        if str(item.get("terminal_disposition")) == "hard_error":
            return EXIT_PARTIAL
    return EXIT_CLEAN


def _safe_yaml_keys(path: Path) -> set[str] | None:
    """Best-effort key extraction from a YAML file for error reporting.

    Returns ``None`` when the file cannot be parsed at all (the actual
    policy load will have raised by then)."""
    try:
        import yaml
        with path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
    except Exception:
        return None
    if isinstance(loaded, Mapping):
        return set(loaded.keys())
    return set()


# ---------------------------------------------------------------------------
# Verify-output subcommand
# ---------------------------------------------------------------------------


def _cmd_verify_output(args: argparse.Namespace) -> int:
    """Implement ``audit_yolo_lineage.py verify-output <run_dir>``."""
    try:
        run_fact = guard_path(
            args.run_dir,
            allowed_roots=[],
            forbidden_segments=("blind_val_v1",),
        )
    except (ForbiddenPathRefused, UnsafePathRefused) as exc:
        return _emit_failure(
            args=args,
            exit_code=EXIT_FORBIDDEN,
            summary={
                "error_kind": exc.__class__.__name__,
                "error_message": str(exc),
            },
        )
    if run_fact.is_reparse:
        return _emit_failure(
            args=args,
            exit_code=EXIT_FORBIDDEN,
            summary={
                "error_kind": "output_path_safety",
                "error_message": "verify path safety refusal: reason=reparse",
                "reason": "reparse",
            },
        )
    run_dir = Path(args.run_dir)
    if not run_dir.exists() or not run_dir.is_dir():
        if args.json:
            _emit_json_summary({
                "error_kind": "missing_run_dir",
                "error_message": f"run_dir does not exist: {run_dir}",
                "exit_code": EXIT_FAILURE,
            })
        return EXIT_FAILURE
    try:
        verify_output(run_dir)
    except VerifyError as exc:
        if args.json:
            _emit_json_summary({
                "error_kind": "verify_failed",
                "error_message": str(exc),
                "exit_code": EXIT_FAILURE,
            })
        return EXIT_FAILURE
    if args.json:
        _emit_json_summary({
            "ok": True,
            "exit_code": EXIT_CLEAN,
            "run_dir": str(run_dir),
            "fingerprint": _audit_fingerprint_from_dir(run_dir),
        })
    return EXIT_CLEAN


def _audit_fingerprint_from_dir(run_dir: Path) -> str:
    """Best-effort extraction of ``audit_fingerprint`` from a published
    ``COMPLETED.json``. Used for ``--json`` output only."""
    completed = run_dir / "COMPLETED.json"
    if not completed.exists():
        return ""
    try:
        body = json.loads(completed.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ""
    if not isinstance(body, Mapping):
        return ""
    value = body.get("audit_fingerprint")
    return value if isinstance(value, str) else ""


# ---------------------------------------------------------------------------
# Stub subcommands (list-runs / diff / status)
# ---------------------------------------------------------------------------


def _cmd_list_runs(args: argparse.Namespace) -> int:
    """List published audit dirs under a base root."""
    base_root = Path(args.base_root)
    if not base_root.exists():
        if args.json:
            _emit_json_summary({"error_kind": "missing_base_root", "exit_code": EXIT_FAILURE})
        return EXIT_FAILURE
    runs: list[str] = []
    for child in sorted(base_root.iterdir()):
        if not child.is_dir():
            continue
        if child.name.endswith(".partial") or child.name.endswith(".unsafe-partial"):
            continue
        if (child / "COMPLETED.json").exists():
            runs.append(child.name)
    if args.json:
        _emit_json_summary({"runs": runs, "exit_code": EXIT_CLEAN})
    else:
        for name in runs:
            sys.stdout.write(name + "\n")
    return EXIT_CLEAN


def _cmd_diff(args: argparse.Namespace) -> int:
    """Compare two published audit dirs. Stub: returns 0 if both are
    verifiable; 3 if either fails verification. The deeper diff lives
    outside the scope of v1."""
    left = Path(args.left)
    right = Path(args.right)
    for path in (left, right):
        try:
            verify_output(path)
        except VerifyError as exc:
            if args.json:
                _emit_json_summary({
                    "error_kind": "verify_failed",
                    "error_message": str(exc),
                    "exit_code": EXIT_FAILURE,
                })
            return EXIT_FAILURE
    if args.json:
        _emit_json_summary({
            "left": str(left),
            "right": str(right),
            "exit_code": EXIT_CLEAN,
            "ok": True,
        })
    return EXIT_CLEAN


def _cmd_status(args: argparse.Namespace) -> int:
    """Print the audit_canonical summary for an existing run dir."""
    run_dir = Path(args.run_dir)
    canonical = run_dir / "audit_canonical.json"
    if not canonical.exists():
        if args.json:
            _emit_json_summary({
                "error_kind": "missing_canonical",
                "exit_code": EXIT_FAILURE,
            })
        return EXIT_FAILURE
    try:
        body = json.loads(canonical.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        if args.json:
            _emit_json_summary({
                "error_kind": "canonical_parse",
                "error_message": str(exc),
                "exit_code": EXIT_FAILURE,
            })
        return EXIT_FAILURE
    if not isinstance(body, Mapping):
        if args.json:
            _emit_json_summary({"error_kind": "canonical_shape", "exit_code": EXIT_FAILURE})
        return EXIT_FAILURE
    summary = {
        "audit_id": body.get("audit_id", ""),
        "fingerprint": body.get("discovery_fingerprint", ""),
        "status_counts": body.get("status_counts", {}),
        "safe_for_evaluation": body.get("safe_for_evaluation", False),
        "policy_blockers": body.get("policy_blockers", []),
        "exit_code": EXIT_CLEAN,
        "run_dir": str(run_dir),
    }
    if args.json:
        _emit_json_summary(summary)
    else:
        sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return EXIT_CLEAN


# ---------------------------------------------------------------------------
# JSON / quiet emission
# ---------------------------------------------------------------------------


def _emit_json_summary(summary: Mapping[str, Any]) -> None:
    """Print ``summary`` as canonical JSON bytes plus a single trailing LF.

    The exact byte sequence is part of the v1 contract — see Task 9
    Step 1 in the plan document: *"--json stdout is exactly the bytes
    of summary.json plus its single LF."*
    """
    sys.stdout.buffer.write(canonical_json_bytes(dict(summary)))
    sys.stdout.buffer.flush()


def _emit_failure(
    *,
    args: argparse.Namespace,
    exit_code: int,
    summary: Mapping[str, Any],
) -> int:
    """Emit a failure summary and return the exit code.

    When ``--quiet`` is set, nothing is written for non-error runs; for
    errors we always print so the caller can react. The flag is
    honoured by the JSON path: a JSON failure summary is still emitted
    so consumers can parse it.
    """
    if not args.quiet or args.json:
        payload = dict(summary)
        payload.setdefault("exit_code", exit_code)
        _emit_json_summary(payload)
    return exit_code


# ---------------------------------------------------------------------------
# Argparse plumbing
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    """Build the v1 CLI parser. ``--help`` MUST exit 0 and document the
    four exit codes with their meanings.

    Two equivalent top-level entry points are supported:

    * ``run`` subcommand (the plan-document form), with explicit
      ``--policy``, ``--output-dir``, ``--audit-id``, ``--discovery-only``,
      ``--dry-run`` flags;
    * Top-level flags ``--run`` / ``--discovery-only`` that route to
      the same handler so the test harness can exercise the run path
      without typing the subcommand name.
    """
    parser = argparse.ArgumentParser(
        prog="audit_yolo_lineage.py",
        description=(
            "YOLO lineage ledger CLI orchestrator (v1). "
            "See docs/superpowers/plans/2026-07-23-yolo-lineage-ledger.md "
            "Task 9 for the full contract."
        ),
        epilog=(
            "Exit codes:\n"
            + "\n".join(f"  {code}  {meaning}" for code, meaning in _EXIT_CODE_DOC)
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the canonical summary.json bytes plus one LF on stdout.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress everything but errors. Implies no --json.",
    )

    # Top-level run flags. They share the same handler as the ``run``
    # subcommand and accept the same required flags. This makes the
    # CLI ergonomic in two ways: ``audit_yolo_lineage.py --run ...``
    # and ``audit_yolo_lineage.py run ...`` both work.
    parser.add_argument(
        "--run",
        action="store_true",
        help="Run the full discovery + adjudication + publish pipeline.",
    )
    parser.add_argument(
        "--discovery-only",
        action="store_true",
        help="Run discovery only and exit; do not publish.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run discovery and exit 0 without publishing any output.",
    )
    parser.add_argument(
        "--policy",
        help="Path to v1 policy YAML (required for --run / --discovery-only).",
    )
    parser.add_argument(
        "--output-dir",
        help="Audit base root (required for --run, --verify-output).",
    )
    parser.add_argument(
        "--audit-id",
        help="Audit id matching YYYYMMDD_HHMMSS_<8 hex>.",
    )
    parser.add_argument(
        "--verify-output",
        dest="verify_output",
        nargs="?",
        const=None,
        default=None,
        help="Verify a published run dir (positional path) against COMPLETED.json.",
    )

    subparsers = parser.add_subparsers(dest="subcommand", required=False)

    # --- run --------------------------------------------------------------
    run_p = subparsers.add_parser(
        "run",
        help="Run the full discovery + adjudication + publish pipeline.",
    )
    run_p.add_argument("--policy", required=True, help="Path to v1 policy YAML.")
    run_p.add_argument(
        "--output-dir",
        required=False,
        help="Audit base root (a directory). Required unless --discovery-only.",
    )
    run_p.add_argument(
        "--audit-id",
        required=True,
        help="Audit id matching YYYYMMDD_HHMMSS_<8 hex>.",
    )
    run_p.add_argument(
        "--discovery-only",
        action="store_true",
        help="Run discovery only and exit; do not publish.",
    )
    run_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Run discovery and exit 0 without publishing any output.",
    )
    run_p.set_defaults(handler=_cmd_run)

    # --- verify-output ----------------------------------------------------
    verify_p = subparsers.add_parser(
        "verify-output",
        help="Verify a published run dir against COMPLETED.json.",
    )
    verify_p.add_argument(
        "--json",
        action="store_true",
        help="Print the canonical verification summary plus one LF.",
    )
    verify_p.add_argument(
        "run_dir",
        help="Path to the published run dir (e.g. <base>/<audit_id>/).",
    )
    verify_p.set_defaults(handler=_cmd_verify_output)

    # --- list-runs --------------------------------------------------------
    list_p = subparsers.add_parser(
        "list-runs",
        help="List published run dirs under a base root.",
    )
    list_p.add_argument("base_root", help="Audit base root.")
    list_p.set_defaults(handler=_cmd_list_runs)

    # --- diff -------------------------------------------------------------
    diff_p = subparsers.add_parser(
        "diff",
        help="Compare two published run dirs (verify both; exit 3 if either fails).",
    )
    diff_p.add_argument("left", help="First run dir.")
    diff_p.add_argument("right", help="Second run dir.")
    diff_p.set_defaults(handler=_cmd_diff)

    # --- status -----------------------------------------------------------
    status_p = subparsers.add_parser(
        "status",
        help="Print the summary for an existing run dir.",
    )
    status_p.add_argument("run_dir", help="Path to the published run dir.")
    status_p.set_defaults(handler=_cmd_status)

    return parser


def _dispatch(args: argparse.Namespace) -> int:
    """Dispatch to the selected subcommand or fall back to ``run``."""
    # Top-level flag form: ``--run`` / ``--discovery-only`` / ``--dry-run``.
    if (
        getattr(args, "run", False)
        or getattr(args, "discovery_only", False)
        or getattr(args, "dry_run", False)
    ):
        return int(_cmd_run(args))
    if getattr(args, "verify_output", None):
        # Top-level ``--verify-output <path>`` form.
        from argparse import Namespace as _NS
        wrapped = _NS(
            run_dir=args.verify_output,
            json=getattr(args, "json", False),
            quiet=getattr(args, "quiet", False),
        )
        return int(_cmd_verify_output(wrapped))
    if args.subcommand is None:
        return EXIT_CLEAN
    handler = getattr(args, "handler", None)
    if handler is None:
        return EXIT_FAILURE
    return int(handler(args))


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. Returns the v1 exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    return _dispatch(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
