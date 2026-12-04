"""Core types, enums, and helpers for the YOLO lineage ledger.

This module is intentionally pure stdlib + :mod:`yaml.safe_load`. It
provides:

* :class:`AuditPolicyError` and :data:`REQUIRED_POLICY_KEYS` driving
  :func:`load_policy`;
* :func:`canonical_json_bytes` for deterministic UTF-8 emission used by
  every fingerprint and canonical artifact;
* :func:`nullable_field` enforcing the ``status / count / reason``
  semantics from the design spec §7.5.

Nothing in this module touches the filesystem beyond reading the policy
file the caller handed in.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

import yaml


PACKAGE_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class AuditPolicyError(ValueError):
    """Raised when a policy file cannot be loaded as a v1 schema-compliant
    mapping. Catching this exception is the only sanctioned way for callers
    to detect that a runtime invocation must exit with code 3."""


# ---------------------------------------------------------------------------
# v1 policy schema constants
# ---------------------------------------------------------------------------


REQUIRED_POLICY_KEYS: frozenset[str] = frozenset({
    "schema_version",
    "rules_version",
    "inputs",
    "orphan_root",
    "fixed_official_dev_root",
    "forbidden_segments",
    "dfire_control",
    "indoor_holdout",
    "source_family_rules",
    "plan_tier_rules",
    "status_rules",
    "selection_provenance_overrides",
    "dhash",
    "outputs",
    "output_schema_version",
})


# Documented override ``value`` enum (design spec §6 + §8.1).
_SELECTION_PROVENANCE_VALUES: frozenset[str] = frozenset({
    "preregistered",
    "train_derived",
    "dev_derived",
    "reconstructed",
    "unknown",
})

_EVIDENCE_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


# ---------------------------------------------------------------------------
# Policy loader
# ---------------------------------------------------------------------------


def _read_yaml_mapping(path: Path) -> Mapping[str, Any]:
    """Read *path* via :func:`yaml.safe_load` and require a mapping root.

    PyYAML's ``safe_load`` alone refuses ``!!python/object/apply:`` and
    other executable tags, so a malicious policy never reaches an
    arbitrary constructor.
    """
    try:
        with path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise AuditPolicyError(f"invalid YAML in policy {path.name}: {exc}") from exc

    if not isinstance(loaded, Mapping):
        raise AuditPolicyError(
            f"policy {path.name} root must be a mapping, got {type(loaded).__name__}"
        )
    return loaded


def _validate_required_keys(policy: Mapping[str, Any]) -> None:
    missing = REQUIRED_POLICY_KEYS - set(policy.keys())
    if missing:
        # Deterministic order for reproducible error messages and tests.
        ordered = sorted(missing)
        raise AuditPolicyError(
            "missing policy keys: " + ", ".join(ordered)
        )


def _validate_selection_provenance_overrides(policy: Mapping[str, Any]) -> None:
    overrides = policy["selection_provenance_overrides"]
    if not isinstance(overrides, list):
        raise AuditPolicyError(
            "selection_provenance_overrides must be a list, "
            f"got {type(overrides).__name__}"
        )

    for index, override in enumerate(overrides):
        if not isinstance(override, Mapping):
            raise AuditPolicyError(
                f"selection_provenance_overrides[{index}] must be a mapping"
            )

        # Required fields per design spec §6.
        for key in ("candidate_selector", "value", "evidence_ref",
                    "evidence_sha256"):
            if key not in override:
                raise AuditPolicyError(
                    f"selection_provenance_overrides[{index}] missing {key!r}"
                )

        value = override["value"]
        if value not in _SELECTION_PROVENANCE_VALUES:
            raise AuditPolicyError(
                f"selection_provenance_overrides[{index}].value {value!r} "
                f"not in {sorted(_SELECTION_PROVENANCE_VALUES)}"
            )

        evidence_sha = override["evidence_sha256"]
        if not isinstance(evidence_sha, str) or not _EVIDENCE_SHA256_RE.fullmatch(
                evidence_sha):
            raise AuditPolicyError(
                f"selection_provenance_overrides[{index}].evidence_sha256 "
                "must be 64 lowercase hex chars"
            )

        evidence_ref = override["evidence_ref"]
        if not isinstance(evidence_ref, str) or not evidence_ref:
            raise AuditPolicyError(
                f"selection_provenance_overrides[{index}].evidence_ref "
                "must be a non-empty string"
            )


def load_policy(path: Path) -> dict[str, Any]:
    """Load and validate a v1 lineage-audit policy file.

    The returned mapping is a plain :class:`dict` so callers may freely
    serialise it through :func:`canonical_json_bytes`. The loader is
    deliberately strict: any missing key, wrong type, or unknown enum
    value raises :class:`AuditPolicyError`.
    """
    path = Path(path)
    policy = _read_yaml_mapping(path)
    _validate_required_keys(policy)
    _validate_selection_provenance_overrides(policy)
    return dict(policy)


# ---------------------------------------------------------------------------
# Canonical JSON emission
# ---------------------------------------------------------------------------


def canonical_json_bytes(value: object) -> bytes:
    """Encode *value* as deterministic JSON bytes.

    Guarantees from the design spec (§10 ``audit_fingerprint`` clause):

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


# ---------------------------------------------------------------------------
# Nullable overlap field
# ---------------------------------------------------------------------------


_MEASURED_STATUS = "measured"


def nullable_field(
        status: str,
        count: int | None,
        reason: str | None,
) -> dict[str, Any]:
    """Emit the ``{status, count, reason}`` triple for an overlap / count
    measurement per design spec §7.5.

    If *status* is not ``"measured"``, *count* MUST be ``None``; this
    prevents callers from accidentally folding ``not_available`` or
    ``unknown`` into a real ``0`` and silently polluting downstream
    decisions.
    """
    if status != _MEASURED_STATUS and count is not None:
        raise ValueError("unmeasured count must be null")
    if status == _MEASURED_STATUS:
        if count is None:
            # A measured status without a number is incoherent; refuse it
            # rather than emit ``{"status": "measured", "count": null, ...}``
            # which silently turns a real measurement into a missing one.
            raise ValueError("measured count must be a non-negative int")
        # bool is an int subclass; reject it explicitly. A measured count is
        # a non-negative integer cardinality — never a bool, float, or < 0.
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("measured count must be a non-negative int")
    return {"status": status, "count": count, "reason": reason}
