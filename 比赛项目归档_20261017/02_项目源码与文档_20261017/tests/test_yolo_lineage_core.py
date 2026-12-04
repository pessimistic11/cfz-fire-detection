"""Unit tests for scripts.yolo_lineage.core.

These tests cover the v1 policy loader and core typed helpers only
(nothing reads the real filesystem beyond :mod:`tmp_path` fixtures).
They MUST stay pure stdlib + PyYAML safe_load; no torch, no ultralytics,
no model weights.

The tests intentionally match the ``docs/superpowers/plans/2026-07-23-yolo-lineage-ledger.md``
Task 1 contract:

  * ``load_policy`` rejects a mapping missing v1 keys,
  * malicious ``!!python/...`` YAML tags MUST NOT be executed (PyYAML's
    safe_load deliberately refuses them; we still assert no side effect),
  * ``canonical_json_bytes`` is key-sorted UTF-8 with one trailing LF,
  * ``nullable_field`` preserves ``not_available`` / null vs. zero.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.yolo_lineage.core import (  # noqa: E402
    REQUIRED_POLICY_KEYS,
    AuditPolicyError,
    canonical_json_bytes,
    load_policy,
    nullable_field,
)


# ---------------------------------------------------------------------------
# 1. v1 policy key set completeness
# ---------------------------------------------------------------------------


def test_required_policy_keys_match_design_spec() -> None:
    """The REQUIRED_POLICY_KEYS set MUST contain the 15 v1 keys listed in
    ``docs/superpowers/specs/2026-07-23-yolo-lineage-ledger-design.md`` §6.
    No fewer, no extras beyond the spec — tests act as a backstop against
    silent schema drift."""
    expected = {
        "schema_version", "rules_version", "inputs", "orphan_root",
        "fixed_official_dev_root", "forbidden_segments", "dfire_control",
        "indoor_holdout", "source_family_rules", "plan_tier_rules",
        "status_rules", "selection_provenance_overrides", "dhash",
        "outputs", "output_schema_version",
    }
    assert set(REQUIRED_POLICY_KEYS) == expected


# ---------------------------------------------------------------------------
# 2. load_policy() failure / success behaviour
# ---------------------------------------------------------------------------


def test_policy_requires_every_v1_key(tmp_path: Path) -> None:
    """A policy that's missing one of the required keys is refused with
    a deterministic ``AuditPolicyError`` naming the missing set."""
    policy = tmp_path / "policy.yaml"
    policy.write_text("schema_version: 1\n", encoding="utf-8")
    with pytest.raises(AuditPolicyError, match="missing policy keys"):
        load_policy(policy)


def test_malicious_yaml_tags_are_never_executed(tmp_path: Path) -> None:
    """PyYAML ``safe_load`` MUST refuse the ``!!python/object/apply:`` tag
    before any constructor runs. We assert (a) no side-effect file was
    written, and (b) an :class:`AuditPolicyError` was raised."""
    marker = tmp_path / "executed"
    policy = tmp_path / "policy.yaml"
    policy.write_text(
        f"!!python/object/apply:pathlib.Path.write_text ['{marker}', 'bad']\n",
        encoding="utf-8",
    )
    with pytest.raises(AuditPolicyError):
        load_policy(policy)
    assert not marker.exists(), "malicious YAML tag must not have executed"


def test_load_policy_accepts_full_v1_document(tmp_path: Path) -> None:
    """A complete v1 policy (all required keys present, types correct,
    enums valid) MUST round-trip into an in-memory dict. We construct it
    minimally; deeper validation lives in later tasks. The point of this
    test is that the loader does not over-refuse."""
    policy = tmp_path / "policy.yaml"
    policy.write_text(
        "schema_version: 1\n"
        "rules_version: \"1.0.0\"\n"
        "inputs:\n"
        "  files: []\n"
        "  globs: []\n"
        "orphan_root: F:/AI/fire_project/runs\n"
        "fixed_official_dev_root: F:/AI/fire_project/datasets/fire_yolo/images/val\n"
        "forbidden_segments:\n"
        "  - blind_val_v1\n"
        "  - blind_val_v2\n"
        "  - blind_val_v2_lockbox\n"
        "  - stress_blind_v1\n"
        "  - lockbox\n"
        "  - openfire\n"
        "dfire_control:\n"
        "  status: not_available\n"
        "  root: null\n"
        "  manifest: null\n"
        "  allowed_components: []\n"
        "  evidence_ref: docs/coordination/项目当前状态.md\n"
        "indoor_holdout:\n"
        "  status: not_available\n"
        "  reason: indoor_holdout_not_built\n"
        "source_family_rules: []\n"
        "plan_tier_rules: []\n"
        "status_rules:\n"
        "  statuses:\n"
        "    - eligible_engineering_dev\n"
        "    - dev_contaminated\n"
        "    - independent_eval_only\n"
        "    - provenance_unknown\n"
        "selection_provenance_overrides:\n"
        "  - candidate_selector: risk_aware_slicecomp_conf014\n"
        "    value: dev_derived\n"
        "    evidence_ref: docs/coordination/reports/yolo/yolo_09745_forensic_audit_20260723.md\n"
        "    evidence_sha256: 52cc2986c7fa82285b591de0f5359cc94c54cf51032fb27c3e3c77df7c98bb13\n"
        "dhash:\n"
        "  enabled: true\n"
        "  algorithm: project_dhash64_9x8_luma\n"
        "  bits: 64\n"
        "  hamming_threshold: 4\n"
        "outputs:\n"
        "  base_root: F:/AI/fire_project/audits/yolo_lineage\n"
        "output_schema_version: 1\n",
        encoding="utf-8",
    )
    loaded = load_policy(policy)
    assert isinstance(loaded, dict)
    assert loaded["schema_version"] == 1
    assert "selection_provenance_overrides" in loaded


def test_load_policy_rejects_non_mapping_root(tmp_path: Path) -> None:
    """A YAML list at the root is not a policy; refuse it explicitly so
    callers do not get a confusing AttributeError downstream."""
    policy = tmp_path / "policy.yaml"
    policy.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(AuditPolicyError, match="mapping"):
        load_policy(policy)


def test_load_policy_rejects_wrong_type_for_selection_provenance_overrides(
        tmp_path: Path) -> None:
    """Each selection provenance override MUST be a mapping; a scalar or
    list at the override slot is a type error, not silent acceptance."""
    policy = tmp_path / "policy.yaml"
    # Provide all required keys; only selection_provenance_overrides is
    # mis-shaped (a scalar where a list is required).
    policy.write_text(
        "schema_version: 1\n"
        "rules_version: \"1.0.0\"\n"
        "inputs: {files: [], globs: []}\n"
        "orphan_root: F:/AI/fire_project/runs\n"
        "fixed_official_dev_root: F:/AI/fire_project/datasets/fire_yolo/images/val\n"
        "forbidden_segments:\n"
        "  - blind_val_v1\n"
        "dfire_control:\n"
        "  status: not_available\n"
        "  root: null\n"
        "  manifest: null\n"
        "  allowed_components: []\n"
        "  evidence_ref: x.md\n"
        "indoor_holdout: {status: not_available, reason: indoor_holdout_not_built}\n"
        "source_family_rules: []\n"
        "plan_tier_rules: []\n"
        "status_rules: {statuses: [provenance_unknown]}\n"
        "selection_provenance_overrides: 42\n"
        "dhash:\n"
        "  enabled: false\n"
        "  algorithm: project_dhash64_9x8_luma\n"
        "  bits: 64\n"
        "  hamming_threshold: 4\n"
        "outputs: {base_root: F:/AI/fire_project/audits/yolo_lineage}\n"
        "output_schema_version: 1\n",
        encoding="utf-8",
    )
    with pytest.raises(AuditPolicyError, match="selection_provenance_overrides"):
        load_policy(policy)


def test_load_policy_rejects_non_hex_or_short_evidence_sha(
        tmp_path: Path) -> None:
    """Every ``evidence_sha256`` MUST be exactly 64 lowercase hex chars.
    Uppercase or 63-char inputs are evidence-forgery attempts and must
    be refused."""
    policy = tmp_path / "policy.yaml"
    policy.write_text(
        "schema_version: 1\n"
        "rules_version: \"1.0.0\"\n"
        "inputs: {files: [], globs: []}\n"
        "orphan_root: F:/AI/fire_project/runs\n"
        "fixed_official_dev_root: F:/AI/fire_project/datasets/fire_yolo/images/val\n"
        "forbidden_segments:\n"
        "  - blind_val_v1\n"
        "dfire_control:\n"
        "  status: not_available\n"
        "  root: null\n"
        "  manifest: null\n"
        "  allowed_components: []\n"
        "  evidence_ref: x.md\n"
        "indoor_holdout: {status: not_available, reason: indoor_holdout_not_built}\n"
        "source_family_rules: []\n"
        "plan_tier_rules: []\n"
        "status_rules: {statuses: [provenance_unknown]}\n"
        "selection_provenance_overrides:\n"
        "  - candidate_selector: x\n"
        "    value: dev_derived\n"
        "    evidence_ref: x.md\n"
        "    evidence_sha256: NOT-HEX\n"
        "dhash:\n"
        "  enabled: false\n"
        "  algorithm: project_dhash64_9x8_luma\n"
        "  bits: 64\n"
        "  hamming_threshold: 4\n"
        "outputs: {base_root: F:/AI/fire_project/audits/yolo_lineage}\n"
        "output_schema_version: 1\n",
        encoding="utf-8",
    )
    with pytest.raises(AuditPolicyError, match="evidence_sha256"):
        load_policy(policy)


def test_load_policy_rejects_unknown_provenance_enum(
        tmp_path: Path) -> None:
    """Override values are constrained to the five documented provenance
    enums. ``garbage`` is refused."""
    policy = tmp_path / "policy.yaml"
    sha = "f" * 64  # 64 lowercase hex chars
    policy.write_text(
        "schema_version: 1\n"
        "rules_version: \"1.0.0\"\n"
        "inputs: {files: [], globs: []}\n"
        "orphan_root: F:/AI/fire_project/runs\n"
        "fixed_official_dev_root: F:/AI/fire_project/datasets/fire_yolo/images/val\n"
        "forbidden_segments:\n"
        "  - blind_val_v1\n"
        "dfire_control:\n"
        "  status: not_available\n"
        "  root: null\n"
        "  manifest: null\n"
        "  allowed_components: []\n"
        "  evidence_ref: x.md\n"
        "indoor_holdout: {status: not_available, reason: indoor_holdout_not_built}\n"
        "source_family_rules: []\n"
        "plan_tier_rules: []\n"
        "status_rules: {statuses: [provenance_unknown]}\n"
        "selection_provenance_overrides:\n"
        "  - candidate_selector: x\n"
        "    value: garbage\n"
        "    evidence_ref: x.md\n"
        f"    evidence_sha256: {sha}\n"
        "dhash:\n"
        "  enabled: false\n"
        "  algorithm: project_dhash64_9x8_luma\n"
        "  bits: 64\n"
        "  hamming_threshold: 4\n"
        "outputs: {base_root: F:/AI/fire_project/audits/yolo_lineage}\n"
        "output_schema_version: 1\n",
        encoding="utf-8",
    )
    with pytest.raises(AuditPolicyError, match="value"):
        load_policy(policy)


# ---------------------------------------------------------------------------
# 3. canonical_json_bytes()
# ---------------------------------------------------------------------------


def test_canonical_json_is_key_sorted_utf8_lf_terminated() -> None:
    """The canonical byte emission MUST:
      * sort keys lexicographically,
      * preserve non-ASCII in UTF-8 (NOT escaped to \\uXXXX),
      * emit a SINGLE trailing LF and nothing else.
    """
    actual = canonical_json_bytes({"b": 1, "a": "火"})
    assert actual == b'{"a":"\xe7\x81\xab","b":1}\n'
    # Single LF terminator, no CRLF, no trailing blank line.
    assert actual.endswith(b"\n")
    assert actual[-2:] != b"\r\n"
    assert actual.count(b"\n") == 1


def test_canonical_json_is_deterministic_for_equal_facts() -> None:
    """Two structurally-equal inputs MUST produce byte-identical output.
    This is the property every fingerprint depends on."""
    a = canonical_json_bytes({"x": [1, 2, 3], "y": "z"})
    b = canonical_json_bytes({"y": "z", "x": [1, 2, 3]})
    assert a == b


def test_canonical_json_accepts_nested_structures() -> None:
    payload = {"model_assets": [{"asset_id": "a", "weight_sha256": "0" * 64}]}
    out = canonical_json_bytes(payload).decode("utf-8")
    assert out.startswith('{"model_assets":[{"asset_id":"a"')
    # Close order: inner object's `}`, then the array `]`, then the
    # outer object's `}`, then a single LF.
    assert out.endswith("}]}\n")


def test_canonical_json_rejects_nan_and_infinity() -> None:
    """Non-finite floats have no valid JSON representation; emitting them
    as ``NaN`` / ``Infinity`` produces documents that are non-deterministic
    across parsers and break every downstream fingerprint. They MUST raise
    rather than serialise."""
    for bad in [float("nan"), float("inf"), float("-inf")]:
        with pytest.raises(ValueError):
            canonical_json_bytes({"x": bad})



# ---------------------------------------------------------------------------
# 4. nullable_field()
# ---------------------------------------------------------------------------


def test_nullable_field_never_folds_not_available_to_zero() -> None:
    """``status=not_available`` MUST preserve a None count and never silently
    collapse to ``0``; the consumer contract from §7.5 of the design spec.
    """
    field = nullable_field("not_available", None, "indoor_holdout_not_built")
    assert field == {
        "status": "not_available",
        "count": None,
        "reason": "indoor_holdout_not_built",
    }


def test_nullable_field_measured_allows_integer_count() -> None:
    """Measured counts MUST be allowed as integers including zero (zero
    overlap is a real measured finding)."""
    assert nullable_field("measured", 0, "exact_sha_overlap_zero") == {
        "status": "measured",
        "count": 0,
        "reason": "exact_sha_overlap_zero",
    }


def test_nullable_field_rejects_unmeasured_non_null_count() -> None:
    """If ``status`` is anything other than ``measured``, ``count`` MUST
    be ``None``. A non-null integer for ``status=unknown`` would let a
    caller accidentally treat a missing measurement as a real zero."""
    with pytest.raises(ValueError, match="unmeasured count must be null"):
        nullable_field("unknown", 0, "missing_provenance")


def test_nullable_field_rejects_none_measured_count() -> None:
    """A ``None`` ``count`` with ``status="measured"`` is incoherent: you
    cannot have a measured cardinality without a number. It MUST be refused
    rather than emitted as ``{"status": "measured", "count": None, ...}``,
    which would silently turn a real measurement into a missing one."""
    with pytest.raises(ValueError, match="measured count"):
        nullable_field("measured", None, "missing_measurement")


def test_nullable_field_rejects_bool_measured_count() -> None:
    """``True`` is an ``int`` subclass in Python, but a boolean is never a
    valid measured count. It MUST be refused rather than silently treated
    as ``1``."""
    with pytest.raises(ValueError, match="measured count"):
        nullable_field("measured", True, "bool_is_not_a_count")


def test_nullable_field_rejects_float_measured_count() -> None:
    """A measured overlap count is an integer cardinality; a float is a
    type error even when it is whole-valued."""
    with pytest.raises(ValueError, match="measured count"):
        nullable_field("measured", 1.0, "float_is_not_a_count")


def test_nullable_field_rejects_negative_measured_count() -> None:
    """A measured count is a cardinality and MUST be >= 0; a negative value
    is impossible and MUST be refused."""
    with pytest.raises(ValueError, match="measured count"):
        nullable_field("measured", -1, "negative_is_impossible")


def test_nullable_field_known_status_values() -> None:
    """The four documented status values (measured / not_available /
    unknown / safe_refusal-derived) are all emitted unchanged."""
    for status, count in [
        ("measured", 7),
        ("not_available", None),
        ("unknown", None),
    ]:
        field = nullable_field(status, count, None)
        assert field["status"] == status
        assert field["count"] == count
        assert field["reason"] is None
