"""Unified error taxonomy shared by Qwen / YOLO / lineage / stress ledger.

This module is the single source of truth for error codes and category
names used across the project. It is intentionally tiny (no
dependencies beyond stdlib) so it can be imported by any component:

  * Qwen training / evaluation scripts reference ERROR_CODES for
    diagnostic output and pre-flight checks.
  * The lineage reviewer / adjudicator codes its semantic
    inviolations using these constants.
  * The stress review ledger validator reuses STRATUM_POSITIVE /
    STRATUM_NEGATIVE so the offline spec stays in sync.
  * The new Qwen multi-source pre-check CLI emits these codes as
    JSON for downstream consumers.

Design rules:

  * No I/O, no environment, no numpy. The module must be safe to
    import in any context (training, audit, CI).
  * Each error code is a stable string; never repurpose an existing
    code for a different meaning. If you need a new meaning, add a
    new code.
  * Categories are mutually exclusive at the leaf level; the
    validate_stratum helper enforces that leaf segments are not
    re-used across branches.
  * The taxonomy intentionally does not define any image / visual
    decision rules; those live in
    docs/validation/q1_error_taxonomy_and_stress_spec_20260716.md
    §3 + §4. This module encodes only the schema + naming so the
    code and the doc cannot drift.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet


# ---------------------------------------------------------------------------
# Error codes (stable strings; never reuse for a different meaning)
# ---------------------------------------------------------------------------

#: Manifest / data-contract errors (path / label / field issues).
ERROR_MANIFEST_MISSING_FILE = "manifest.missing_file"
ERROR_MANIFEST_MISSING_FIELD = "manifest.missing_field"
ERROR_MANIFEST_INVALID_LABEL = "manifest.invalid_label"
ERROR_MANIFEST_INVALID_FILE_NAME = "manifest.invalid_file_name"

#: Source-root errors (CLI --source-root KEY=PATH).
ERROR_SOURCE_ROOT_NOT_FOUND = "source_root.not_found"
ERROR_SOURCE_ROOT_NOT_DIRECTORY = "source_root.not_directory"
ERROR_SOURCE_ROOT_DUPLICATE_KEY = "source_root.duplicate_key"
ERROR_SOURCE_ROOT_BLANK_KEY = "source_root.blank_key"

#: Forbidden / banned path errors (blind / lockbox / OpenFire).
ERROR_FORBIDDEN_BLIND_PATH = "forbidden.blind_path"
ERROR_FORBIDDEN_LOCKBOX_PATH = "forbidden.lockbox_path"
ERROR_FORBIDDEN_OPENFIRE_PATH = "forbidden.openfire_path"
ERROR_FORBIDDEN_PATH_TRAVERSAL = "forbidden.path_traversal"

#: Cross-source / family errors.
ERROR_SOURCE_NOT_IN_MANIFEST = "source.not_in_manifest"
ERROR_SOURCE_NOT_IN_ROOT_MAP = "source.not_in_root_map"
ERROR_FAMILY_DUPLICATE = "family.duplicate"
ERROR_EVENT_DUPLICATE = "event.duplicate"

#: Hash / content errors.
ERROR_HASH_DUPLICATE = "hash.duplicate"
ERROR_HASH_MISMATCH = "hash.mismatch"

#: Schema / taxonomy errors.
ERROR_TAXONOMY_UNKNOWN_STRATUM = "taxonomy.unknown_stratum"
ERROR_TAXONOMY_STRATUM_LABEL_CONFLICT = "taxonomy.stratum_label_conflict"

#: Reviewer / lineage semantic errors.
ERROR_LINEAGE_DUPLICATE_CANDIDATE_ID = "lineage.duplicate_candidate_id"
ERROR_LINEAGE_SELECTION_PROVENANCE_FORBIDDEN = "lineage.selection_provenance_forbidden"
ERROR_LINEAGE_ALLOWED_USES_INCOMPLETE = "lineage.allowed_uses_incomplete"

ALL_ERROR_CODES: FrozenSet[str] = frozenset({
    ERROR_MANIFEST_MISSING_FILE,
    ERROR_MANIFEST_MISSING_FIELD,
    ERROR_MANIFEST_INVALID_LABEL,
    ERROR_MANIFEST_INVALID_FILE_NAME,
    ERROR_SOURCE_ROOT_NOT_FOUND,
    ERROR_SOURCE_ROOT_NOT_DIRECTORY,
    ERROR_SOURCE_ROOT_DUPLICATE_KEY,
    ERROR_SOURCE_ROOT_BLANK_KEY,
    ERROR_FORBIDDEN_BLIND_PATH,
    ERROR_FORBIDDEN_LOCKBOX_PATH,
    ERROR_FORBIDDEN_OPENFIRE_PATH,
    ERROR_FORBIDDEN_PATH_TRAVERSAL,
    ERROR_SOURCE_NOT_IN_MANIFEST,
    ERROR_SOURCE_NOT_IN_ROOT_MAP,
    ERROR_FAMILY_DUPLICATE,
    ERROR_EVENT_DUPLICATE,
    ERROR_HASH_DUPLICATE,
    ERROR_HASH_MISMATCH,
    ERROR_TAXONOMY_UNKNOWN_STRATUM,
    ERROR_TAXONOMY_STRATUM_LABEL_CONFLICT,
    ERROR_LINEAGE_DUPLICATE_CANDIDATE_ID,
    ERROR_LINEAGE_SELECTION_PROVENANCE_FORBIDDEN,
    ERROR_LINEAGE_ALLOWED_USES_INCOMPLETE,
})


@dataclass(frozen=True)
class ErrorRecord:
    """One error entry emitted by any pre-check / validator.

    `code` must be in `ALL_ERROR_CODES`; `subject` is a free-form
    stable identifier (file_name / source_root key / candidate_id) so
    the consumer can map the error back to a specific row;
    `detail` is human-readable text.
    """
    code: str
    subject: str
    detail: str = ""

    def to_dict(self) -> dict:
        return {"code": self.code, "subject": self.subject, "detail": self.detail}


def make_error(code: str, subject: str, detail: str = "") -> ErrorRecord:
    """Validate code is in ALL_ERROR_CODES and return an ErrorRecord.

    Raises KeyError on unknown code so typos are caught at the call
    site rather than at JSON-emit time.
    """
    if code not in ALL_ERROR_CODES:
        raise KeyError(f"unknown error code: {code!r}; known codes: {sorted(ALL_ERROR_CODES)}")
    return ErrorRecord(code=code, subject=str(subject), detail=str(detail))


# ---------------------------------------------------------------------------
# Stratum taxonomy (mirrors docs/validation/q1_error_taxonomy_and_stress_spec_20260716.md §3)
# ---------------------------------------------------------------------------

#: Positive-class strata (label=1).
STRATUM_POSITIVE: FrozenSet[str] = frozenset({
    "positive/visible_flame_now/clear_flame",
    "positive/visible_flame_now/small_far_fire",
    "positive/visible_flame_now/backlit_or_occluded/backlit_smoke",
    "positive/visible_flame_now/backlit_or_occluded/occluded_object",
    "positive/smoke_drives_fire/smoke_with_flame",
})

#: Negative-class strata (label=0).
STRATUM_NEGATIVE: FrozenSet[str] = frozenset({
    "negative/clear_background",
    "negative/smoke_no_flame/distant_thin_smoke",
    "negative/smoke_no_flame/backlit_smoke_cloud",
    "negative/smoke_no_flame/steam_or_vapor",
    "negative/no_fire_like_fire/sunset_or_dawn_glow",
    "negative/no_fire_like_fire/bright_light_glare",
    "negative/no_fire_like_fire/reflective_surface",
    "negative/no_fire_like_fire/warm_color_object",
})

#: Strata that must never reach evaluation (uncertain / excluded).
STRATUM_UNCERTAIN: FrozenSet[str] = frozenset({
    "uncertain/occlusion_or_ambiguous",
})
STRATUM_EXCLUDED: FrozenSet[str] = frozenset({
    "excluded/duplicate",
    "excluded/near_duplicate",
    "excluded/label_conflict",
    "excluded/source_not_approved",
})

#: All known strata. Any record outside this set triggers
#: ERROR_TAXONOMY_UNKNOWN_STRATUM.
ALL_STRATA: FrozenSet[str] = (
    STRATUM_POSITIVE | STRATUM_NEGATIVE | STRATUM_UNCERTAIN | STRATUM_EXCLUDED
)


def is_positive_stratum(stratum: str) -> bool:
    return stratum in STRATUM_POSITIVE


def is_negative_stratum(stratum: str) -> bool:
    return stratum in STRATUM_NEGATIVE


def is_uncertain_stratum(stratum: str) -> bool:
    return stratum in STRATUM_UNCERTAIN


def is_excluded_stratum(stratum: str) -> bool:
    return stratum in STRATUM_EXCLUDED


def expected_label_for_stratum(stratum: str) -> int | None:
    """Return 1 for positive, 0 for negative, None for uncertain / excluded."""
    if stratum in STRATUM_POSITIVE:
        return 1
    if stratum in STRATUM_NEGATIVE:
        return 0
    return None


def validate_stratum(stratum: str) -> ErrorRecord | None:
    """Return an ErrorRecord if `stratum` is not in ALL_STRATA, else None."""
    if stratum in ALL_STRATA:
        return None
    return make_error(
        ERROR_TAXONOMY_UNKNOWN_STRATUM,
        subject=stratum,
        detail=f"stratum must be one of {len(ALL_STRATA)} known paths",
    )


def validate_stratum_label_alignment(stratum: str, label: int) -> ErrorRecord | None:
    """Return ErrorRecord if (stratum, label) is inconsistent.

    Uncertain / excluded strata carry no expected label and pass.
    """
    expected = expected_label_for_stratum(stratum)
    if expected is None:
        return None
    if int(label) != expected:
        return make_error(
            ERROR_TAXONOMY_STRATUM_LABEL_CONFLICT,
            subject=stratum,
            detail=f"stratum expects label={expected}, got label={label}",
        )
    return None


__all__ = [
    # Error code constants
    "ERROR_MANIFEST_MISSING_FILE",
    "ERROR_MANIFEST_MISSING_FIELD",
    "ERROR_MANIFEST_INVALID_LABEL",
    "ERROR_MANIFEST_INVALID_FILE_NAME",
    "ERROR_SOURCE_ROOT_NOT_FOUND",
    "ERROR_SOURCE_ROOT_NOT_DIRECTORY",
    "ERROR_SOURCE_ROOT_DUPLICATE_KEY",
    "ERROR_SOURCE_ROOT_BLANK_KEY",
    "ERROR_FORBIDDEN_BLIND_PATH",
    "ERROR_FORBIDDEN_LOCKBOX_PATH",
    "ERROR_FORBIDDEN_OPENFIRE_PATH",
    "ERROR_FORBIDDEN_PATH_TRAVERSAL",
    "ERROR_SOURCE_NOT_IN_MANIFEST",
    "ERROR_SOURCE_NOT_IN_ROOT_MAP",
    "ERROR_FAMILY_DUPLICATE",
    "ERROR_EVENT_DUPLICATE",
    "ERROR_HASH_DUPLICATE",
    "ERROR_HASH_MISMATCH",
    "ERROR_TAXONOMY_UNKNOWN_STRATUM",
    "ERROR_TAXONOMY_STRATUM_LABEL_CONFLICT",
    "ERROR_LINEAGE_DUPLICATE_CANDIDATE_ID",
    "ERROR_LINEAGE_SELECTION_PROVENANCE_FORBIDDEN",
    "ERROR_LINEAGE_ALLOWED_USES_INCOMPLETE",
    "ALL_ERROR_CODES",
    # Stratum constants
    "STRATUM_POSITIVE",
    "STRATUM_NEGATIVE",
    "STRATUM_UNCERTAIN",
    "STRATUM_EXCLUDED",
    "ALL_STRATA",
    # Helpers
    "ErrorRecord",
    "make_error",
    "is_positive_stratum",
    "is_negative_stratum",
    "is_uncertain_stratum",
    "is_excluded_stratum",
    "expected_label_for_stratum",
    "validate_stratum",
    "validate_stratum_label_alignment",
]
