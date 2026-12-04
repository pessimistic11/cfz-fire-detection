"""Tests for scripts/error_taxonomy.py — unified error taxonomy module.

Covers:
  * ALL_ERROR_CODES is non-empty and the constants in the module
    are a subset;
  * make_error validates code membership;
  * STRATUM_POSITIVE / STRATUM_NEGATIVE / STRATUM_UNCERTAIN /
    STRATUM_EXCLUDED are non-overlapping and exhaust the
    ALL_STRATA frozenset;
  * expected_label_for_stratum returns 1 / 0 / None consistently
    with the leaf-bucket definitions;
  * validate_stratum rejects unknown strata and accepts every
    constant in ALL_STRATA;
  * validate_stratum_label_alignment enforces (stratum, label)
    consistency for positive / negative strata, and tolerates
    uncertain / excluded.
"""
from __future__ import annotations

import pytest

from scripts.error_taxonomy import (
    ALL_ERROR_CODES,
    ALL_STRATA,
    ERROR_TAXONOMY_UNKNOWN_STRATUM,
    ERROR_TAXONOMY_STRATUM_LABEL_CONFLICT,
    STRATUM_NEGATIVE,
    STRATUM_EXCLUDED,
    STRATUM_POSITIVE,
    STRATUM_UNCERTAIN,
    ErrorRecord,
    expected_label_for_stratum,
    is_excluded_stratum,
    is_negative_stratum,
    is_positive_stratum,
    is_uncertain_stratum,
    make_error,
    validate_stratum,
    validate_stratum_label_alignment,
)


def test_all_error_codes_is_nonempty_and_constants_resolve():
    assert ALL_ERROR_CODES
    # Spot-check: the two constants used by validate_stratum must be in the set.
    assert ERROR_TAXONOMY_UNKNOWN_STRATUM in ALL_ERROR_CODES
    assert ERROR_TAXONOMY_STRATUM_LABEL_CONFLICT in ALL_ERROR_CODES


def test_make_error_rejects_unknown_code():
    with pytest.raises(KeyError):
        make_error("not.a.real.code", "subject")


def test_make_error_builds_error_record():
    rec = make_error(ERROR_TAXONOMY_UNKNOWN_STRATUM, "foo", "bar")
    assert rec.code == ERROR_TAXONOMY_UNKNOWN_STRATUM
    assert rec.subject == "foo"
    assert rec.detail == "bar"
    assert rec.to_dict() == {
        "code": ERROR_TAXONOMY_UNKNOWN_STRATUM,
        "subject": "foo",
        "detail": "bar",
    }


def test_stratum_sets_are_disjoint_and_exhaust_all_strata():
    positive = set(STRATUM_POSITIVE)
    negative = set(STRATUM_NEGATIVE)
    uncertain = set(STRATUM_UNCERTAIN)
    excluded = set(STRATUM_EXCLUDED)

    # No overlap
    assert positive & negative == set()
    assert positive & uncertain == set()
    assert positive & excluded == set()
    assert negative & uncertain == set()
    assert negative & excluded == set()
    assert uncertain & excluded == set()

    # Union equals ALL_STRATA
    assert positive | negative | uncertain | excluded == set(ALL_STRATA)


def test_expected_label_for_stratum():
    for stratum in STRATUM_POSITIVE:
        assert expected_label_for_stratum(stratum) == 1
    for stratum in STRATUM_NEGATIVE:
        assert expected_label_for_stratum(stratum) == 0
    for stratum in STRATUM_UNCERTAIN | STRATUM_EXCLUDED:
        assert expected_label_for_stratum(stratum) is None


def test_is_predicate_functions_partition_all_strata():
    """Every stratum must satisfy exactly one is_* predicate."""
    for stratum in ALL_STRATA:
        flags = [
            is_positive_stratum(stratum),
            is_negative_stratum(stratum),
            is_uncertain_stratum(stratum),
            is_excluded_stratum(stratum),
        ]
        assert sum(flags) == 1, f"stratum={stratum!r} has flags={flags}"


def test_validate_stratum_accepts_every_known_stratum():
    for stratum in ALL_STRATA:
        assert validate_stratum(stratum) is None


def test_validate_stratum_rejects_unknown_stratum():
    err = validate_stratum("positive/visible_flame_now/imaginary_subtype")
    assert isinstance(err, ErrorRecord)
    assert err.code == ERROR_TAXONOMY_UNKNOWN_STRATUM
    assert "positive/visible_flame_now/imaginary_subtype" in err.subject


def test_validate_stratum_rejects_freeform_string():
    err = validate_stratum("not_a_real_stratum")
    assert err is not None
    assert err.code == ERROR_TAXONOMY_UNKNOWN_STRATUM


def test_validate_stratum_label_alignment_positive_requires_label_1():
    for stratum in STRATUM_POSITIVE:
        err = validate_stratum_label_alignment(stratum, 0)
        assert isinstance(err, ErrorRecord)
        assert err.code == ERROR_TAXONOMY_STRATUM_LABEL_CONFLICT
        assert "label=1" in err.detail
        assert validate_stratum_label_alignment(stratum, 1) is None


def test_validate_stratum_label_alignment_negative_requires_label_0():
    for stratum in STRATUM_NEGATIVE:
        err = validate_stratum_label_alignment(stratum, 1)
        assert isinstance(err, ErrorRecord)
        assert err.code == ERROR_TAXONOMY_STRATUM_LABEL_CONFLICT
        assert "label=0" in err.detail
        assert validate_stratum_label_alignment(stratum, 0) is None


def test_validate_stratum_label_alignment_uncertain_and_excluded_tolerate_any_label():
    for stratum in STRATUM_UNCERTAIN | STRATUM_EXCLUDED:
        assert validate_stratum_label_alignment(stratum, 0) is None
        assert validate_stratum_label_alignment(stratum, 1) is None


def test_validate_stratum_label_alignment_unknown_stratum_uses_expected_None():
    """If the stratum is not in ALL_STRATA, expected_label is None and
    validate_stratum_label_alignment passes silently. Callers must run
    validate_stratum first to catch unknown strata."""
    assert validate_stratum_label_alignment("imaginary/stratum", 0) is None
    assert validate_stratum_label_alignment("imaginary/stratum", 1) is None
