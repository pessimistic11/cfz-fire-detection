"""Threshold arithmetic and strict label-map contracts (pure functions, no filesystem).

Frozen rules (protocol_20261016.json):
- per-seed image score = max confidence of retained fire boxes, or 0 when no boxes;
- ensemble score = ``math.fsum(seed_scores) / 3.0`` in seed order 20260721/22/23;
- label = ``int(unrounded_ensemble_score >= float(value_decimal))``;
- scores are never rounded before comparison; ``score == threshold`` is label 1.
"""
from __future__ import annotations

import math
from typing import Iterable, Mapping

from .common import THRESHOLD_DECIMALS, THRESHOLD_IDS, InputError, StateError

_EPS = 0.0


def threshold_value(candidate_id: str) -> float:
    """The exact double the frozen decimal string parses to."""
    if candidate_id not in THRESHOLD_DECIMALS:
        raise InputError(f"unknown candidate id: {candidate_id}")
    return float(THRESHOLD_DECIMALS[candidate_id])


def thresholds() -> dict[str, float]:
    return {candidate_id: threshold_value(candidate_id) for candidate_id in THRESHOLD_IDS}


def validate_seed_score(score: object, *, where: str = "") -> float:
    """Scores must be finite floats in [0, 1]; bools and non-finite values are rejected."""
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise StateError(f"non-numeric score {score!r} {where}")
    value = float(score)
    if not math.isfinite(value):
        raise StateError(f"non-finite score {value!r} {where}")
    if not 0.0 <= value <= 1.0:
        raise StateError(f"score out of [0,1]: {value!r} {where}")
    return value


def ensemble_score(seed_scores: Iterable[float]) -> float:
    """``math.fsum(seed_scores) / 3.0`` with exactly three validated scores."""
    values = [validate_seed_score(score) for score in seed_scores]
    if len(values) != 3:
        raise StateError(f"ensemble requires exactly three seed scores, got {len(values)}")
    result = math.fsum(values) / 3.0
    if not math.isfinite(result):
        raise StateError("non-finite ensemble score")
    return result


def label_of(score: float, threshold: float) -> int:
    """Frozen decision rule: int(score >= threshold); equality is positive."""
    value = validate_seed_score(score)
    threshold_value_ = float(threshold)
    if not math.isfinite(threshold_value_):
        raise StateError("non-finite threshold")
    return int(value >= threshold_value_)


def labels_for_candidate(
    ensemble_scores: Mapping[str, float],
    candidate_id: str,
    order: Iterable[str],
) -> dict[str, int]:
    """Derive one candidate label map in the frozen member order."""
    threshold = threshold_value(candidate_id)
    result: dict[str, int] = {}
    for name in order:
        if name not in ensemble_scores:
            raise StateError(f"missing ensemble score for {name}")
        result[name] = label_of(ensemble_scores[name], threshold)
    if len(result) != len(ensemble_scores):
        raise StateError("ensemble score set and member order disagree")
    return result


def strict_labels(
    labels: Mapping[str, object],
    expected_names: Iterable[str],
    *,
    source: str,
) -> dict[str, int]:
    """Validate a filename -> 0/1 mapping against the frozen member set (strict ints only)."""
    expected = list(expected_names)
    if not expected:
        raise StateError("expected member list is empty")
    expected_set = set(expected)
    if len(expected_set) != len(expected):
        raise StateError("expected member list contains duplicates")
    actual = set(labels)
    missing = sorted(expected_set - actual)
    extra = sorted(actual - expected_set)
    if missing or extra:
        raise StateError(f"{source}: filename mismatch missing={missing[:5]} extra={extra[:5]}")
    for name, value in labels.items():
        if type(value) is not int or value not in (0, 1):
            raise StateError(f"{source}: value for {name} must be int 0/1, got {value!r}")
    return {name: int(labels[name]) for name in expected}


def boundary_checks(candidate_id: str) -> list[dict]:
    """Deterministic boundary checks for the frozen decision rule (used by receipts/tests)."""
    threshold = threshold_value(candidate_id)
    below = math.nextafter(threshold, -math.inf)
    above = math.nextafter(threshold, math.inf)
    return [
        {"case": "below_nextafter", "score": below, "label": label_of(below, threshold), "expected": 0},
        {"case": "exact_threshold", "score": threshold, "label": label_of(threshold, threshold), "expected": 1},
        {"case": "above_nextafter", "score": above, "label": label_of(above, threshold), "expected": 1},
        {"case": "zero", "score": 0.0, "label": label_of(0.0, threshold), "expected": 0},
        {"case": "one", "score": 1.0, "label": label_of(1.0, threshold), "expected": 1},
    ]


def check_boundaries(candidate_id: str) -> None:
    for item in boundary_checks(candidate_id):
        if item["label"] != item["expected"]:
            raise StateError(f"boundary check failed for {candidate_id}: {item}")


def recheck_json_no_duplicate_keys(path) -> None:
    """Original strict-JSON duplicate-key rejection (mirrors official_json.read_submission)."""
    import json
    from pathlib import Path

    def _reject_duplicate_keys(pairs):
        seen: dict = {}
        for key, value in pairs:
            if key in seen:
                raise ValueError(f"duplicate JSON key: {key}")
            seen[key] = value
        return seen

    json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=_reject_duplicate_keys)
