"""Explicit reuse bridge for the single accepted visual probability source.

Reuse is never implied by a matching column name: the bridge binds the visual CSV, its
original merge receipt, the accepted V_official JSON, and recomputes the V_official
labels at its frozen threshold to prove the selected column is exactly the accepted one.
"""
from __future__ import annotations

import csv
from pathlib import Path

from .common import (
    InputError,
    TEST_COUNT,
    V_OFFICIAL_EXPECTED_POSITIVE,
    V_OFFICIAL_JSON,
    V_OFFICIAL_JSON_SHA256,
    V_OFFICIAL_THRESHOLD_DECIMAL,
    VISUAL_CSV,
    VISUAL_CSV_COLUMNS,
    VISUAL_CSV_SHA256,
    VISUAL_RECEIPT,
    VISUAL_RECEIPT_SHA256,
    read_json,
    sha256_file,
)


def load_visual_scores(expected_names: list[str]) -> tuple[dict[str, float], dict]:
    """Read the frozen visual CSV; return (name -> old_visual_score, evidence)."""
    actual = sha256_file(VISUAL_CSV)
    if actual != VISUAL_CSV_SHA256:
        raise InputError(f"visual csv sha mismatch: {actual}")
    receipt_actual = sha256_file(VISUAL_RECEIPT)
    if receipt_actual != VISUAL_RECEIPT_SHA256:
        raise InputError(f"visual merge receipt sha mismatch: {receipt_actual}")

    scores: dict[str, float] = {}
    with VISUAL_CSV.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != VISUAL_CSV_COLUMNS:
            raise InputError(f"visual csv columns drift: {reader.fieldnames}")
        for row in reader:
            name = row["file_name"]
            if name in scores:
                raise InputError(f"duplicate visual row: {name}")
            value = float(row["old_visual_score"])
            if not (value == value) or value in (float("inf"), float("-inf")):
                raise InputError(f"non-finite visual score for {name}")
            if not 0.0 <= value <= 1.0:
                raise InputError(f"visual score outside [0,1] for {name}: {value}")
            scores[name] = value
    if len(scores) != TEST_COUNT:
        raise InputError(f"visual csv row count drift: {len(scores)}")
    if set(scores) != set(expected_names):
        missing = sorted(set(expected_names) - set(scores))[:5]
        extra = sorted(set(scores) - set(expected_names))[:5]
        raise InputError(f"visual csv member set differs: missing={missing} extra={extra}")

    # V_official recompute from the same column must reproduce the accepted JSON exactly.
    threshold = float(V_OFFICIAL_THRESHOLD_DECIMAL)
    recomputed = {name: int(scores[name] >= threshold) for name in expected_names}
    positive = sum(recomputed.values())
    accepted_sha = sha256_file(V_OFFICIAL_JSON)
    if accepted_sha != V_OFFICIAL_JSON_SHA256:
        raise InputError(f"accepted V_official json sha mismatch: {accepted_sha}")
    accepted = read_json(V_OFFICIAL_JSON)
    if set(accepted) != set(expected_names):
        raise InputError("accepted V_official member set differs from the formal member set")
    differing = [name for name in expected_names if int(accepted[name]) != recomputed[name]]
    if differing:
        raise InputError(f"V_official recompute disagrees with the accepted json: {differing[:5]}")
    if positive != V_OFFICIAL_EXPECTED_POSITIVE:
        raise InputError(f"V_official recompute positive drift: {positive}")

    evidence = {
        "visual_csv": str(VISUAL_CSV),
        "visual_csv_sha256": actual,
        "visual_merge_receipt": str(VISUAL_RECEIPT),
        "visual_merge_receipt_sha256": receipt_actual,
        "selected_column": "old_visual_score",
        "rows": len(scores),
        "v_official_threshold_decimal": V_OFFICIAL_THRESHOLD_DECIMAL,
        "v_official_recomputed_positive": positive,
        "v_official_accepted_json": str(V_OFFICIAL_JSON),
        "v_official_accepted_json_sha256": accepted_sha,
        "v_official_label_differences_vs_accepted": 0,
    }
    return scores, evidence


def load_a31_visual_scores(a31_names: list[str]) -> tuple[dict[str, float], dict]:
    """A31 engineering visual projection from the recorded A31 visual table."""
    from .common import A31_VISUAL_CSV, A31_VISUAL_CSV_SHA256

    actual = sha256_file(A31_VISUAL_CSV)
    if actual != A31_VISUAL_CSV_SHA256:
        raise InputError(f"A31 visual csv sha mismatch: {actual}")
    scores: dict[str, float] = {}
    with A31_VISUAL_CSV.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != VISUAL_CSV_COLUMNS:
            raise InputError(f"A31 visual csv columns drift: {reader.fieldnames}")
        for row in reader:
            name = row["file_name"]
            value = float(row["old_visual_score"])
            if name in scores:
                raise InputError(f"duplicate A31 visual row: {name}")
            if not (0.0 <= value <= 1.0):
                raise InputError(f"A31 visual score outside [0,1] for {name}")
            scores[name] = value
    if set(scores) != set(a31_names):
        raise InputError("A31 visual csv member set differs from the A31 plan")
    return scores, {"a31_visual_csv": str(A31_VISUAL_CSV), "a31_visual_csv_sha256": actual,
                    "rows": len(scores), "selected_column": "old_visual_score"}
