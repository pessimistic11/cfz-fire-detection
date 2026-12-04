"""P2 derive stage: the single fixed-threshold F label map as the official JSON.

The threshold is the frozen decimal from the sealed protocol; there is no override flag.
The JSON is validated on read-back by the official strict validator, and deduplicated
against every previously submitted / known map.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .common import (
    CONDITIONAL_DO_NOT_RECOMMEND_AT,
    CONDITIONAL_P_UPPER,
    PREVIOUS_SUBMISSIONS,
    SCOPE,
    TEST_COUNT,
    THRESHOLD_DECIMAL,
    StateError,
    ensure_dir,
    object_sha,
    read_json,
    sha256_file,
    utc_now,
    write_json,
    write_stage_state,
    write_text_atomic,
)
from .prepare_stage import load_members
from .score_stage import MERGED_CSV_NAME, MERGED_COLUMNS

CANDIDATE_ID = "F_official"


def _load_merged(run_root: Path, members_identity: dict) -> tuple[dict[str, dict], str, str]:
    merged_dir = run_root / "merged"
    receipt = read_json(merged_dir / "merged_receipt_20261016.json")
    if receipt.get("state") != "VERIFIED":
        raise StateError("merged stage is not VERIFIED")
    csv_path = merged_dir / MERGED_CSV_NAME
    actual_sha = sha256_file(csv_path)
    if actual_sha != receipt["csv_sha256"]:
        raise StateError("merged csv sha drift")
    rows: dict[str, dict] = {}
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != MERGED_COLUMNS:
            raise StateError(f"merged csv columns drift: {reader.fieldnames}")
        for row in reader:
            name = row["file_name"]
            if name in rows:
                raise StateError(f"duplicate merged row: {name}")
            s21, s22, s23 = (float(row["YN_seed20260721"]), float(row["YN_seed20260722"]),
                             float(row["YN_seed20260723"]))
            yn_mean = sum([s21, s22, s23]) / 3.0
            if repr(yn_mean) != row["yn_mean"]:
                raise StateError(f"merged yn_mean drift for {name}")
            visual = float(row["old_visual_score"])
            f_score = (yn_mean + visual) / 2.0
            if repr(f_score) != row["F_score"]:
                raise StateError(f"merged F_score drift for {name}")
            if int(row["label"]) != int(f_score >= float(THRESHOLD_DECIMAL)):
                raise StateError(f"merged label drift for {name}")
            rows[name] = row
    expected = [rec["file_name"] for rec in members_identity["records"]]
    if list(rows) != expected:
        raise StateError("merged row order differs from the frozen member order")
    if len(rows) != TEST_COUNT:
        raise StateError("merged row count drift")
    return rows, actual_sha, receipt["receipt_sha256"]


def run_derive(run_root: Path) -> dict:
    run_root = Path(run_root)
    members_identity, _ = load_members(run_root)
    expected_names = [rec["file_name"] for rec in members_identity["records"]]
    rows, csv_sha, merged_receipt_sha = _load_merged(run_root, members_identity)

    threshold = float(THRESHOLD_DECIMAL)
    labels = {name: int(float(rows[name]["F_score"]) >= threshold) for name in expected_names}
    positive = sum(labels.values())

    candidates_dir = ensure_dir(run_root / "candidates")
    json_path = candidates_dir / f"{CANDIDATE_ID}_20261016.json"
    if json_path.exists():
        raise StateError(f"candidate json already exists: {json_path}")
    write_text_atomic(json_path, json.dumps(labels, ensure_ascii=False, indent=2) + "\n")
    json_sha = sha256_file(json_path)

    # official strict validator on read-back
    import sys

    project_root = str(Path(__file__).resolve().parents[2])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    from scripts.school_selection.official_json import read_submission, validate_submission

    validated = validate_submission(read_submission(json_path), expected_names)
    if len(validated) != TEST_COUNT or sum(validated.values()) != positive:
        raise StateError("official validator result drift")

    dedup = {}
    for item in PREVIOUS_SUBMISSIONS:
        path = Path(item["path"])
        file_sha = sha256_file(path)
        if item["sha256"] is not None and file_sha != item["sha256"]:
            raise StateError(f"previous submission sha drift: {item['candidate']}")
        other = json.loads(path.read_text(encoding="utf-8-sig"))
        if set(other) != set(expected_names):
            raise StateError(f"previous submission {item['candidate']} member set differs")
        diff = sum(1 for name in expected_names if int(other[name]) != labels[name])
        fire_only_new = sum(1 for name in expected_names if labels[name] == 1 and int(other[name]) == 0)
        dedup[item["candidate"]] = {
            "path": str(path), "sha256": file_sha, "submitted": item["submitted"],
            "official_f1_displayed": item.get("official_F1_displayed"),
            "differing_positions": diff, "identical": diff == 0,
            "fire_in_F_official_only": fire_only_new,
            "fire_in_previous_only": diff - fire_only_new,
        }

    screening = {
        "conditional_P_upper": CONDITIONAL_P_UPPER,
        "bound_formula": "F1 <= 2*P_upper/(P_upper + predicted_positive)",
        "predicted_positive": positive,
        "bound_value": 2 * CONDITIONAL_P_UPPER / (CONDITIONAL_P_UPPER + positive) if positive else None,
        "do_not_recommend_if_positive_at_least": CONDITIONAL_DO_NOT_RECOMMEND_AT,
        "do_not_recommend": positive >= CONDITIONAL_DO_NOT_RECOMMEND_AT,
        "identical_to_any_submitted": any(v["identical"] and v["submitted"] for v in dedup.values()),
        "note": "engineering screening only; the theoretical bound is not an actual score and is never used for threshold search",
    }

    receipt = {
        "schema_version": 1,
        "scope": f"{SCOPE}_derive",
        "created_at_utc": utc_now(),
        "state": "DERIVED",
        "candidate": CANDIDATE_ID,
        "threshold_decimal": THRESHOLD_DECIMAL,
        "json": str(json_path),
        "json_sha256": json_sha,
        "positive": positive,
        "negative": TEST_COUNT - positive,
        "merged_csv": str(run_root / "merged" / MERGED_CSV_NAME),
        "merged_csv_sha256": csv_sha,
        "merged_receipt_sha256": merged_receipt_sha,
        "members_sha256": members_identity["members_sha256"],
        "dedup": dedup,
        "screening": screening,
        "notes": [
            "The arithmetic is the frozen recipe: plain sum / 3.0 then equal-weight fusion; no rounding before comparison.",
            "Counts are label-map change counts, not F1; no label was adjusted by hand.",
        ],
    }
    receipt["receipt_sha256"] = object_sha(receipt)
    write_json(candidates_dir / "derive_receipt_20261016.json", receipt)
    write_stage_state(run_root, "candidates", "DERIVED",
                      {"json_sha256": json_sha, "positive": positive})
    return receipt
