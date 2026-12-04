"""P3 derive stage: CPU derivation of the three fixed-threshold label maps.

No arbitrary ``--threshold`` override: the three decimal strings come from the sealed
protocol.  Outputs are strict ``{file_name: 0|1}`` JSON objects in the original
submission format, validated with the original strict validator on read-back.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .common import (
    PREVIOUS_SUBMISSIONS,
    SCOPE,
    SUBMISSION_ORDER,
    THRESHOLD_DECIMALS,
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
from .labels import label_of, threshold_value, validate_seed_score
from .prepare_stage import load_members
from .score_stage import MERGED_CSV_NAME




def _load_merged(run_root: Path, members_identity: dict) -> tuple[dict[str, float], dict[str, int]]:
    merged_dir = Path(run_root) / "merged"
    receipt = read_json(merged_dir / "merged_receipt_20261016.json")
    if receipt.get("state") != "VERIFIED":
        raise StateError("merged stage is not VERIFIED")
    csv_path = merged_dir / MERGED_CSV_NAME
    actual_sha = sha256_file(csv_path)
    if actual_sha != receipt["csv_sha256"]:
        raise StateError("merged csv sha drift")
    ensemble: dict[str, float] = {}
    seed_columns: dict[int, dict[str, float]] = {20260721: {}, 20260722: {}, 20260723: {}}
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != ("file_name", "image_sha256", "seed20260721", "seed20260722", "seed20260723", "ensemble_score"):
            raise StateError(f"merged csv columns drift: {reader.fieldnames}")
        for row in reader:
            name = row["file_name"]
            if name in ensemble:
                raise StateError(f"duplicate merged row: {name}")
            seed_scores = [
                validate_seed_score(float(row[f"seed{seed}"]), where=f"(merged {name})")
                for seed in (20260721, 20260722, 20260723)
            ]
            import math

            recomputed = math.fsum(seed_scores) / 3.0
            recorded = float(row["ensemble_score"])
            if recomputed != recorded:
                raise StateError(f"merged ensemble mismatch for {name}: {recomputed} != {recorded}")
            ensemble[name] = recorded
            for seed, value in zip((20260721, 20260722, 20260723), seed_scores):
                seed_columns[seed][name] = value
    expected = [m["file_name"] for m in members_identity["records"]]
    if list(ensemble) != expected:
        raise StateError("merged row order differs from the frozen member order")
    counts = {"rows": len(ensemble)}
    return ensemble, counts


def _official_write(path: Path, labels: dict[str, int]) -> None:
    write_text_atomic(path, json.dumps(labels, ensure_ascii=False, indent=2) + "\n")


def _validate_with_official(run_root: Path, path: Path, expected_names: list[str]) -> dict:
    import sys

    project_root = str(Path(__file__).resolve().parents[2])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    from scripts.school_selection.official_json import read_submission, validate_submission

    submission = read_submission(path)
    validated = validate_submission(submission, expected_names)
    return {"members": len(validated), "positive": sum(validated.values())}


def run_derive(run_root: Path) -> dict:
    run_root = Path(run_root)
    members_identity, _ = load_members(run_root)
    expected_names = [m["file_name"] for m in members_identity["records"]]
    ensemble, counts = _load_merged(run_root, members_identity)

    previous_maps = {}
    for item in PREVIOUS_SUBMISSIONS:
        path = Path(item["path"])
        if sha256_file(path) != item["sha256"]:
            raise StateError(f"previous submission sha drift: {path}")
        previous_maps[item["candidate"]] = json.loads(path.read_text(encoding="utf-8-sig"))

    candidates_dir = ensure_dir(run_root / "candidates")
    results = {}
    for candidate_id in SUBMISSION_ORDER:
        threshold = threshold_value(candidate_id)
        labels = {name: label_of(ensemble[name], threshold) for name in expected_names}
        candidate_dir = ensure_dir(candidates_dir / candidate_id)
        json_path = candidate_dir / f"{candidate_id}_20261016.json"
        if json_path.exists():
            raise StateError(f"candidate json already exists: {json_path}")
        _official_write(json_path, labels)
        validated = _validate_with_official(run_root, json_path, expected_names)
        results[candidate_id] = {
            "candidate": candidate_id,
            "threshold_decimal": THRESHOLD_DECIMALS[candidate_id],
            "threshold_double": threshold,
            "json": str(json_path),
            "json_sha256": sha256_file(json_path),
            "positive": validated["positive"],
            "negative": validated["members"] - validated["positive"],
            "labels": labels,
        }

    base_labels = results["N3_BASE"]["labels"]
    for candidate_id in SUBMISSION_ORDER:
        labels = results[candidate_id]["labels"]
        delta_vs_base = sum(1 for name in expected_names if labels[name] != base_labels[name])
        dedup_previous = {}
        for previous_id, previous_labels in previous_maps.items():
            if set(previous_labels) != set(expected_names):
                raise StateError(f"previous submission {previous_id} member set differs from the 5313 set")
            differing = sum(1 for name in expected_names if int(previous_labels[name]) != labels[name])
            dedup_previous[previous_id] = {
                "differing_positions": differing,
                "identical": differing == 0,
            }
        results[candidate_id]["changes_vs_N3_BASE"] = delta_vs_base
        results[candidate_id]["dedup_vs_previous_submissions"] = dedup_previous
        del results[candidate_id]["labels"]

    pairwise = {}
    for left in SUBMISSION_ORDER:
        for right in SUBMISSION_ORDER:
            if left < right:
                left_labels = json.loads(Path(results[left]["json"]).read_text(encoding="utf-8"))
                right_labels = json.loads(Path(results[right]["json"]).read_text(encoding="utf-8"))
                differing = sum(1 for name in expected_names if left_labels[name] != right_labels[name])
                pairwise[f"{left}_vs_{right}"] = {"differing_positions": differing, "identical": differing == 0}

    receipt = {
        "schema_version": 1,
        "scope": f"{SCOPE}_derive",
        "created_at_utc": utc_now(),
        "state": "DERIVED",
        "rows": counts["rows"],
        "member_identity_sha256": members_identity["member_identity_sha256"],
        "candidates": {key: value for key, value in results.items()},
        "pairwise_dedup": pairwise,
        "previous_submission_shas": {item["candidate"]: item["sha256"] for item in PREVIOUS_SUBMISSIONS},
        "notes": [
            "Counts are label-map change counts, not F1; thresholds were fixed before N3 scoring.",
            "A version identical to a previously submitted map would occupy no submission slot.",
        ],
    }
    receipt["receipt_sha256"] = object_sha(receipt)
    write_json(candidates_dir / "derive_receipt_20261016.json", receipt)
    write_stage_state(run_root, "candidates", "DERIVED", {
        "candidates": {key: {"json_sha256": value["json_sha256"], "positive": value["positive"]} for key, value in results.items()},
    })
    return receipt
