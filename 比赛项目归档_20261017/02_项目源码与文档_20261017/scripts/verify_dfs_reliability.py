"""Independently verify the frozen DFS Stage-A audit artifacts."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.n3_prepare_grouped_oof import sha256_file
from scripts.prepare_dfs_reliability import BKTree, PHASH_THRESHOLD, _write_csv, _write_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT_ROOT / "data" / "dfs_reliability_20260829"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify(root: Path, *, verify_raw_hashes: bool = True) -> dict[str, object]:
    root = root.resolve()
    summary = json.loads((root / "audit_summary.json").read_text(encoding="utf-8"))
    manifest_dir = root / "manifests"
    checks: dict[str, bool] = {}
    details: dict[str, object] = {}

    manifest_hash_results: dict[str, bool] = {}
    for name, expected in summary["manifest_sha256"].items():
        path = manifest_dir / name
        manifest_hash_results[name] = path.is_file() and sha256_file(path) == expected
    checks["manifest_sha256"] = all(manifest_hash_results.values())
    details["manifest_sha256"] = manifest_hash_results

    raw_inventory = read_csv(manifest_dir / "raw_file_inventory.csv")
    raw_root = Path(summary["raw_root"])
    raw_missing = raw_size_mismatch = raw_hash_mismatch = 0
    for index, row in enumerate(raw_inventory, start=1):
        path = raw_root / row["relative_path"]
        if not path.is_file():
            raw_missing += 1
            continue
        if path.stat().st_size != int(row["bytes"]):
            raw_size_mismatch += 1
        if verify_raw_hashes and sha256_file(path) != row["sha256"]:
            raw_hash_mismatch += 1
        if index % 2500 == 0:
            print(json.dumps({"stage": "verify_raw_inventory", "done": index, "total": len(raw_inventory)}), flush=True)
    checks["raw_inventory"] = raw_missing == raw_size_mismatch == raw_hash_mismatch == 0
    details["raw_inventory"] = {
        "members": len(raw_inventory),
        "missing": raw_missing,
        "size_mismatch": raw_size_mismatch,
        "sha256_mismatch": raw_hash_mismatch,
        "sha256_checked": verify_raw_hashes,
    }

    audit = read_csv(manifest_dir / "dfs_all_audit.csv")
    duplicates = read_csv(manifest_dir / "exact_duplicate_groups.csv")
    components = read_csv(manifest_dir / "perceptual_components.csv")
    overlaps = read_csv(manifest_dir / "official_near_overlap.csv")
    conflicts = read_csv(manifest_dir / "annotation_conflicts.csv")
    quarantine = read_csv(manifest_dir / "quarantine.csv")
    review = read_csv(manifest_dir / "negative_review.csv")
    train = read_csv(manifest_dir / "dfs_negative_train_pool.csv")
    stress = read_csv(manifest_dir / "dfs_negative_stress_holdout.csv")

    expected = summary["counts"]
    count_checks = {
        "audit_rows": len(audit) == int(expected["images"]),
        "exact_unique": len({row["sha256"] for row in audit}) == int(expected["exact_unique"]),
        "duplicate_copies": len(audit) - len({row["sha256"] for row in audit}) == int(expected["exact_duplicate_copies"]),
        "duplicate_groups": len({row["exact_group_id"] for row in duplicates}) == int(expected["exact_duplicate_groups"]),
        "class_conflicts": len(conflicts) == int(expected["exact_class_set_conflict_groups"]),
        "binary_conflicts": sum(int(row["quarantine_required"]) for row in conflicts) == int(expected["exact_binary_label_conflict_groups"]),
        "negative_review": len(review) == int(expected["deduplicated_candidate_negatives"]),
        "negative_union": len(train) + len(stress) == len(review),
        "quarantine": len(quarantine) == int(expected["quarantine_rows_all_copies"]),
        "overlap_raw": len({row["dfs_file_name"] for row in overlaps}) == int(expected["official_near_overlap_raw_files"]),
        "overlap_unique": len({row["dfs_sha256"] for row in overlaps}) == int(expected["official_near_overlap_exact_unique"]),
    }
    checks["counts"] = all(count_checks.values())
    details["counts"] = count_checks

    train_sha = {row["sha256"] for row in train}
    stress_sha = {row["sha256"] for row in stress}
    train_components = {row["component_id"] for row in train}
    stress_components = {row["component_id"] for row in stress}
    stress_tree = BKTree()
    for index, row in enumerate(stress):
        stress_tree.add(int(row["phash64"], 16), index)
    cross_phash = sum(
        len(stress_tree.query(int(row["phash64"], 16), PHASH_THRESHOLD))
        for row in train
    )
    isolation = {
        "sha256_cross_split": len(train_sha & stress_sha),
        "component_cross_split": len(train_components & stress_components),
        "phash_le_4_cross_split": cross_phash,
    }
    checks["split_isolation"] = all(value == 0 for value in isolation.values())
    details["split_isolation"] = isolation

    pool_checks = {
        "all_labels_zero": all(row["label"] == "0" for row in train + stress),
        "all_training_allowed_zero": all(row["training_allowed"] == "0" for row in train + stress),
        "all_review_rows_unique": len({row["file_name"] for row in review}) == len(review),
        "all_pool_rows_unique": len({row["file_name"] for row in train + stress}) == len(train) + len(stress),
        "subtypes_in_train": {"smoke-only", "other-only", "smoke+other"}.issubset({row["negative_subtype"] for row in train}),
        "subtypes_in_stress": {"smoke-only", "other-only", "smoke+other"}.issubset({row["negative_subtype"] for row in stress}),
        "review_to_pool_members_equal": {row["file_name"] for row in review} == {row["file_name"] for row in train + stress},
    }
    checks["pool_contract"] = all(pool_checks.values())
    details["pool_contract"] = pool_checks

    subtype_counts = Counter(row["negative_subtype"] for row in review)
    score_values = [float(row["n3_seed23_score"]) for row in review if row["n3_seed23_score"]]
    score_positive = sum(int(row["n3_seed23_predicted_fire"]) for row in review if row["n3_seed23_predicted_fire"])
    checks["negative_subtypes"] = dict(sorted(subtype_counts.items())) == expected["negative_subtypes"]
    checks["n3_scores"] = len(score_values) == int(expected["n3_scored_negatives"]) and score_positive == int(expected["n3_predicted_fire_at_screening_threshold"])
    details["negative_subtypes"] = dict(sorted(subtype_counts.items()))
    details["n3_scores"] = {"members": len(score_values), "predicted_fire": score_positive}

    allowlist = json.loads((root / "training_allowlist.json").read_text(encoding="utf-8"))
    if allowlist["released"] is False:
        release_gate = {
            "mode": "closed",
            "consistent": (
                summary["release_gate"]["semantic_review_complete"] is False
                and summary["release_gate"]["training_allowlist_released"] is False
                and allowlist["members"] == []
            ),
        }
    else:
        release_summary_path = root / "semantic_release_summary.json"
        release_summary = json.loads(release_summary_path.read_text(encoding="utf-8"))
        release_train = read_csv(manifest_dir / "dfs_negative_train_allowlist.csv")
        release_stress = read_csv(manifest_dir / "dfs_negative_stress_allowlist.csv")
        release_exclusions = read_csv(manifest_dir / "dfs_semantic_exclusions.csv")
        released = release_train + release_stress
        released_sha_split = {(row["sha256"], row["split"]) for row in released}
        allowlist_sha_split = {(row["sha256"], row["split"]) for row in allowlist["members"]}
        release_manifest_hashes = {
            name: sha256_file(manifest_dir / name) == expected_hash
            for name, expected_hash in release_summary["manifest_sha256"].items()
        }
        release_gate = {
            "mode": "released",
            "consistent": (
                summary["release_gate"]["semantic_review_complete"] is True
                and summary["release_gate"]["training_allowlist_released"] is True
                and release_summary["released"] is True
                and len(released) == int(release_summary["released_members"])
                and len(release_train) == int(release_summary["train_members"])
                and len(release_stress) == int(release_summary["stress_members"])
                and len(release_exclusions) == int(release_summary["excluded_members"])
                and len(allowlist["members"]) == len(released)
                and allowlist_sha_split == released_sha_split
                and all(row["training_allowed"] == "1" and row["label"] == "0" for row in released)
                and all(row["training_allowed"] == "0" for row in release_exclusions)
                and all(release_manifest_hashes.values())
                and all(int(value) == 0 for value in release_summary["isolation"].values())
            ),
            "released_members": len(released),
            "excluded_members": len(release_exclusions),
            "manifest_sha256": release_manifest_hashes,
        }
    checks["release_gate_consistent"] = bool(release_gate["consistent"])
    details["release_gate"] = release_gate
    contact_count = len(list((root / "contact_sheets").glob("dfs_negative_review_*.jpg")))
    quarantine_contact_count = len(list((root / "contact_sheets" / "quarantine").glob("dfs_quarantine_*.jpg")))
    checks["contact_sheets"] = (
        contact_count == int(expected["contact_sheets"])
        and quarantine_contact_count == int(expected["quarantine_contact_sheets"])
    )
    details["contact_sheets"] = {"negative": contact_count, "quarantine": quarantine_contact_count}

    checks["official_manifest_validation"] = bool(summary["official_manifest_validation"]["ok"])
    checks["raw_data_declared_read_only"] = summary["raw_data_modified"] is False
    result: dict[str, object] = {
        "schema_version": 1,
        "protocol": "dfs_reliability_stage_a_verification_20260829",
        "root": str(root),
        "ok": all(checks.values()),
        "checks": checks,
        "details": details,
    }
    _write_json(root / "verification.json", result)

    # Inventory every deliverable except the inventory itself, avoiding a
    # circular self-hash while including this verification result.
    artifact_rows: list[dict[str, object]] = []
    for path in sorted((item for item in root.rglob("*") if item.is_file()), key=lambda item: item.as_posix().casefold()):
        if path.name == "artifact_inventory.csv":
            continue
        artifact_rows.append({
            "relative_path": path.relative_to(root).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    _write_csv(root / "artifact_inventory.csv", ("relative_path", "bytes", "sha256"), artifact_rows)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--skip-raw-hashes", action="store_true")
    args = parser.parse_args()
    result = verify(args.root, verify_raw_hashes=not args.skip_raw_hashes)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
