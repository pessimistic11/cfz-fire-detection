"""Release the human-reviewed DFS negative allowlists with leakage checks."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.prepare_dfs_reliability import BKTree, PHASH_THRESHOLD


APPROVED = {"approved_clear_nonfire", "approved_pure_smoke"}
EXCLUDED = {"exclude_visible_fire", "exclude_uncertain", "exclude_quarantine"}
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT_ROOT / "data" / "dfs_reliability_20260829"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, fields: Sequence[str], rows: Iterable[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cross_split_phash_count(train: list[dict[str, object]], stress: list[dict[str, object]]) -> int:
    tree = BKTree()
    for index, row in enumerate(stress):
        tree.add(int(str(row["phash64"]), 16), index)
    return sum(
        len(tree.query(int(str(row["phash64"]), 16), PHASH_THRESHOLD))
        for row in train
    )


def release(root: Path) -> dict[str, object]:
    root = root.resolve()
    queue_path = root / "semantic_review" / "semantic_review_queue.csv"
    summary_path = root / "semantic_review" / "semantic_review_summary.json"
    audit_summary_path = root / "audit_summary.json"
    manifest_dir = root / "manifests"
    queue = read_csv(queue_path)
    semantic_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    audit_summary = json.loads(audit_summary_path.read_text(encoding="utf-8"))

    if len(queue) != 1235 or len({row["review_id"] for row in queue}) != len(queue):
        raise RuntimeError("semantic queue must contain exactly 1235 unique reviewed candidates")
    decisions = Counter(row["manual_decision"] or "pending" for row in queue)
    unknown = set(decisions) - APPROVED - EXCLUDED
    if unknown:
        raise RuntimeError(f"unresolved or invalid semantic decisions: {sorted(unknown)}")
    if int(semantic_summary["training_allowed"]) != sum(decisions[name] for name in APPROVED):
        raise RuntimeError("semantic summary and queue disagree on approved member count")
    if semantic_summary["queue_sha256"] != sha256(queue_path):
        raise RuntimeError("semantic queue hash does not match semantic summary")

    components: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in queue:
        components[row["component_id"]].append(row)
    mixed_components = {
        component_id
        for component_id, rows in components.items()
        if any(row["manual_decision"] in APPROVED for row in rows)
        and any(row["manual_decision"] in EXCLUDED for row in rows)
    }

    release_rows: list[dict[str, object]] = []
    exclusion_rows: list[dict[str, object]] = []
    for row in queue:
        decision = row["manual_decision"]
        if decision in APPROVED and row["component_id"] not in mixed_components:
            release_rows.append(
                {
                    "review_id": row["review_id"],
                    "file_name": row["file_name"],
                    "image_path": row["image_path"],
                    "label": 0,
                    "negative_subtype": row["negative_subtype"],
                    "sha256": row["sha256"],
                    "phash64": row["phash64"],
                    "component_id": row["component_id"],
                    "component_size": row["component_size"],
                    "split": row["provisional_split"],
                    "semantic_decision": decision,
                    "manual_confidence": row["manual_confidence"],
                    "manual_notes": row["manual_notes"],
                    "n3_seed23_score": row["n3_seed23_score"],
                    "source_dataset": "DFS_fireDetectVOCfinal",
                    "training_allowed": 1,
                }
            )
        else:
            reason = decision
            if decision in APPROVED:
                reason = "exclude_component_mixed_semantics"
            exclusion_rows.append(
                {
                    "review_id": row["review_id"],
                    "file_name": row["file_name"],
                    "image_path": row["image_path"],
                    "sha256": row["sha256"],
                    "phash64": row["phash64"],
                    "component_id": row["component_id"],
                    "split": row["provisional_split"],
                    "semantic_decision": decision,
                    "exclusion_reason": reason,
                    "manual_confidence": row["manual_confidence"],
                    "manual_notes": row["manual_notes"],
                    "training_allowed": 0,
                }
            )

    release_rows.sort(key=lambda row: (str(row["split"]), str(row["review_id"])))
    exclusion_rows.sort(key=lambda row: str(row["review_id"]))
    train = [row for row in release_rows if row["split"] == "train"]
    stress = [row for row in release_rows if row["split"] == "stress"]
    invalid_splits = {str(row["split"]) for row in release_rows} - {"train", "stress"}
    if invalid_splits:
        raise RuntimeError(f"invalid release splits: {sorted(invalid_splits)}")

    train_sha = {str(row["sha256"]) for row in train}
    stress_sha = {str(row["sha256"]) for row in stress}
    train_components = {str(row["component_id"]) for row in train}
    stress_components = {str(row["component_id"]) for row in stress}
    official_sha = {
        row["dfs_sha256"]
        for row in read_csv(manifest_dir / "official_near_overlap.csv")
    }
    isolation = {
        "sha256_cross_split": len(train_sha & stress_sha),
        "component_cross_split": len(train_components & stress_components),
        "phash_le_4_cross_split": cross_split_phash_count(train, stress),
        "official_overlap_released": len((train_sha | stress_sha) & official_sha),
        "mixed_semantic_components": len(mixed_components),
    }
    if any(isolation.values()):
        raise RuntimeError(f"semantic release isolation failed: {isolation}")
    if not all(Path(str(row["image_path"])).is_file() for row in release_rows):
        raise RuntimeError("one or more released image paths are missing")

    release_fields = (
        "review_id", "file_name", "image_path", "label", "negative_subtype", "sha256",
        "phash64", "component_id", "component_size", "split", "semantic_decision",
        "manual_confidence", "manual_notes", "n3_seed23_score", "source_dataset",
        "training_allowed",
    )
    exclusion_fields = (
        "review_id", "file_name", "image_path", "sha256", "phash64", "component_id",
        "split", "semantic_decision", "exclusion_reason", "manual_confidence",
        "manual_notes", "training_allowed",
    )
    train_path = manifest_dir / "dfs_negative_train_allowlist.csv"
    stress_path = manifest_dir / "dfs_negative_stress_allowlist.csv"
    exclusions_path = manifest_dir / "dfs_semantic_exclusions.csv"
    write_csv(train_path, release_fields, train)
    write_csv(stress_path, release_fields, stress)
    write_csv(exclusions_path, exclusion_fields, exclusion_rows)

    manifest_hashes = {
        train_path.name: sha256(train_path),
        stress_path.name: sha256(stress_path),
        exclusions_path.name: sha256(exclusions_path),
    }
    result: dict[str, object] = {
        "schema_version": 1,
        "protocol": "dfs_semantic_negative_release_20260829",
        "released": True,
        "source_queue": str(queue_path),
        "source_queue_sha256": sha256(queue_path),
        "manual_decision_counts": dict(sorted(decisions.items())),
        "released_members": len(release_rows),
        "train_members": len(train),
        "stress_members": len(stress),
        "excluded_members": len(exclusion_rows),
        "released_subtypes": dict(sorted(Counter(str(row["negative_subtype"]) for row in release_rows).items())),
        "isolation": isolation,
        "manifest_sha256": manifest_hashes,
        "raw_data_modified": False,
    }
    release_summary_path = root / "semantic_release_summary.json"
    release_summary_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    allowlist = {
        "schema_version": 1,
        "released": True,
        "protocol": result["protocol"],
        "members": [
            {
                "review_id": row["review_id"],
                "file_name": row["file_name"],
                "sha256": row["sha256"],
                "split": row["split"],
            }
            for row in release_rows
        ],
        "train_manifest": str(train_path),
        "stress_manifest": str(stress_path),
        "release_summary": str(release_summary_path),
    }
    (root / "training_allowlist.json").write_text(
        json.dumps(allowlist, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    audit_summary["release_gate"] = {
        "audit_computation_ok": True,
        "semantic_review_complete": True,
        "training_allowlist_released": True,
        "reason": "all candidate negatives received human semantic decisions; only no-visible-flame samples released",
    }
    audit_summary["semantic_release"] = {
        "released_members": len(release_rows),
        "train_members": len(train),
        "stress_members": len(stress),
        "excluded_members": len(exclusion_rows),
        "release_summary_sha256": sha256(release_summary_path),
    }
    audit_summary_path.write_text(
        json.dumps(audit_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    release(args.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
