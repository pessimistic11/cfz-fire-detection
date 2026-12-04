"""Build deterministic source-isolated H25 fold manifests without training."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT_ROOT / "data" / "dfs_reliability_20260829"
DEFAULT_OUTPUT = DEFAULT_ROOT / "h25"
DEFAULT_CONFIG_OUTPUT = PROJECT_ROOT / "configs" / "dfs_reliability_20260829"
DEFAULT_OFFICIAL = PROJECT_ROOT / "data" / "n3_20260820" / "official1100_grouped_folds.csv"
DEFAULT_BASE_CONFIG = PROJECT_ROOT / "configs" / "n3_yolo_final_20260820.json"
SELECTION_SEED = 20260829
PROTOCOL_SALT = "dfs_h25_component_diverse_v1_20260829"
DFS_RATIO = 0.25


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


def stable_key(*parts: object) -> str:
    text = ":".join([PROTOCOL_SALT, str(SELECTION_SEED), *(str(part) for part in parts)])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def proportional_quotas(counts: dict[str, int], total: int) -> dict[str, int]:
    population = sum(counts.values())
    if total < 0 or total > population:
        raise ValueError("quota total must be within the available population")
    raw = {name: total * count / population for name, count in counts.items()}
    quotas = {name: min(counts[name], math.floor(value)) for name, value in raw.items()}
    remaining = total - sum(quotas.values())
    order = sorted(counts, key=lambda name: (-(raw[name] - math.floor(raw[name])), name))
    while remaining:
        progressed = False
        for name in order:
            if quotas[name] < counts[name]:
                quotas[name] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
        if not progressed:
            raise RuntimeError("unable to allocate proportional quotas")
    return quotas


def select_component_representatives(
    rows: Sequence[dict[str, str]], *, fold: int, total: int
) -> list[dict[str, str]]:
    by_subtype_component: dict[str, dict[str, list[dict[str, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        by_subtype_component[row["negative_subtype"]][row["component_id"]].append(row)
    component_counts = {
        subtype: len(components) for subtype, components in by_subtype_component.items()
    }
    quotas = proportional_quotas(component_counts, total)
    selected: list[dict[str, str]] = []
    for subtype in sorted(by_subtype_component):
        representatives: list[dict[str, str]] = []
        for component_id, members in by_subtype_component[subtype].items():
            representative = min(
                members,
                key=lambda row: stable_key(fold, subtype, component_id, row["review_id"]),
            )
            representatives.append(representative)
        representatives.sort(
            key=lambda row: stable_key(fold, subtype, row["component_id"], row["review_id"])
        )
        selected.extend(representatives[: quotas[subtype]])
    selected.sort(key=lambda row: stable_key(fold, row["component_id"], row["review_id"]))
    if len(selected) != total or len({row["component_id"] for row in selected}) != total:
        raise RuntimeError("H25 selection did not produce the requested unique components")
    return selected


def prepare(
    *,
    root: Path,
    official_path: Path,
    base_config_path: Path,
    output: Path,
    config_output: Path,
) -> dict[str, object]:
    root = root.resolve()
    official_path = official_path.resolve()
    base_config_path = base_config_path.resolve()
    output = output.resolve()
    config_output = config_output.resolve()
    release_summary = json.loads((root / "semantic_release_summary.json").read_text(encoding="utf-8"))
    dfs_path = root / "manifests" / "dfs_negative_train_allowlist.csv"
    stress_path = root / "manifests" / "dfs_negative_stress_allowlist.csv"
    if sha256(dfs_path) != release_summary["manifest_sha256"][dfs_path.name]:
        raise RuntimeError("DFS train allowlist hash mismatch")
    if sha256(stress_path) != release_summary["manifest_sha256"][stress_path.name]:
        raise RuntimeError("DFS stress allowlist hash mismatch")

    official = read_csv(official_path)
    dfs = read_csv(dfs_path)
    stress = read_csv(stress_path)
    if len(official) != 1100 or len({row["file_name"] for row in official}) != 1100:
        raise RuntimeError("official fold manifest must contain 1100 unique images")
    if len(dfs) != int(release_summary["train_members"]):
        raise RuntimeError("DFS train allowlist count mismatch")
    if {row["sha256"] for row in dfs} & {row["sha256"] for row in stress}:
        raise RuntimeError("DFS training and stress members overlap")
    folds = sorted({int(row["fold"]) for row in official})
    if folds != list(range(5)):
        raise RuntimeError(f"official folds must be 0..4, got {folds}")

    fold_audits: list[dict[str, object]] = []
    artifact_hashes: dict[str, str] = {}
    official_fields = (
        "file_name", "label", "source_family", "fold", "sha256", "phash64",
        "width", "height", "bytes",
    )
    dfs_fields = (
        "review_id", "file_name", "image_path", "label", "negative_subtype", "sha256",
        "phash64", "component_id", "component_size", "semantic_decision",
        "manual_confidence", "n3_seed23_score", "source_dataset",
    )
    combined_fields = (
        "file_name", "label", "dataset_source", "source_family", "original_fold", "sha256",
        "phash64", "component_id", "negative_subtype", "image_path", "semantic_decision",
    )
    for heldout in folds:
        official_train = [row for row in official if int(row["fold"]) != heldout]
        official_val = [row for row in official if int(row["fold"]) == heldout]
        dfs_limit = math.floor(len(official_train) * DFS_RATIO)
        selected = select_component_representatives(dfs, fold=heldout, total=dfs_limit)

        train_sources = {row["source_family"] for row in official_train}
        val_sources = {row["source_family"] for row in official_val}
        if train_sources & val_sources:
            raise RuntimeError(f"official source-family leakage in fold {heldout}")
        if {row["file_name"] for row in official_train} & {row["file_name"] for row in official_val}:
            raise RuntimeError(f"official member leakage in fold {heldout}")
        if {row["sha256"] for row in selected} & {row["sha256"] for row in stress}:
            raise RuntimeError(f"DFS stress leakage in fold {heldout}")

        fold_dir = output / "fold_manifests"
        official_train_path = fold_dir / f"fold{heldout}_official_train.csv"
        official_val_path = fold_dir / f"fold{heldout}_official_val.csv"
        dfs_train_path = fold_dir / f"fold{heldout}_dfs_h25.csv"
        combined_path = fold_dir / f"fold{heldout}_combined_train.csv"
        write_csv(official_train_path, official_fields, official_train)
        write_csv(official_val_path, official_fields, official_val)
        write_csv(dfs_train_path, dfs_fields, selected)

        combined: list[dict[str, object]] = []
        for row in official_train:
            combined.append(
                {
                    "file_name": row["file_name"],
                    "label": row["label"],
                    "dataset_source": "official1100",
                    "source_family": row["source_family"],
                    "original_fold": row["fold"],
                    "sha256": row["sha256"],
                    "phash64": row["phash64"],
                    "component_id": "",
                    "negative_subtype": "",
                    "image_path": "",
                    "semantic_decision": "",
                }
            )
        for row in selected:
            combined.append(
                {
                    "file_name": row["file_name"],
                    "label": 0,
                    "dataset_source": "DFS_fireDetectVOCfinal",
                    "source_family": "DFS_EXTERNAL_NEGATIVE",
                    "original_fold": "",
                    "sha256": row["sha256"],
                    "phash64": row["phash64"],
                    "component_id": row["component_id"],
                    "negative_subtype": row["negative_subtype"],
                    "image_path": row["image_path"],
                    "semantic_decision": row["semantic_decision"],
                }
            )
        write_csv(combined_path, combined_fields, combined)

        paths = [official_train_path, official_val_path, dfs_train_path, combined_path]
        for path in paths:
            artifact_hashes[path.relative_to(output).as_posix()] = sha256(path)
        fold_audits.append(
            {
                "heldout_fold": heldout,
                "official_train": len(official_train),
                "official_validation": len(official_val),
                "dfs_h25": len(selected),
                "dfs_ratio": len(selected) / len(official_train),
                "combined_train": len(combined),
                "dfs_components": len({row["component_id"] for row in selected}),
                "dfs_subtypes": dict(sorted(Counter(row["negative_subtype"] for row in selected).items())),
                "official_member_overlap": 0,
                "official_source_family_overlap": 0,
                "dfs_stress_sha_overlap": 0,
            }
        )

    base_config = json.loads(base_config_path.read_text(encoding="utf-8"))
    config_output.mkdir(parents=True, exist_ok=True)
    config = {
        "schema_version": 1,
        "protocol": "dfs_h25_source_isolated_single_seed_oof_20260829",
        "candidate": "DFS.H25",
        "parent_protocol": base_config["protocol"],
        "architecture": base_config["architecture"],
        "seed": 20260723,
        "folds": 5,
        "training": base_config["training"],
        "inference": base_config["inference"],
        "calibration": base_config["calibration"],
        "only_change": "add deterministic component-diverse DFS negative images to each official training fold",
        "dfs_sampling": {
            "maximum_ratio_to_official_train": DFS_RATIO,
            "selection_seed": SELECTION_SEED,
            "selection_unit": "one representative per pHash component",
            "stratification": "proportional by negative_subtype using largest remainder",
            "stress_set_available_to_training": False,
        },
        "single_seed_baseline": {
            "threshold": 0.0061644616,
            "tp": 843,
            "fp": 205,
            "fn": 21,
            "tn": 31,
            "f1": 0.881799,
            "recall": 0.975694,
        },
        "single_seed_promotion_gates": {
            "f1_minimum": 0.884799,
            "recall_minimum": 0.94,
            "fp_maximum": 197,
            "tp_minimum": 840,
            "all_1100_oof_predictions_required": True,
        },
        "stress_gate_after_oof_qualification": {
            "absolute_false_positive_rate_reduction_minimum": 0.10,
            "relative_false_positive_rate_reduction_minimum": 0.20,
            "smoke_only_must_not_worsen": True,
            "other_only_must_not_worsen": True,
        },
    }
    config_path = config_output / "dfs_h25.json"
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    result: dict[str, object] = {
        "schema_version": 1,
        "protocol": "dfs_h25_local_preparation_audit_20260829",
        "ok": True,
        "inputs": {
            "official_manifest": {"path": str(official_path), "sha256": sha256(official_path)},
            "dfs_train_allowlist": {"path": str(dfs_path), "sha256": sha256(dfs_path)},
            "dfs_stress_allowlist": {"path": str(stress_path), "sha256": sha256(stress_path)},
            "base_config": {"path": str(base_config_path), "sha256": sha256(base_config_path)},
        },
        "rules": {
            "official_validation_unchanged": True,
            "source_family_isolated": True,
            "dfs_stress_used_in_training": False,
            "dfs_positive_used": False,
            "dfs_component_repeated_within_fold": False,
            "raw_data_modified": False,
        },
        "folds": fold_audits,
        "artifacts": artifact_hashes,
        "config": {"path": str(config_path), "sha256": sha256(config_path)},
    }
    output.mkdir(parents=True, exist_ok=True)
    audit_path = output / "h25_local_preparation_audit.json"
    audit_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--official", type=Path, default=DEFAULT_OFFICIAL)
    parser.add_argument("--base-config", type=Path, default=DEFAULT_BASE_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--config-output", type=Path, default=DEFAULT_CONFIG_OUTPUT)
    args = parser.parse_args()
    prepare(
        root=args.root,
        official_path=args.official,
        base_config_path=args.base_config,
        output=args.output,
        config_output=args.config_output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
