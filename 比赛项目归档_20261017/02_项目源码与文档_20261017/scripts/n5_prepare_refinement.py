"""Prepare and audit N5 YOLO refinement manifests and protocol configs.

The preparation is deliberately training-free.  It validates the frozen N3
dataset, joins only training-side N4 semantics into each outer fold, and emits
deterministic repetition counts for the hard-negative candidate.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence


FP_CATEGORY_POLICY = {
    "烟雾/蒸汽": ("hard_smoke_steam", 2.0),
    "灯光/车灯": ("hard_light_headlight", 2.0),
    "强光/红外过曝": ("hard_overexposure", 1.5),
    "其他非火干扰": ("secondary_hard_negative", 1.25),
    "红色/高亮物体": ("secondary_hard_negative", 1.25),
    "反射/屏幕内容": ("secondary_hard_negative", 1.25),
    "标签疑问/疑似明火": ("label_question_excluded", 1.0),
}
LABEL_QUESTION_ROWS = {
    "FP-155": "raw_fire_relabel_dp_20662.jpg",
    "FN-032": "raw_fire_relabel_dp_20550.jpg",
}
PROTOCOL_SALT = "n5_hard_negative_v1_20260827"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: Sequence[dict[str, object]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def require_columns(rows: Sequence[dict[str, str]], required: Iterable[str], source: str) -> None:
    if not rows:
        raise ValueError(f"empty CSV: {source}")
    missing = sorted(set(required) - set(rows[0]))
    if missing:
        raise ValueError(f"missing columns in {source}: {missing}")


def stable_fraction_selected(file_name: str, denominator: int) -> bool:
    token = f"{PROTOCOL_SALT}:{file_name}".encode("utf-8")
    value = int.from_bytes(hashlib.sha256(token).digest()[:8], "big")
    return value % denominator == 0


def sampling_assignment(label: int, review: dict[str, str] | None) -> tuple[str, float, int, str]:
    """Return group, target weight, integer repeat count, and semantic category."""
    if label != 0 or not review or review["error_type"] != "FP":
        return "baseline", 1.0, 1, ""
    category = review["user_final_category"].strip() or review["semantic_category"].strip()
    if category not in FP_CATEGORY_POLICY:
        raise ValueError(f"unrecognized FP semantic category: {category}")
    group, weight = FP_CATEGORY_POLICY[category]
    if weight == 2.0:
        repeat_count = 2
    elif weight == 1.5:
        repeat_count = 2 if stable_fraction_selected(review["file_name"], 2) else 1
    elif weight == 1.25:
        repeat_count = 2 if stable_fraction_selected(review["file_name"], 4) else 1
    else:
        repeat_count = 1
    return group, weight, repeat_count, category


def validate_yolo_dataset(
    manifest_rows: Sequence[dict[str, str]], images_dir: Path, labels_dir: Path
) -> dict[str, int]:
    expected_names = {row["file_name"] for row in manifest_rows}
    disk_images = {path.name for path in images_dir.iterdir() if path.is_file()}
    expected_labels = {Path(name).with_suffix(".txt").name for name in expected_names}
    disk_labels = {path.name for path in labels_dir.iterdir() if path.is_file()}
    if disk_images != expected_names:
        raise ValueError(
            f"image members differ: missing={sorted(expected_names - disk_images)[:5]} "
            f"extra={sorted(disk_images - expected_names)[:5]}"
        )
    if disk_labels != expected_labels:
        raise ValueError(
            f"label members differ: missing={sorted(expected_labels - disk_labels)[:5]} "
            f"extra={sorted(disk_labels - expected_labels)[:5]}"
        )

    positives = negatives = boxes = 0
    for row in manifest_rows:
        name = row["file_name"]
        image_path = images_dir / name
        if sha256_file(image_path) != row["sha256"]:
            raise ValueError(f"image SHA-256 mismatch: {name}")
        label = int(row["label"])
        label_path = labels_dir / Path(name).with_suffix(".txt").name
        lines = [line.strip() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if label == 0:
            negatives += 1
            if lines:
                raise ValueError(f"negative image has YOLO boxes: {name}")
        else:
            positives += 1
            if not lines:
                raise ValueError(f"positive image has no YOLO box: {name}")
        for line in lines:
            fields = line.split()
            if len(fields) != 5 or fields[0] != "0":
                raise ValueError(f"invalid YOLO label line in {label_path}: {line}")
            values = [float(value) for value in fields[1:]]
            if any(value < 0.0 or value > 1.0 for value in values):
                raise ValueError(f"out-of-range YOLO label in {label_path}: {line}")
            boxes += 1
    return {"images": len(expected_names), "positive_images": positives, "negative_images": negatives, "boxes": boxes}


def prepare(
    *,
    manifest_path: Path,
    review_path: Path,
    base_config_path: Path,
    images_dir: Path,
    labels_dir: Path,
    data_output: Path,
    config_output: Path,
    expected_members: int = 1100,
    expected_review: int = 204,
    expected_fp: int = 158,
    expected_fn: int = 46,
    expected_folds: int = 5,
    force: bool = False,
) -> dict[str, object]:
    for output in (data_output, config_output):
        if output.exists() and any(output.iterdir()) and not force:
            raise FileExistsError(f"refusing non-empty output without --force: {output}")

    manifest_rows = read_csv(manifest_path)
    review_rows = read_csv(review_path)
    require_columns(
        manifest_rows,
        ("file_name", "label", "source_family", "fold", "sha256"),
        str(manifest_path),
    )
    require_columns(
        review_rows,
        (
            "row_id", "error_type", "file_name", "semantic_category", "user_final_category",
            "true_label", "fold", "source_family", "sha256", "user_review_status",
        ),
        str(review_path),
    )
    if len(manifest_rows) != expected_members:
        raise ValueError(f"expected {expected_members} manifest rows, got {len(manifest_rows)}")
    if len(review_rows) != expected_review:
        raise ValueError(f"expected {expected_review} review rows, got {len(review_rows)}")
    if len({row["file_name"] for row in manifest_rows}) != len(manifest_rows):
        raise ValueError("duplicate file_name in fold manifest")
    if len({row["file_name"] for row in review_rows}) != len(review_rows):
        raise ValueError("duplicate file_name in semantic review")
    error_counts = Counter(row["error_type"] for row in review_rows)
    if error_counts != Counter({"FP": expected_fp, "FN": expected_fn}):
        raise ValueError(f"unexpected error counts: {dict(error_counts)}")

    manifest_by_name = {row["file_name"]: row for row in manifest_rows}
    review_by_name = {row["file_name"]: row for row in review_rows}
    folds = sorted({int(row["fold"]) for row in manifest_rows})
    if folds != list(range(expected_folds)):
        raise ValueError(f"expected folds 0..{expected_folds - 1}, got {folds}")

    for review in review_rows:
        name = review["file_name"]
        manifest = manifest_by_name.get(name)
        if manifest is None:
            raise ValueError(f"review image absent from manifest: {name}")
        comparisons = {
            "label": (int(review["true_label"]), int(manifest["label"])),
            "fold": (int(review["fold"]), int(manifest["fold"])),
            "source_family": (review["source_family"], manifest["source_family"]),
            "sha256": (review["sha256"], manifest["sha256"]),
        }
        for field, (left, right) in comparisons.items():
            if left != right:
                raise ValueError(f"review/manifest {field} mismatch for {name}: {left} != {right}")

    if expected_members == 1100:
        by_row_id = {row["row_id"]: row for row in review_rows}
        for row_id, expected_name in LABEL_QUESTION_ROWS.items():
            row = by_row_id.get(row_id)
            if row is None or row["file_name"] != expected_name or "标签疑问" not in row["user_review_status"]:
                raise ValueError(f"label-question isolation is not frozen correctly: {row_id}")

    dataset_audit = validate_yolo_dataset(manifest_rows, images_dir, labels_dir)
    base_config = json.loads(base_config_path.read_text(encoding="utf-8"))

    member_fields = [
        "file_name", "label", "source_family", "fold", "sha256", "error_type",
        "semantic_category", "sampling_group", "target_weight",
    ]
    all_member_rows: list[dict[str, object]] = []
    for manifest in manifest_rows:
        review = review_by_name.get(manifest["file_name"])
        group, weight, _, category = sampling_assignment(int(manifest["label"]), review)
        all_member_rows.append(
            {
                **manifest,
                "error_type": review["error_type"] if review else "",
                "semantic_category": category,
                "sampling_group": group,
                "target_weight": f"{weight:.2f}",
            }
        )
    write_csv(data_output / "all_members_with_semantics.csv", all_member_rows, member_fields)

    fold_audits = []
    train_fields = [
        "file_name", "label", "source_family", "original_fold", "sha256",
        "sampling_group", "semantic_category", "target_weight", "repeat_count",
    ]
    val_fields = ["file_name", "label", "source_family", "fold", "sha256"]
    for heldout in folds:
        train_rows: list[dict[str, object]] = []
        val_rows: list[dict[str, object]] = []
        for manifest in manifest_rows:
            row_fold = int(manifest["fold"])
            if row_fold == heldout:
                val_rows.append({field: manifest[field] for field in val_fields})
                continue
            review = review_by_name.get(manifest["file_name"])
            group, weight, repeat_count, category = sampling_assignment(int(manifest["label"]), review)
            train_rows.append(
                {
                    "file_name": manifest["file_name"],
                    "label": manifest["label"],
                    "source_family": manifest["source_family"],
                    "original_fold": manifest["fold"],
                    "sha256": manifest["sha256"],
                    "sampling_group": group,
                    "semantic_category": category,
                    "target_weight": f"{weight:.2f}",
                    "repeat_count": repeat_count,
                }
            )
        train_names = {str(row["file_name"]) for row in train_rows}
        val_names = {str(row["file_name"]) for row in val_rows}
        train_sources = {str(row["source_family"]) for row in train_rows}
        val_sources = {str(row["source_family"]) for row in val_rows}
        if train_names & val_names:
            raise ValueError(f"member leakage in fold {heldout}")
        if train_sources & val_sources:
            raise ValueError(f"source-family leakage in fold {heldout}")
        if any("semantic_category" in row for row in val_rows):
            raise ValueError(f"validation semantics accidentally emitted in fold {heldout}")

        train_path = data_output / "fold_manifests" / f"fold{heldout}_train_h.csv"
        val_path = data_output / "fold_manifests" / f"fold{heldout}_val.csv"
        write_csv(train_path, train_rows, train_fields)
        write_csv(val_path, val_rows, val_fields)
        group_unique = Counter(str(row["sampling_group"]) for row in train_rows)
        group_extra = Counter()
        for row in train_rows:
            group_extra[str(row["sampling_group"])] += int(row["repeat_count"]) - 1
        fold_audits.append(
            {
                "heldout_fold": heldout,
                "train_unique": len(train_rows),
                "train_effective_h": sum(int(row["repeat_count"]) for row in train_rows),
                "validation_unique": len(val_rows),
                "train_positive": sum(int(row["label"]) for row in train_rows),
                "train_negative": sum(int(row["label"]) == 0 for row in train_rows),
                "validation_positive": sum(int(row["label"]) for row in val_rows),
                "validation_negative": sum(int(row["label"]) == 0 for row in val_rows),
                "train_sampling_group_unique": dict(sorted(group_unique.items())),
                "train_sampling_group_extra": dict(sorted(group_extra.items())),
                "member_overlap": 0,
                "source_family_overlap": 0,
                "validation_semantics_emitted": False,
                "train_manifest_sha256": sha256_file(train_path),
                "validation_manifest_sha256": sha256_file(val_path),
            }
        )

    common = {
        "schema_version": 1,
        "parent_protocol": base_config["protocol"],
        "model": "yolo11n",
        "seeds": [20260723],
        "folds": expected_folds,
        "source_isolated": True,
        "training": copy.deepcopy(base_config["training"]),
        "inference": copy.deepcopy(base_config["inference"]),
        "calibration": copy.deepcopy(base_config["calibration"]),
        "promotion_gates": {
            "pooled_oof_f1_minimum": 0.894130,
            "recall_minimum": 0.94,
            "specificity_minimum": 0.330508,
            "map50_delta_minimum": -0.01,
            "nondecreasing_fold_f1_count_minimum": 3,
        },
        "development_evidence_warning": (
            "N5 was designed from N3 errors on the same 1100 images; this OOF is a source-isolated "
            "development comparison, not an independent hidden-test estimate."
        ),
    }
    replay = copy.deepcopy(common)
    replay.update(
        {
            "protocol": "n5_0_exact_n3_single_seed_replay",
            "candidate": "N5.0",
            "pilot_seed_rationale": (
                "seed20260723 has the strongest non-degenerate N3 single-seed OOF calibration and is the "
                "existing realtime/deployment seed; seed20260721 calibrates to the all-positive boundary."
            ),
        }
    )

    hard_negative = copy.deepcopy(common)
    hard_negative.update(
        {
            "protocol": "n5_h_source_isolated_hard_negative_sampling",
            "candidate": "N5.H",
            "sampling": {
                "manifest_pattern": "fold_manifests/fold{fold}_train_h.csv",
                "implementation": "repeat each training image path repeat_count times",
                "policy": {
                    category: {"group": group, "target_weight": weight}
                    for category, (group, weight) in FP_CATEGORY_POLICY.items()
                },
                "fractional_repeat_selection": f"SHA256({PROTOCOL_SALT}:file_name) modulo denominator",
                "label_question_row_excluded_from_targeting": "FP-155",
            },
            "targeted_gates": {"fp_maximum": 142, "tp_loss_maximum": 3},
        }
    )

    high_resolution = copy.deepcopy(common)
    high_resolution.update(
        {
            "protocol": "n5_r_yolo11n_imgsz960",
            "candidate": "N5.R",
            "training": {**copy.deepcopy(base_config["training"]), "imgsz": 960},
            "inference": {**copy.deepcopy(base_config["inference"]), "imgsz": 960},
            "targeted_gates": {
                "small_or_distant_fn_recovered_minimum": 4,
                "total_fn_maximum": 42,
            },
        }
    )

    inputs = {
        "fold_manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
        "semantic_review": {"path": str(review_path), "sha256": sha256_file(review_path)},
        "base_config": {"path": str(base_config_path), "sha256": sha256_file(base_config_path)},
    }
    audit = {
        "schema_version": 1,
        "protocol": "n5_local_preparation_audit_20260827",
        "ok": True,
        "inputs": inputs,
        "dataset": dataset_audit,
        "semantic_review": {
            "rows": len(review_rows),
            "fp": error_counts["FP"],
            "fn": error_counts["FN"],
            "pending_user_review": sum(not row["semantic_category"].strip() for row in review_rows),
            "label_question_rows": LABEL_QUESTION_ROWS,
        },
        "folds": fold_audits,
        "rules": {
            "heldout_semantics_emitted": False,
            "official_labels_modified": False,
            "external_data_used": False,
            "member_duplication_is_training_side_path_repetition_only": True,
        },
    }
    write_json(config_output / "n5_0_基线重放.json", replay)
    write_json(config_output / "n5_h_困难负样本.json", hard_negative)
    write_json(config_output / "n5_r_高分辨率960.json", high_resolution)
    write_json(data_output / "n5_local_preparation_audit.json", audit)

    protocol_lock = {
        "schema_version": 1,
        "protocol": "n5_yolo_refinement_protocol_lock_20260827",
        "inputs": inputs,
        "artifacts": {
            "replay_config_sha256": sha256_file(config_output / "n5_0_基线重放.json"),
            "hard_negative_config_sha256": sha256_file(config_output / "n5_h_困难负样本.json"),
            "high_resolution_config_sha256": sha256_file(config_output / "n5_r_高分辨率960.json"),
            "all_members_sha256": sha256_file(data_output / "all_members_with_semantics.csv"),
            "audit_sha256": sha256_file(data_output / "n5_local_preparation_audit.json"),
        },
        "candidate_order": ["N5.0", "N5.H", "N5.R"],
        "expand_only_after_single_seed_gate": True,
        "combine_only_if_h_and_r_both_pass_three_seed_gate": True,
    }
    write_json(config_output / "n5_协议锁.json", protocol_lock)
    return audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--data-output", type=Path, required=True)
    parser.add_argument("--config-output", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    audit = prepare(
        manifest_path=args.manifest,
        review_path=args.review,
        base_config_path=args.base_config,
        images_dir=args.images_dir,
        labels_dir=args.labels_dir,
        data_output=args.data_output,
        config_output=args.config_output,
        force=args.force,
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
