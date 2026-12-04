"""Frozen constants for the YOLO hard-negative retrain round."""
from __future__ import annotations

from pathlib import Path

SEEDS = (20260721, 20260722, 20260723)
FOLDS = (0, 1, 2, 3, 4)
FROZEN_THRESHOLD = 0.03267567345

# Pre-registered candidate gates (see frozen plan, section five).
GATE_F1 = 0.894130
GATE_RECALL = 0.94
GATE_FP_STRICTLY_BELOW = 158
SOURCE_F1_EPS = 1e-9

HARD_NEG_EXPECTED = 158
HN_SUFFIX = "__hn"

DISPUTED = ("raw_fire_relabel_dp_20662.jpg", "raw_fire_relabel_dp_20550.jpg")

# N3 frozen bookkeeping, cross-checked during prepare/evaluate.
N3_EXPECTED = {
    "tp": 818, "fp": 158, "fn": 46, "tn": 78,
    "f1": 0.889130, "all_positive_f1": 0.879837,
}
N3_SOURCE_F1_EXPECTED = {1: 0.861538, 2: 0.866060, 3: 0.955307, 4: 0.888124}
ALL_NEGATIVE_FOLD = 0
SOURCE_F1_CHECK_TOL = 1e-4

# Environment equivalence control (frozen before any candidate training).
CONTROL = {
    "fold": 2,
    "seed": 20260721,
    "min_spearman": 0.97,
    "min_pearson": 0.97,
    "min_agreement": 0.98,
    "max_disagreements": 9,
}

REPO = Path(__file__).resolve().parents[2]
FOLDS_CSV = REPO / "data" / "n3_20260820" / "official1100_grouped_folds.csv"

N3_RUNS = Path("F:/AI/fire_project/c_drive_archive_20260830/runs/n3_20260820/recovered/extracted/n3_runs_20260820")
AUTH_OOF_CSV = N3_RUNS / "calibration" / "pooled_oof_predictions.csv"
N3_OOF_PREDICTIONS = N3_RUNS / "oof_predictions"

BUNDLE = Path("F:/AI/fire_project/c_drive_archive_20260830/dist/n3_nvidia_20260820")
BUNDLE_DATASET = BUNDLE / "dataset"
BUNDLE_CONFIG = BUNDLE / "n3_config.json"
PRETRAINED = BUNDLE / "yolo11n.pt"
PRETRAINED_SHA256 = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"

RUN_ROOT = Path("F:/AI/fire_project/runs/yolo_hardneg_retrain_20261001")


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_fold_rows(folds_csv: Path | None = None) -> list[dict]:
    import csv

    path = Path(folds_csv) if folds_csv else FOLDS_CSV
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1100:
        raise ValueError(f"expected 1100 fold rows, got {len(rows)}")
    for row in rows:
        row["label"] = int(row["label"])
        row["fold"] = int(row["fold"])
    return rows


def load_authoritative_oof() -> list[dict]:
    import csv

    with AUTH_OOF_CSV.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1100:
        raise ValueError(f"expected 1100 authoritative OOF rows, got {len(rows)}")
    for row in rows:
        row["true_label"] = int(row["true_label"])
        row["fold"] = int(row["fold"])
        row["ensemble_score"] = float(row["ensemble_score"])
        row["pred"] = int(row["pred"])
    return rows


def hard_negative_names(oof_rows: list[dict]) -> list[str]:
    """Negatives whose N3 pooled-OOF score reaches the frozen threshold."""
    return sorted(
        row["file_name"]
        for row in oof_rows
        if row["true_label"] == 0 and row["ensemble_score"] >= FROZEN_THRESHOLD
    )
