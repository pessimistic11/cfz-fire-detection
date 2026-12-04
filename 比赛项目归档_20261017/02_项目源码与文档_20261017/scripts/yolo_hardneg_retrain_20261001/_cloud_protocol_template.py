"""Cloud variant of protocol.py — path resolution parameterized for the
self-contained cloud bundle.  Interface identical to the local protocol.py;
generated into the bundle by build_cloud_bundle.py.  Do not import locally.
"""
from __future__ import annotations

import os
from pathlib import Path

SEEDS = (20260721, 20260722, 20260723)
FOLDS = (0, 1, 2, 3, 4)
FROZEN_THRESHOLD = 0.03267567345

GATE_F1 = 0.894130
GATE_RECALL = 0.94
GATE_FP_STRICTLY_BELOW = 158
SOURCE_F1_EPS = 1e-9

HARD_NEG_EXPECTED = 158
HN_SUFFIX = "__hn"

DISPUTED = ("raw_fire_relabel_dp_20662.jpg", "raw_fire_relabel_dp_20550.jpg")

N3_EXPECTED = {
    "tp": 818, "fp": 158, "fn": 46, "tn": 78,
    "f1": 0.889130, "all_positive_f1": 0.879837,
}
N3_SOURCE_F1_EXPECTED = {1: 0.861538, 2: 0.866060, 3: 0.955307, 4: 0.888124}
ALL_NEGATIVE_FOLD = 0
SOURCE_F1_CHECK_TOL = 1e-4

CONTROL = {
    "fold": 2,
    "seed": 20260721,
    "min_spearman": 0.97,
    "min_pearson": 0.97,
    "min_agreement": 0.98,
    "max_disagreements": 9,
}

ASSET_ROOT = Path(os.environ.get("YOLO_HN_ASSET_ROOT") or Path(__file__).resolve().parents[2])
RUN_ROOT = Path(os.environ.get("YOLO_HN_RUN_ROOT") or (ASSET_ROOT.parent / "hn_runs"))

# The cloud bundle is its own verified asset root.
REPO = ASSET_ROOT
BUNDLE = ASSET_ROOT
BUNDLE_DATASET = ASSET_ROOT / "dataset"
BUNDLE_CONFIG = ASSET_ROOT / "n3_config.json"
PRETRAINED = ASSET_ROOT / "yolo11n.pt"
PRETRAINED_SHA256 = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"

FOLDS_CSV = ASSET_ROOT / "manifests" / "official1100_grouped_folds.csv"
AUTH_OOF_CSV = ASSET_ROOT / "manifests" / "pooled_oof_predictions.csv"
N3_OOF_PREDICTIONS = ASSET_ROOT / "manifests" / "archived"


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
