"""Independent Blind Validation Protocol v1.

Effective: 2026-07-02. This document is the canonical reference; the
protocol itself is described in plain text in `docs/validation/
independent_validation_protocol.md`. This module is the source of the
frozen-pool helpers (load_frozen, evaluate_blind_image_level) and the
violation guards (every_eval_records_a_row, one_per_pool_per_day).
"""
from __future__ import annotations
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Optional


# 1. Three-layer validation pools (paths default to F:/AI/fire_project/datasets)
POOL_PATHS = {
    "blind_val_v1": {
        "base": "F:/AI/fire_project/datasets/blind_val_v1",
        "images": "F:/AI/fire_project/datasets/blind_val_v1/images",
        "labels": "F:/AI/fire_project/datasets/blind_val_v1/labels_image.json",
        "manifest": "F:/AI/fire_project/datasets/blind_val_v1/manifest.csv",
    },
    "stress_blind_v1": {
        "base": "F:/AI/fire_project/datasets/stress_blind_v1",
        "images": "F:/AI/fire_project/datasets/stress_blind_v1/images",
        "labels": "F:/AI/fire_project/datasets/stress_blind_v1/labels_image.json",
        "manifest": "F:/AI/fire_project/datasets/stress_blind_v1/manifest.csv",
    },
}


def frozen_yaml_path(candidate_name: str, frozen_at: Optional[datetime] = None) -> Path:
    """Return the conventional path for a frozen candidate snapshot."""
    ts = (frozen_at or datetime.now()).strftime("%Y%m%d_%H%M%S")
    safe = candidate_name.replace("/", "_")
    return Path("configs/frozen_candidates") / f"{ts}_{safe}.yaml"


def append_eval_record(record_path: Path, row: dict) -> None:
    """Append a row to docs/validation/blind_eval_records.md as CSV.

    Schema: date, candidate, eval_pool, frozen_yaml, f1_ci, P, R,
    key_category, pollution, notes.
    """
    record_path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not record_path.exists()
    with open(record_path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "date", "candidate", "eval_pool", "frozen_yaml",
            "f1_ci", "P", "R", "key_category", "pollution", "notes",
        ])
        if is_new:
            w.writeheader()
        w.writerow(row)