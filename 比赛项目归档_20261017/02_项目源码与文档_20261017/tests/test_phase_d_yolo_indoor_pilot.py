from __future__ import annotations

import csv
import json
from pathlib import Path

from scripts.phase_d_yolo_indoor_pilot import build_run_manifest


def _write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["source", "image_label"])
        writer.writeheader()
        writer.writerows(rows)


def test_run_manifest_freezes_phase_d_counts_and_gates(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    train = ([{"source": "official", "image_label": 1}] * 880
             + [{"source": "indoor", "image_label": 1}] * 220
             + [{"source": "indoor", "image_label": 0}] * 73)
    val = [{"source": "official_dev", "image_label": 1}] * 220
    _write_manifest(root / "train_manifest.csv", train)
    _write_manifest(root / "val_manifest.csv", val)
    (root / "data.yaml").write_text("path: .\n", encoding="utf-8")
    (root / "build_summary.json").write_text(json.dumps({
        "train_val_sha_intersection": 0,
        "selected_indoor_holdout_sha_intersection": 0,
    }), encoding="utf-8")
    model = tmp_path / "yolo11n.pt"
    model.write_bytes(b"model")

    manifest = build_run_manifest(root / "data.yaml", model, tmp_path / "run")

    assert manifest["dataset_counts"]["train_total"] == 1173
    assert manifest["paired_phase_b_baseline"]["minimum_indoor_smoke_specificity"] == 0.85
