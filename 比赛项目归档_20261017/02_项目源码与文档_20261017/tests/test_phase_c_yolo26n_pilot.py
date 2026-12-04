from __future__ import annotations

from pathlib import Path

import pytest

from scripts.phase_c_yolo26n_pilot import (
    BASELINE_F1,
    MAX_FP,
    MIN_F1,
    SEED,
    build_run_manifest,
)


def _make_split(root: Path, train_count: int, val_count: int) -> Path:
    dataset = root / "dataset"
    for split, count in (("train", train_count), ("val", val_count)):
        directory = dataset / "images" / split
        directory.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            suffix = ".png" if index % 10 == 0 else ".jpg"
            (directory / f"{split}_{index:04d}{suffix}").write_bytes(f"{split}-{index}".encode())
    data_yaml = dataset / "data.yaml"
    data_yaml.write_text("path: .\n", encoding="utf-8")
    return data_yaml


def test_promotion_gate_is_pre_registered_against_same_seed_baseline() -> None:
    assert SEED == 20260721
    assert MIN_F1 == pytest.approx(BASELINE_F1 + 0.010)
    assert MAX_FP == 13


def test_build_run_manifest_records_complete_mixed_format_split(tmp_path: Path) -> None:
    data_yaml = _make_split(tmp_path, 880, 220)
    base_model = tmp_path / "yolo26n.pt"
    base_model.write_bytes(b"weights")

    manifest = build_run_manifest(
        data_yaml=data_yaml,
        base_model=base_model,
        run_dir=tmp_path / "runs" / "pilot",
    )

    assert manifest["split_check"]["train_members"] == 880
    assert manifest["split_check"]["val_members"] == 220
    assert manifest["split_check"]["intersection"] == 0
    assert manifest["paired_phase_b_baseline"]["promotion_min_f1"] == pytest.approx(MIN_F1)


def test_build_run_manifest_rejects_incomplete_split(tmp_path: Path) -> None:
    data_yaml = _make_split(tmp_path, 1, 1)
    base_model = tmp_path / "yolo26n.pt"
    base_model.write_bytes(b"weights")
    with pytest.raises(RuntimeError, match="880 train / 220 val"):
        build_run_manifest(
            data_yaml=data_yaml,
            base_model=base_model,
            run_dir=tmp_path / "runs" / "pilot",
        )
