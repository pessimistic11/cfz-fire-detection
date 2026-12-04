from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.phase_b_dev_metrics import EXPECTED_DEV_COUNT
from scripts.phase_c_equal_seed_ensemble import build_equal_ensemble


def _write_seed(path: Path, *, offset: float = 0.0, reverse: bool = False) -> None:
    rows = [
        {
            "file_name": f"image_{index:03d}.jpg",
            "true_label": int(index < 173),
            "max_conf": (0.2 if index < 173 else 0.02) + offset,
            "pred": int(index < 173),
            "min_bbox_area": 0.0005 if index < 173 else None,
        }
        for index in range(EXPECTED_DEV_COUNT)
    ]
    if reverse:
        rows.reverse()
    path.write_text(
        json.dumps({"seed": {"best_pt_sha256": path.stem}, "per_image": rows}),
        encoding="utf-8",
    )


def test_equal_ensemble_uses_arithmetic_mean_and_frozen_threshold(tmp_path: Path) -> None:
    paths = [tmp_path / f"seed{index}.json" for index in range(3)]
    for path, offset in zip(paths, (0.0, 0.03, 0.06)):
        _write_seed(path, offset=offset)

    result = build_equal_ensemble(paths, 0.11)

    assert result["weights"] == pytest.approx([1 / 3] * 3)
    assert result["per_image"][0]["max_conf"] == pytest.approx(0.23)
    assert result["metrics"]["f1"] == pytest.approx(1.0)


def test_equal_ensemble_rejects_member_order_mismatch(tmp_path: Path) -> None:
    paths = [tmp_path / f"seed{index}.json" for index in range(3)]
    _write_seed(paths[0])
    _write_seed(paths[1])
    _write_seed(paths[2], reverse=True)

    with pytest.raises(ValueError, match="ordering differ"):
        build_equal_ensemble(paths, 0.11)
