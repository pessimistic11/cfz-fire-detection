from __future__ import annotations

import pytest

from scripts.phase_c_horizontal_flip_tta import fuse_scores


def test_fuse_scores_uses_equal_mean_and_frozen_threshold() -> None:
    baseline = [
        {"file_name": "a.jpg", "true_label": 1, "min_bbox_area": 0.0005},
        {"file_name": "b.jpg", "true_label": 0, "min_bbox_area": None},
    ]
    rows = fuse_scores(baseline, [0.08, 0.02], [0.16, 0.10], 0.11)
    assert rows[0]["max_conf"] == pytest.approx(0.12)
    assert rows[0]["pred"] == 1
    assert rows[1]["max_conf"] == pytest.approx(0.06)
    assert rows[1]["pred"] == 0


def test_fuse_scores_rejects_unaligned_inputs() -> None:
    with pytest.raises(ValueError, match="align"):
        fuse_scores([], [0.1], [], 0.11)
