"""Tests for two-stage proposal geometry and gated decisions."""
import sys

sys.path.insert(0, ".")

from scripts.two_stage_proposal_verifier import (
    compute_metrics,
    expand_box,
    gated_decision,
    load_label_map,
)


def test_expand_box_is_square_when_not_clamped():
    box = expand_box((40, 40, 60, 50), 200, 200, scale=2.0, min_side=20)
    assert box == (30, 25, 70, 65)
    assert box[2] - box[0] == box[3] - box[1]


def test_expand_box_clamps_to_image():
    left, top, right, bottom = expand_box((0, 0, 10, 10), 50, 40, 3.0, min_side=20)
    assert left == 0 and top == 0
    assert 0 < right <= 50 and 0 < bottom <= 40


def test_gated_decision_paths():
    assert gated_decision(0.8, [], 0.03, 0.60) == (1, "yolo_direct_accept")
    assert gated_decision(0.01, [], 0.03, 0.60) == (0, "yolo_reject")
    assert gated_decision(0.2, [0, 1], 0.03, 0.60) == (1, "vlm_crop_accept")
    assert gated_decision(0.2, [0, 0], 0.03, 0.60) == (0, "vlm_crop_reject")


def test_compute_metrics():
    rows = [
        {"true_label": 1, "final_pred": 1},
        {"true_label": 1, "final_pred": 0},
        {"true_label": 0, "final_pred": 1},
        {"true_label": 0, "final_pred": 0},
    ]
    assert compute_metrics(rows) == {
        "precision": 0.5, "recall": 0.5, "f1": 0.5,
        "tp": 1, "fp": 1, "fn": 1, "tn": 1,
    }


def test_load_label_map_from_csv(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("file_name,label\na.jpg,1\nb.jpg,0\n", encoding="utf-8")
    assert load_label_map(path) == {"a.jpg": 1, "b.jpg": 0}
