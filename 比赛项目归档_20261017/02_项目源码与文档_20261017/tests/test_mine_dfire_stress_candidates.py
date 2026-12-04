"""Tests for D-Fire stress candidate classification and selection."""
import sys

sys.path.insert(0, ".")

from scripts.mine_dfire_stress_candidates import classify_boxes, select_review_queue


def test_classify_empty_and_smoke_only_as_negative():
    assert classify_boxes([])[:2] == (0, "clear_background")
    assert classify_boxes([(0, 0.3)])[:2] == (0, "smoke_no_flame")


def test_classify_small_fire_before_smoke_with_flame():
    result = classify_boxes([(0, 0.2), (1, 0.005)], small_fire_area=0.02)
    assert result[:3] == (1, "small_far_fire", 0.005)


def test_classify_regular_positive_categories():
    assert classify_boxes([(1, 0.2)])[:2] == (1, "clear_flame")
    assert classify_boxes([(0, 0.2), (1, 0.2)])[:2] == (1, "smoke_with_flame")


def test_review_queue_excludes_duplicates_and_prioritizes_smallest_fire():
    records = [
        {"file_name": "b.jpg", "category": "small_far_fire", "max_fire_area": 0.02, "excluded_duplicate": 0},
        {"file_name": "a.jpg", "category": "small_far_fire", "max_fire_area": 0.01, "excluded_duplicate": 0},
        {"file_name": "c.jpg", "category": "small_far_fire", "max_fire_area": 0.001, "excluded_duplicate": 1},
    ]
    selected = select_review_queue(records, target_per_category=1, seed=1)
    assert [record["file_name"] for record in selected] == ["a.jpg"]
