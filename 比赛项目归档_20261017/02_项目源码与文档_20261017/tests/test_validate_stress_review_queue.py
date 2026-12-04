"""Tests for stress-review validation gates."""
import sys

sys.path.insert(0, ".")

from scripts.validate_stress_review_queue import validate_rows


def test_pending_queue_is_valid_but_not_ready():
    report = validate_rows([{
        "source_path": "a.jpg", "review_status": "pending",
        "human_label": "", "semantic_category": "",
    }])
    assert report["valid"] is True
    assert report["ready_for_promotion"] is False


def test_accepted_negative_is_ready():
    report = validate_rows([{
        "source_path": "a.jpg", "review_status": "accepted",
        "human_label": "0", "semantic_category": "sunset_glare",
    }])
    assert report["valid"] is True
    assert report["ready_for_promotion"] is True


def test_category_label_conflict_is_invalid():
    report = validate_rows([{
        "source_path": "a.jpg", "review_status": "accepted",
        "human_label": "1", "semantic_category": "strong_lamp",
    }])
    assert report["valid"] is False
    assert "conflicts" in report["errors"][0]


def test_duplicate_source_path_is_invalid():
    row = {"source_path": "a.jpg", "review_status": "rejected"}
    report = validate_rows([row, row.copy()])
    assert report["valid"] is False
    assert "duplicate source_path" in report["errors"][0]
