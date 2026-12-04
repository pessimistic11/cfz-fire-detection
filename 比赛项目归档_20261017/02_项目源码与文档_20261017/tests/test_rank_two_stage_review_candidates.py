"""Tests for model-difficulty review queue ranking."""
import sys

sys.path.insert(0, ".")

from scripts.rank_two_stage_review_candidates import rank_rows


def _rows():
    return [
        {"file_name": "a.jpg", "source_path": "a.jpg", "base_score": "0.1", "proposal_count": "1"},
        {"file_name": "b.jpg", "source_path": "b.jpg", "base_score": "0.8", "proposal_count": "2"},
        {"file_name": "c.jpg", "source_path": "c.jpg", "base_score": "0.0", "proposal_count": "0"},
    ]


def test_hard_negative_ranks_high_scores_first():
    ranked = rank_rows(_rows(), "hard_negative", limit=2)
    assert [row["file_name"] for row in ranked] == ["b.jpg", "a.jpg"]
    assert {row["label"] for row in ranked} == {0}


def test_hard_positive_ranks_misses_first():
    ranked = rank_rows(_rows(), "hard_positive", limit=3)
    assert [row["file_name"] for row in ranked] == ["c.jpg", "a.jpg", "b.jpg"]
    assert {row["label"] for row in ranked} == {1}


def test_minimum_score_filters_rows():
    ranked = rank_rows(_rows(), "hard_negative", limit=3, minimum_score=0.2)
    assert [row["file_name"] for row in ranked] == ["b.jpg"]
