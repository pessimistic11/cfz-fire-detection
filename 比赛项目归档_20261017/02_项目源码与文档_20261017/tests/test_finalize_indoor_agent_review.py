import pytest

from scripts.finalize_indoor_agent_review import (
    _field_union,
    finalize_rows,
    merge_full_prescreen,
)


def _rows():
    return [
        {"queue_id": "rq_1", "user_review_required": "1"},
        {"queue_id": "rq_2", "user_review_required": "1"},
        {"queue_id": "rq_3", "user_review_required": "1"},
    ]


def test_finalize_rows_separates_agent_and_user_decisions() -> None:
    rows = finalize_rows(
        _rows(), visible_fire_ids={"rq_1"}, uncertain_ids={"rq_2"}
    )
    by_id = {row["queue_id"]: row for row in rows}
    assert by_id["rq_1"]["agent_visual_decision"] == "agent_review_visible_fire"
    assert by_id["rq_1"]["user_review_required"] == "0"
    assert by_id["rq_2"]["agent_visual_decision"] == "needs_user_review"
    assert by_id["rq_2"]["user_review_required"] == "1"
    assert by_id["rq_3"]["agent_visual_decision"] == "agent_review_no_visible_fire"


def test_finalize_rows_rejects_unknown_or_conflicting_ids() -> None:
    with pytest.raises(ValueError, match="absent"):
        finalize_rows(_rows(), visible_fire_ids={"missing"}, uncertain_ids=set())
    with pytest.raises(ValueError, match="conflicting"):
        finalize_rows(_rows(), visible_fire_ids={"rq_1"}, uncertain_ids={"rq_1"})


def test_merge_full_prescreen_marks_unviewed_scope_honestly() -> None:
    visual = finalize_rows(
        _rows()[:1], visible_fire_ids={"rq_1"}, uncertain_ids=set()
    )
    merged = merge_full_prescreen(_rows(), visual)
    by_id = {row["queue_id"]: row for row in merged}
    assert by_id["rq_1"]["agent_visual_decision"] == "agent_review_visible_fire"
    assert by_id["rq_2"]["agent_visual_decision"] == "agent_audit_accept_source_smoke_only"
    assert "Not individually viewed" in by_id["rq_2"]["agent_visual_rationale"]
    assert _field_union([{"a": "1"}, {"a": "2", "b": "3"}]) == ["a", "b"]
