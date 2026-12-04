import pytest

from scripts.apply_indoor_user_review import resolve_rows


def test_resolve_rows_records_user_quarantine() -> None:
    rows = [
        {"queue_id": "rq_1", "user_review_required": "1"},
        {"queue_id": "rq_2", "user_review_required": "0"},
    ]
    resolved = resolve_rows(
        rows,
        review_ids={"rq_1"},
        decision="quarantine",
        reviewer="user_20260810",
        recorded_at_utc="2026-08-10T00:00:00Z",
        rationale="Overexposed; no reliable visible-flame decision.",
    )
    assert resolved[0]["review_status"] == "quarantine"
    assert resolved[0]["user_review_required"] == "0"
    assert resolved[0]["user_reviewer"] == "user_20260810"
    assert "user_review_decision" not in resolved[1]


def test_resolve_rows_rejects_unknown_id_or_decision() -> None:
    rows = [{"queue_id": "rq_1"}]
    kwargs = dict(
        reviewer="user",
        recorded_at_utc="2026-08-10T00:00:00Z",
        rationale="reason",
    )
    with pytest.raises(ValueError, match="absent"):
        resolve_rows(rows, review_ids={"missing"}, decision="quarantine", **kwargs)
    with pytest.raises(ValueError, match="unsupported"):
        resolve_rows(rows, review_ids={"rq_1"}, decision="maybe", **kwargs)
