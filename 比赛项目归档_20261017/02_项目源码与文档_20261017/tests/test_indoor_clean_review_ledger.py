"""Unit tests for scripts.indoor_clean.review_ledger.

The review ledger is the §7.6.5 item 1 deliverable: a CSV/JSON record
of every conflict, anomaly, or potential-quarantine candidate that
a human (or autonomous reviewer) must adjudicate before Indoor v2
manifest is published. Per §7.6.6 item 6, every record MUST carry
a terminal ``review_status`` ∈ {accepted, rejected, quarantine,
duplicate_confirmed}; entries without one are NOT eligible to enter
the v2 manifest.

The dataset the ledger covers is F-drive-specific (this Windows
machine reads from F:/AI/fire_project/external/Indoor Fire Smoke/
...). These tests run against in-memory Python objects, NOT against
the real F-drive material — the ledger module is headless and pure.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

# FAILING on commit (TDD red): scripts.indoor_clean.review_ledger does
# not exist yet. Per PROJECT_EXECUTION_PLAN §7.6.5 item 1 + §7.6.6
# item 6.


# -- schema constants --------------------------------------------------------


def test_review_status_values_are_exactly_canonical() -> None:
    from scripts.indoor_clean.review_ledger import REVIEW_STATUSES
    assert set(REVIEW_STATUSES) == {
        "accepted",
        "rejected",
        "quarantine",
        "duplicate_confirmed",
    }, REVIEW_STATUSES


def test_issue_categories_cover_all_spec_triggers() -> None:
    """§7.6.5 item 1 lists seven categories the ledger must cover."""
    from scripts.indoor_clean.review_ledger import ISSUE_CATEGORIES
    expected = {
        "smoke_only_no_fire_review",
        "visual_fire_suspect_review",
        "tiny_fire_bbox_review",
        "out_of_bounds_bbox_review",
        "same_stem_conflict",
        "phash_dhash_conflict",
        "cross_corpus_near_duplicate",
    }
    assert set(ISSUE_CATEGORIES) >= expected, (
        f"missing: {expected - set(ISSUE_CATEGORIES)}"
    )


# -- core record data class --------------------------------------------------


def test_review_record_enforces_review_status_domain() -> None:
    from scripts.indoor_clean.review_ledger import ReviewRecord
    with pytest.raises(ValueError):
        ReviewRecord(
            record_id="r1",
            subject_stem="img_001",
            subject_sha256="a" * 64,
            issue_category="smoke_only_no_fire_review",
            review_status="maybe",  # not in canonical set
            reviewer="claude",
            recorded_at="2026-07-27T00:00:00Z",
            rationale="typo",
            old_value=None,
            new_value=None,
        )


def test_review_record_accepts_each_canonical_status() -> None:
    from scripts.indoor_clean.review_ledger import ReviewRecord, REVIEW_STATUSES
    base = dict(
        record_id="r",
        subject_stem="img",
        subject_sha256="a" * 64,
        issue_category="smoke_only_no_fire_review",
        reviewer="claude",
        recorded_at="2026-07-27T00:00:00Z",
        rationale="x",
        old_value=None,
        new_value=None,
    )
    for status in REVIEW_STATUSES:
        ReviewRecord(review_status=status, **base)  # must not raise


def test_review_record_rejects_blank_rationale() -> None:
    from scripts.indoor_clean.review_ledger import ReviewRecord
    with pytest.raises(ValueError):
        ReviewRecord(
            record_id="r1",
            subject_stem="img",
            subject_sha256="a" * 64,
            issue_category="smoke_only_no_fire_review",
            review_status="quarantine",
            reviewer="claude",
            recorded_at="2026-07-27T00:00:00Z",
            rationale="",
            old_value=None,
            new_value=None,
        )


@pytest.mark.parametrize("field", ["subject_stem", "reviewer", "recorded_at"])
def test_review_record_rejects_blank_identity_fields(field: str) -> None:
    base = dict(
        record_id="r1",
        subject_stem="img",
        subject_sha256="a" * 64,
        issue_category="smoke_only_no_fire_review",
        review_status="quarantine",
        reviewer="human-reviewer",
        recorded_at="2026-07-27T00:00:00Z",
        rationale="reviewed",
    )
    base[field] = ""
    from scripts.indoor_clean.review_ledger import ReviewRecord
    with pytest.raises(ValueError):
        ReviewRecord(**base)


def test_review_record_requires_utc_timestamp() -> None:
    from scripts.indoor_clean.review_ledger import ReviewRecord
    with pytest.raises(ValueError):
        ReviewRecord(
            record_id="r1",
            subject_stem="img",
            subject_sha256="a" * 64,
            issue_category="smoke_only_no_fire_review",
            review_status="quarantine",
            reviewer="human-reviewer",
            recorded_at="2026-07-27T08:00:00+08:00",
            rationale="reviewed",
        )


def test_review_record_serializes_to_json_canonical() -> None:
    from scripts.indoor_clean.review_ledger import ReviewRecord
    r = ReviewRecord(
        record_id="r1",
        subject_stem="img_001",
        subject_sha256="a" * 64,
        issue_category="out_of_bounds_bbox_review",
        review_status="accepted",
        reviewer="claude",
        recorded_at="2026-07-27T00:00:00Z",
        rationale="clipped to image bounds",
        old_value={"x_min": -5, "y_min": 10, "w": 30, "h": 30},
        new_value={"x_min": 0, "y_min": 10, "w": 25, "h": 30},
    )
    payload = r.to_dict()
    assert payload["record_id"] == "r1"
    assert payload["review_status"] == "accepted"
    assert payload["old_value"] == {"x_min": -5, "y_min": 10, "w": 30, "h": 30}
    assert payload["new_value"] == {"x_min": 0, "y_min": 10, "w": 25, "h": 30}
    # Round-trip through JSON to make sure the structure is JSON-clean.
    s = json.dumps(payload, sort_keys=True)
    roundtrip = json.loads(s)
    assert roundtrip == payload


# -- CSV / JSON writers and readers ------------------------------------------


def _record(record_id: str = "r1", **overrides) -> "ReviewRecord":
    from scripts.indoor_clean.review_ledger import ReviewRecord
    base = dict(
        record_id=record_id,
        subject_stem=f"img_{record_id}",
        subject_sha256=("0" * 63 + "1"),  # a stable 64-hex string
        issue_category="smoke_only_no_fire_review",
        review_status="quarantine",
        reviewer="claude",
        recorded_at="2026-07-27T00:00:00Z",
        rationale="smoke only confirmed by human",
        old_value=None,
        new_value=None,
    )
    base.update(overrides)
    return ReviewRecord(**base)


def test_write_and_read_csv_round_trip(tmp_path: Path) -> None:
    from scripts.indoor_clean.review_ledger import (
        write_csv, read_csv,
    )
    records = [
        _record("r1", review_status="accepted", rationale="ok"),
        _record("r2", review_status="quarantine",
                rationale="smoke-only confirmed"),
        _record("r3", review_status="duplicate_confirmed",
                rationale="pHash pair with r1"),
    ]
    out_csv = tmp_path / "ledger.csv"
    write_csv(records, out_csv)
    assert out_csv.exists()
    loaded = read_csv(out_csv)
    assert len(loaded) == 3
    # CSV preserves newlines/rationales containing commas — quoting
    # is on the writer side; check a tricky rationale too.
    tricky = _record(
        "rT", rationale='has a "quote" and, a comma',
    )
    write_csv([tricky], tmp_path / "tricky.csv")
    loaded_tricky = read_csv(tmp_path / "tricky.csv")
    assert loaded_tricky[0].rationale == tricky.rationale


def test_write_and_read_json_round_trip(tmp_path: Path) -> None:
    from scripts.indoor_clean.review_ledger import (
        write_json, read_json,
    )
    records = [_record("r1"), _record("r2", review_status="accepted")]
    out_json = tmp_path / "ledger.json"
    write_json(records, out_json)
    loaded = read_json(out_json)
    assert [r.record_id for r in loaded] == ["r1", "r2"]
    assert loaded[0].review_status == "quarantine"
    assert loaded[1].review_status == "accepted"


def test_read_csv_rejects_missing_required_columns(tmp_path: Path) -> None:
    from scripts.indoor_clean.review_ledger import read_csv
    bad = tmp_path / "bad.csv"
    bad.write_text(
        "subject_stem,issue_category\nimg,smoke_only_no_fire_review\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        read_csv(bad)


def test_writers_reject_duplicate_record_ids(tmp_path: Path) -> None:
    from scripts.indoor_clean.review_ledger import write_csv, write_json
    records = [_record("dup"), _record("dup")]
    with pytest.raises(ValueError):
        write_csv(records, tmp_path / "ledger.csv")
    with pytest.raises(ValueError):
        write_json(records, tmp_path / "ledger.json")


# -- eligibility filter -------------------------------------------------------


def test_only_terminal_records_enter_v2_manifest() -> None:
    """Per §7.6.7 item 6, records without a terminal review_status
    cannot enter v2. The ReviewRecord constructor already refuses
    non-terminal statuses, which IS the gate; ``terminal_records``
    is the manifest-builder-side helper that filters on read."""
    from scripts.indoor_clean.review_ledger import (
        ReviewRecord, terminal_records,
    )
    a = _record("a", review_status="accepted")
    b = _record("b", review_status="duplicate_confirmed")
    # Non-terminal status must fail at construction.
    with pytest.raises(ValueError):
        ReviewRecord(
            record_id="bad",
            subject_stem="x",
            subject_sha256="a" * 64,
            issue_category="smoke_only_no_fire_review",
            review_status="pending",
            reviewer="claude",
            recorded_at="2026-07-27T00:00:00Z",
            rationale="not yet decided",
            old_value=None,
            new_value=None,
        )
    # terminal_records filters to terminal-status-only.
    accepted = terminal_records([a, b])
    assert len(accepted) == 2
    assert {r.record_id for r in accepted} == {"a", "b"}


# -- safe I/O discipline ----------------------------------------------------


def test_write_rejects_overwrite_by_default(tmp_path: Path) -> None:
    from scripts.indoor_clean.review_ledger import write_csv, write_json
    p = tmp_path / "x.csv"
    p.write_text("header only", encoding="utf-8")
    with pytest.raises((FileExistsError, ValueError)):
        write_csv([_record("r1")], p, overwrite=False)
    pj = tmp_path / "x.json"
    pj.write_text("{}", encoding="utf-8")
    with pytest.raises((FileExistsError, ValueError)):
        write_json([_record("r1")], pj, overwrite=False)


def test_write_allows_overwrite_when_explicit(tmp_path: Path) -> None:
    from scripts.indoor_clean.review_ledger import write_csv
    p = tmp_path / "x.csv"
    p.write_text("placeholder", encoding="utf-8")
    write_csv([_record("r1")], p, overwrite=True)
    # second write must also succeed when overwrite=True
    write_csv([_record("r2")], p, overwrite=True)
    assert p.exists()


def test_read_rejects_untrusted_path(tmp_path: Path) -> None:
    """Defensive: refuse to read a ledger from a forbidden path even
    if the file is well-formed (CLAUDE.md §2 / §11)."""
    from scripts.indoor_clean.review_ledger import read_csv, read_json
    # Pretend a path that LOOKS like a blind path is being read.
    bogus = tmp_path / "blind_val_v1_evil.csv"
    bogus.write_text("placeholder", encoding="utf-8")
    with pytest.raises(ValueError):
        read_csv(bogus)
    bogus2 = tmp_path / "lockbox.json"
    bogus2.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        read_json(bogus2)


def test_write_rejects_untrusted_path(tmp_path: Path) -> None:
    from scripts.indoor_clean.review_ledger import write_csv, write_json
    with pytest.raises(ValueError):
        write_csv([_record()], tmp_path / "openfire" / "ledger.csv")
    with pytest.raises(ValueError):
        write_json([_record()], tmp_path / "lockbox" / "ledger.json")


def test_new_record_id_is_unique_within_same_second() -> None:
    from scripts.indoor_clean.review_ledger import new_record_id
    first = new_record_id()
    second = new_record_id()
    assert first != second
    assert first.startswith("r")
    assert second.startswith("r")
