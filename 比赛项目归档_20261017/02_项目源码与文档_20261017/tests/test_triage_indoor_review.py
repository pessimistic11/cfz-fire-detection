from __future__ import annotations

import csv
from pathlib import Path

from scripts.triage_indoor_review import classify_scores, load_smoke_only_rows


def test_classify_scores_keeps_clear_negative_out_of_user_queue() -> None:
    status, required, rationale = classify_scores(
        [0.0, 0.004, 0.009],
        low_threshold=0.01,
        medium_threshold=0.05,
        high_threshold=0.15,
    )
    assert status == "agent_prescreen_no_visible_fire_high_confidence"
    assert required is False
    assert "below" in rationale


def test_classify_scores_escalates_positive_consensus_and_disagreement() -> None:
    consensus = classify_scores(
        [0.06, 0.07, 0.01],
        low_threshold=0.01,
        medium_threshold=0.05,
        high_threshold=0.15,
    )
    assert consensus[0] == "agent_prescreen_suspected_visible_fire"
    assert consensus[1] is True
    disagreement = classify_scores(
        [0.02, 0.0, 0.0],
        low_threshold=0.01,
        medium_threshold=0.05,
        high_threshold=0.15,
    )
    assert disagreement[0] == "agent_prescreen_model_disagreement"
    assert disagreement[1] is True


def test_load_smoke_only_rows_filters_other_labels(tmp_path: Path) -> None:
    path = tmp_path / "queue.csv"
    fields = [
        "queue_id",
        "relative_image",
        "source_stem",
        "sha256",
        "issue_categories",
        "label_kind",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerow(
            {
                "queue_id": "rq_1",
                "relative_image": "train/images/a.jpg",
                "source_stem": "a",
                "sha256": "a" * 64,
                "issue_categories": "smoke_only_no_fire_review;dhash_conflict",
                "label_kind": "smoke_only",
            }
        )
        writer.writerow(
            {
                "queue_id": "rq_2",
                "relative_image": "train/images/b.jpg",
                "source_stem": "b",
                "sha256": "b" * 64,
                "issue_categories": "phash_conflict",
                "label_kind": "fire",
            }
        )
    rows = load_smoke_only_rows(path)
    assert len(rows) == 1
    assert rows[0].queue_id == "rq_1"
    assert rows[0].issue_categories == (
        "dhash_conflict",
        "smoke_only_no_fire_review",
    )
