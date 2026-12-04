from scripts.build_indoor_anomaly_review import label_conflict_stems, select_anomaly_rows


def test_select_anomaly_rows_finds_tiny_and_label_conflicts() -> None:
    rows = [
        {"row_id": "1", "source_stem": "a", "label_kind": "fire", "min_fire_area": "0.0005", "relative_image": "1.jpg"},
        {"row_id": "2", "source_stem": "a", "label_kind": "smoke_only", "min_fire_area": "", "relative_image": "2.jpg"},
        {"row_id": "3", "source_stem": "b", "label_kind": "fire", "min_fire_area": "0.2", "relative_image": "3.jpg"},
    ]
    tiny, conflicts = select_anomaly_rows(rows)
    assert [row["row_id"] for row in tiny] == ["1"]
    assert {row["row_id"] for row in conflicts} == {"1", "2"}
    assert label_conflict_stems(rows) == {"a"}
