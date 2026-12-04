from scripts.build_indoor_agent_visual_queue import select_visual_rows


def _row(index: int, score: float, *, status: str = "suspected", issues: str = ""):
    return {
        "queue_id": f"rq_{index:03d}",
        "relative_image": f"train/images/{index}.jpg",
        "source_stem": str(index),
        "sha256": f"{index:064x}",
        "issue_categories": issues,
        "max_score": str(score),
        "prescreen_status": status,
    }


def test_select_visual_rows_covers_top_disagreement_mandatory_and_deciles() -> None:
    rows = [_row(index, index / 100) for index in range(100)]
    rows[10]["prescreen_status"] = "agent_prescreen_model_disagreement"
    rows[20]["issue_categories"] = "cross_corpus_near_duplicate"
    selected = select_visual_rows(
        rows, top_n=3, samples_per_decile=1, max_disagreement=1
    )
    by_id = {row["queue_id"]: row for row in selected}
    assert {"rq_097", "rq_098", "rq_099"} <= set(by_id)
    assert "rq_010" in by_id
    assert "rq_020" in by_id
    assert any("stratified_decile_" in row["selection_reasons"] for row in selected)
