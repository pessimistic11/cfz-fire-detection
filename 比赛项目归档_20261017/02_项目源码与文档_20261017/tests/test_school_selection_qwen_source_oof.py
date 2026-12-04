from scripts.school_selection.build_qwen_source_oof import build


def test_qwen_source_oof_has_no_family_overlap(tmp_path):
    rows = []
    for index in range(1100):
        fold = index % 5
        rows.append({
            "file_name": f"image_{index:04d}.jpg", "label": str(index % 2),
            "fold": str(fold), "source_family": f"family{fold}",
        })
    summary = build(rows, tmp_path / "oof")
    assert len(summary["folds"]) == 5
    assert all(not row["source_overlap"] for row in summary["folds"])
    assert sum(row["eval_n"] for row in summary["folds"]) == 1100
