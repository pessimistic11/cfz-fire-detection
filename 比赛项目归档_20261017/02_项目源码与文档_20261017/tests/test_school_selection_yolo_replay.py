from scripts.school_selection.diagnose_yolo_replay import compare_scores


def test_compare_scores_reports_reproducibility():
    result = compare_scores({"a": 0.1, "b": 0.2}, {"a": 0.1000001, "b": 0.25}, 1e-6)
    assert result["members"] == 2
    assert result["within_tolerance"] == 1
    assert result["max_abs_delta"] == 0.04999999999999999
    assert result["top_differences"][0]["file_name"] == "b"
