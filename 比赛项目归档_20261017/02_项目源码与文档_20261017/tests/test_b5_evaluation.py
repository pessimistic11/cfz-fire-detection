from scripts.school_selection.evaluate_b5_oof import binary_metrics


def test_binary_metrics_matches_f1_definition():
    result = binary_metrics([1, 1, 0, 0], [1, 0, 1, 0])
    assert result["tp"] == result["fp"] == result["fn"] == result["tn"] == 1
    assert result["precision"] == 0.5
    assert result["recall"] == 0.5
    assert result["f1"] == 0.5


def test_binary_metrics_perfect_predictions():
    result = binary_metrics([1, 0], [1, 0])
    assert result["f1"] == result["recall"] == result["precision"] == 1.0
