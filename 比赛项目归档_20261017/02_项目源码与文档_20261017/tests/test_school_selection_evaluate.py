from scripts.school_selection.evaluate_pilot import metrics


def test_pilot_metrics_match_competition_definition():
    rows = [
        {"true_label": 1, "b0_label": 1},
        {"true_label": 1, "b0_label": 0},
        {"true_label": 0, "b0_label": 1},
        {"true_label": 0, "b0_label": 0},
    ]
    result = metrics(rows, "b0_label")
    assert result == {"n": 4, "tp": 1, "fp": 1, "fn": 1, "tn": 1, "precision": 0.5, "recall": 0.5, "f1": 0.5}
