from scripts.evaluate_phase_d_indoor_holdout import compute_metrics


def test_compute_metrics_reports_fire_recall_and_smoke_specificity() -> None:
    rows = [
        {"true_label": 1, "pred": 1},
        {"true_label": 1, "pred": 0},
        {"true_label": 0, "pred": 0},
        {"true_label": 0, "pred": 1},
    ]
    metrics = compute_metrics(rows)
    assert metrics["recall"] == 0.5
    assert metrics["smoke_only_specificity"] == 0.5
    assert metrics["f1"] == 0.5
