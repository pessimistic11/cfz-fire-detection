from scripts.n5_evaluate_candidate import choose_threshold, flow_counts, metrics


def test_threshold_selection_prefers_recall_on_f1_tie():
    labels = [1, 1, 0, 0]
    scores = [0.9, 0.4, 0.3, 0.1]
    selected = choose_threshold(labels, scores)
    predictions = [int(score >= selected["threshold"]) for score in scores]
    assert metrics(labels, predictions)["f1"] == 1.0


def test_flow_counts_tracks_both_error_directions():
    labels = [1, 1, 0, 0]
    baseline = [1, 0, 1, 0]
    candidate = [0, 1, 0, 1]
    assert flow_counts(labels, baseline, candidate) == {
        "FN->TP": 1,
        "FP->TN": 1,
        "TN->FP": 1,
        "TP->FN": 1,
    }
