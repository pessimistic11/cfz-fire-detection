from scripts.school_selection.decide_qwen_qualification import decide


def test_qwen_qualification_requires_every_gate():
    base = {"n": 82, "tp": 30, "fp": 1, "fn": 27, "tn": 24, "precision": 30/31, "recall": 30/57, "f1": 0.68}
    adapter = {"n": 82, "tp": 52, "fp": 5, "fn": 5, "tn": 20, "precision": 52/57, "recall": 52/57, "f1": 52/57}
    gate = {"expected_members": 82, "minimum_f1": 0.8, "minimum_recall": 0.85, "minimum_specificity": 0.4, "minimum_f1_gain_over_base": 0.005}
    result = decide(base, adapter, gate)
    assert result["qualified"] is True
    adapter["tn"], adapter["fp"] = 5, 20
    assert decide(base, adapter, gate)["qualified"] is False
