"""Engineering tests for scripts/yolo_hardneg_retrain_20261001 (no GPU, no F: access)."""
from __future__ import annotations

import numpy as np
import pytest

from scripts.yolo_hardneg_retrain_20261001 import acceptance, protocol as P
from scripts.yolo_hardneg_retrain_20261001 import runner as runner_module
from scripts.yolo_hardneg_retrain_20261001.protocol import FROZEN_THRESHOLD, hard_negative_names
from scripts.yolo_hardneg_retrain_20261001.splits import (
    expected_train_count,
    hard_negatives_in_train,
    hn_copy_names,
    image_path,
    label_path,
    seed_order,
    split_train_val,
    train_list_entries,
)
from scripts.n3_calibrate_oof import choose_threshold, metrics as n3_metrics


def _rows():
    rows = []
    sources = ["s0", "s1", "s2", "s3", "s4"]
    for fold, source in enumerate(sources):
        for i in range(4):
            rows.append({
                "file_name": f"{source}_{i}.jpg", "label": i % 2, "fold": fold,
                "source_family": source, "sha256": "x", "phash64": "y", "width": 10, "height": 10, "bytes": 1,
            })
    return rows


def _row(name, label, score, fold=0, source="s0"):
    return {"file_name": name, "true_label": label, "ensemble_score": score, "fold": fold,
            "source_family": source, "pred": int(score >= FROZEN_THRESHOLD)}


def test_seed_order_is_frozen():
    assert seed_order() == (20260721, 20260722, 20260723)


def test_split_train_val_source_isolation():
    train, val = split_train_val(_rows(), 2)
    assert len(train) == 16 and len(val) == 4
    assert {r["source_family"] for r in train}.isdisjoint({r["source_family"] for r in val})
    with pytest.raises(ValueError):
        split_train_val(_rows(), 9)  # empty validation fold


def test_candidate_list_contains_exactly_one_copy_per_hard_negative():
    rows = _rows()
    train, _ = split_train_val(rows, 0)
    hard = [r["file_name"] for r in train if r["label"] == 0]
    entries = train_list_entries(__import__("pathlib").Path("."), train, hard, "candidate")
    assert len(entries) == expected_train_count(train, hard, "candidate") == len(train) + len(hard)
    control_entries = train_list_entries(__import__("pathlib").Path("."), train, hard, "control")
    assert len(control_entries) == len(train)


def test_hn_copy_naming_and_parallel_label():
    assert hn_copy_names(["abc.jpg"]) == ["abc__hn.jpg"]
    assert image_path(__import__("pathlib").Path("D"), "abc__hn.jpg").as_posix().endswith("images/hn/abc__hn.jpg")
    assert image_path(__import__("pathlib").Path("D"), "abc.jpg").as_posix().endswith("images/all/abc.jpg")
    assert label_path(__import__("pathlib").Path("D"), "abc__hn.jpg").as_posix().endswith("labels/hn/abc__hn.txt")
    assert label_path(__import__("pathlib").Path("D"), "abc.jpg").as_posix().endswith("labels/all/abc.txt")


def test_hard_negative_rule_matches_frozen_definition():
    rows = [
        _row("neg_high.jpg", 0, FROZEN_THRESHOLD),          # boundary: >= threshold counts
        _row("neg_low.jpg", 0, FROZEN_THRESHOLD - 1e-9),    # just below: excluded
        _row("pos_high.jpg", 1, 0.99),                      # positive: excluded
        _row("neg_zero.jpg", 0, 0.0),
    ]
    assert hard_negative_names(rows) == ["neg_high.jpg"]


def test_metrics_matches_n3_module_on_hand_case():
    labels = [1, 1, 1, 0, 0, 0]
    scores = [0.9, 0.2, 0.05, 0.8, 0.01, 0.0]
    m = n3_metrics(labels, scores, 0.1)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 2)
    assert abs(m["f1"] - 2 * 2 / (2 * 2 + 1 + 1)) < 1e-12


def test_independent_threshold_parity_with_n3_module():
    rng = np.random.default_rng(20261001)
    for trial in range(20):
        n = int(rng.integers(20, 200))
        labels = list(rng.integers(0, 2, size=n).tolist())
        scores = list(np.round(rng.random(size=n), 3).tolist())
        a = choose_threshold(labels, scores)["selected"]
        b = acceptance._independent_threshold(labels, scores)
        assert a["threshold"] == b["threshold"], f"trial {trial}"
        assert (a["tp"], a["fp"], a["fn"], a["tn"]) == (b["tp"], b["fp"], b["fn"], b["tn"])


def test_independent_threshold_handles_uniform_scores():
    labels = [1, 0, 1, 0]
    scores = [0.5, 0.5, 0.5, 0.5]
    a = choose_threshold(labels, scores)["selected"]
    b = acceptance._independent_threshold(labels, scores)
    assert a["threshold"] == b["threshold"]
    assert (a["tp"], a["fp"], a["fn"], a["tn"]) == (2, 2, 0, 0)


def test_state_transitions():
    assert runner_module._state(1, 1) == "TP"
    assert runner_module._state(1, 0) == "FP"
    assert runner_module._state(0, 1) == "FN"
    assert runner_module._state(0, 0) == "TN"


def test_rankdata_handles_ties():
    ranks = runner_module._rankdata(np.array([0.3, 0.1, 0.3, 0.2]))
    assert ranks.tolist() == [3.5, 1.0, 3.5, 2.0]


def test_spearman_perfect_and_inverted():
    a = np.array([0.1, 0.2, 0.3, 0.4])
    assert runner_module._spearman(a, a * 2 + 1) == pytest.approx(1.0)
    assert runner_module._spearman(a, -a) == pytest.approx(-1.0)


def test_n3_source_f1_expectations_match_frozen_reports():
    assert P.N3_SOURCE_F1_EXPECTED == {1: 0.861538, 2: 0.866060, 3: 0.955307, 4: 0.888124}
    assert P.N3_EXPECTED["all_positive_f1"] == 0.879837
    assert abs(P.N3_EXPECTED["f1"] - 2 * 818 / (2 * 818 + 158 + 46)) < 5e-7
    assert P.DISPUTED == ("raw_fire_relabel_dp_20662.jpg", "raw_fire_relabel_dp_20550.jpg")
    assert P.CONTROL["fold"] == 2 and P.CONTROL["seed"] == 20260721
