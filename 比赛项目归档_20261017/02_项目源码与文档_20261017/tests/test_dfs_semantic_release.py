from __future__ import annotations

from scripts.evaluate_dfs_n3_stress_baseline import metrics_for, percentile
from scripts.prepare_dfs_h25 import proportional_quotas, select_component_representatives
from scripts.prepare_dfs_semantic_review import semantic_tier
from scripts.release_dfs_semantic_review import APPROVED, EXCLUDED, cross_split_phash_count


def make_row(**overrides: str) -> dict[str, str]:
    row = {
        "quarantine_reasons": "",
        "negative_subtype": "other-only",
        "priority_reasons": "",
    }
    row.update(overrides)
    return row


def test_semantic_tiers_are_conservative() -> None:
    assert semantic_tier(make_row(quarantine_reasons="oob"))[0] == "Q0_hard_quarantine"
    assert semantic_tier(make_row(negative_subtype="smoke-only"))[0] == "Q1_smoke_boundary"
    assert semantic_tier(make_row(priority_reasons="high_n3_score"))[0] == "Q2_high_risk_other"
    assert semantic_tier(make_row())[0] == "Q3_low_risk_other"


def test_release_decisions_are_exhaustive_and_disjoint() -> None:
    assert APPROVED == {"approved_clear_nonfire", "approved_pure_smoke"}
    assert EXCLUDED == {"exclude_visible_fire", "exclude_uncertain", "exclude_quarantine"}
    assert not APPROVED & EXCLUDED


def test_cross_split_phash_check_detects_near_duplicate() -> None:
    train = [{"phash64": "0000000000000000"}]
    stress = [
        {"phash64": "000000000000000f"},  # Hamming distance 4
        {"phash64": "00000000000000ff"},  # Hamming distance 8
    ]
    assert cross_split_phash_count(train, stress) == 1


def test_stress_metrics_are_negative_only() -> None:
    rows = [
        {"score": 0.0, "prediction": 0},
        {"score": 0.2, "prediction": 1},
        {"score": 0.8, "prediction": 1},
    ]
    metrics = metrics_for(rows)
    assert metrics["members"] == 3
    assert metrics["false_positives"] == 2
    assert metrics["true_negatives"] == 1
    assert metrics["specificity"] == 1 / 3
    assert percentile([0.0, 0.2, 0.8], 0.5) == 0.2


def test_h25_quota_and_component_selection_are_deterministic() -> None:
    rows = [
        {
            "review_id": f"r{index}",
            "component_id": f"c{index}",
            "negative_subtype": "other-only" if index < 8 else "smoke-only",
        }
        for index in range(10)
    ]
    assert proportional_quotas({"other-only": 8, "smoke-only": 2}, 5) == {
        "other-only": 4,
        "smoke-only": 1,
    }
    first = select_component_representatives(rows, fold=2, total=5)
    second = select_component_representatives(list(reversed(rows)), fold=2, total=5)
    assert [row["review_id"] for row in first] == [row["review_id"] for row in second]
    assert len({row["component_id"] for row in first}) == 5
