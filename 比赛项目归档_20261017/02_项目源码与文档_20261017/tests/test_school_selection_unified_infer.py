import pytest

from scripts.school_selection.unified_infer import build_b0_record


ROUTING = {
    "threshold_margin": 0.025,
    "seed_spread_min": 0.12,
    "small_box_area_ratio_max": 0.01,
}


def test_build_b0_record_uses_frozen_mean_and_threshold():
    record = build_b0_record(
        file_name="sample.jpg",
        seed_scores=[0.01, 0.03, 0.08],
        seed_boxes=[[], [], []],
        threshold=0.03267567345,
        routing_config=ROUTING,
        width=640,
        height=480,
        latency_ms={"total_batch_share": 1.0},
        seed_ids=[20260721, 20260722, 20260723],
    )
    assert record["global_ensemble_score"] == pytest.approx(0.04)
    assert record["final_label"] == 1
    assert record["decision_authority"] == "B0_N3_three_seed"
    assert record["research_route_recommended"] is True
    assert record["tile_triggered"] is False
    assert record["qwen_triggered"] is False


def test_build_b0_record_requires_three_seeds():
    with pytest.raises(ValueError, match="exactly three"):
        build_b0_record(
            file_name="sample.jpg",
            seed_scores=[0.1],
            seed_boxes=[[]],
            threshold=0.03,
            routing_config=ROUTING,
            width=1,
            height=1,
            latency_ms={},
            seed_ids=[1],
        )

