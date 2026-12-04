from PIL import Image

from scripts.school_selection.visualization import (
    presentation_summary,
    render_record,
    select_display_boxes,
)


def _record():
    return {
        "file_name": "sample.jpg",
        "decision_authority": "B0_N3_three_seed",
        "global_seed_ids": [20260721, 20260722, 20260723],
        "global_seed_scores": [0.08, 0.01, 0.04],
        "global_ensemble_score": 0.0433333333,
        "threshold_distance": 0.01065765985,
        "positive_votes": 2,
        "uncertainty_reason": ["seed_vote_disagreement"],
        "research_route_recommended": True,
        "final_label": 1,
        "latency_ms": {"total_batch_share": 12.34},
        "global_boxes": [
            [{"xyxy": [10, 20, 60, 80], "confidence": 0.08, "area_ratio": 0.01}],
            [{"xyxy": [11, 21, 61, 81], "confidence": 0.005, "area_ratio": 0.01}],
            [],
        ],
    }


def test_select_display_boxes_keeps_top_box_below_display_threshold():
    selected = select_display_boxes(_record(), minimum_confidence=0.01)
    assert [(seed, box["confidence"]) for seed, box in selected] == [(0, 0.08), (1, 0.005)]


def test_render_record_changes_pixels_and_preserves_size():
    original = Image.new("RGB", (100, 100), "white")
    rendered = render_record(original, _record())
    assert rendered.size == original.size
    assert rendered.getpixel((0, 0)) != original.getpixel((0, 0))


def test_presentation_summary_marks_b5_as_rejected():
    summary = presentation_summary(_record())
    assert summary["主判定"] == "有火"
    assert summary["决策权威"] == "B0_N3_three_seed"
    assert summary["B5决策权限"] == "五折未过门槛，已拒绝；最终保持B0"
