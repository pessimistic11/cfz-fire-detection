import json

import pytest

from scripts.school_selection.core import (
    Box, four_tiles, fuse_qwen, iou, nms, parse_qwen_json,
    remap_box, route_uncertain, routing_features,
)


def test_four_tiles_cover_image_and_overlap_ten_percent():
    tiles = four_tiles(1000, 800, 0.10)
    assert tiles == [(0, 0, 550, 440), (450, 0, 1000, 440), (0, 360, 550, 800), (450, 360, 1000, 800)]


def test_remap_and_nms_are_deterministic():
    mapped = remap_box(Box(10, 20, 110, 120, 0.8, "tile1"), (450, 0, 1000, 440), 1000, 800)
    assert mapped == Box(460, 20, 560, 120, 0.8, "tile1")
    assert iou(mapped, Box(460, 20, 560, 120, 0.7)) == 1.0
    assert len(nms([mapped, Box(460, 20, 560, 120, 0.7)], 0.55)) == 1


def test_router_uses_predictions_not_labels():
    features = routing_features([0.01, 0.04, 0.05], 0.03267567345, 0.2)
    routed, reasons = route_uncertain(features, {
        "image_threshold": 0.03267567345,
        "threshold_margin": 0.025,
        "seed_spread_min": 0.12,
        "small_box_area_ratio_max": 0.01,
    })
    assert routed
    assert "seed_vote_disagreement" in reasons
    assert "near_image_threshold" in reasons
    assert "true_label" not in json.dumps(features)


def test_qwen_contract_and_conservative_fusion():
    parsed = parse_qwen_json('{"visible_flame":0,"confidence":0.95,"evidence_type":"artificial_light","reason":"灯具边缘稳定"}')
    config = {"negative_confidence_min": 0.9, "positive_confidence_min": 0.9, "veto_score_max": 0.2, "veto_positive_votes_max": 2}
    assert fuse_qwen(1, 0.1, 2, parsed, config) == (0, "qwen_conservative_veto")
    assert fuse_qwen(1, 0.5, 3, parsed, config) == (1, "protected_yolo_positive")


def test_qwen_contract_rejects_string_label():
    with pytest.raises(ValueError):
        parse_qwen_json('{"visible_flame":"0","confidence":0.9,"evidence_type":"none","reason":"无"}')
