from scripts.school_selection.build_b5_crops import expand_box, proposal_boxes, select_examples
from scripts.school_selection.core import Box


def record(boxes):
    return {"global_boxes": [boxes, [], []]}


POLICY = {
    "proposal_confidence_min": 0.01,
    "proposal_nms_iou": 0.5,
    "max_proposals_per_image": 3,
    "positive_match_iou_min": 0.2,
}


def test_negative_image_uses_only_oof_proposals():
    value = record([
        {"xyxy": [10, 10, 30, 30], "confidence": 0.8, "source": "seed1"},
        {"xyxy": [11, 11, 29, 29], "confidence": 0.7, "source": "seed2"},
        {"xyxy": [50, 50, 60, 60], "confidence": 0.001, "source": "seed1"},
    ])
    examples = select_examples(value, [], POLICY)
    assert len(examples) == 1
    assert examples[0][0:2] == (0, "oof_proposal_on_negative_image")


def test_positive_image_keeps_gt_and_only_matched_proposal():
    value = record([
        {"xyxy": [12, 12, 28, 28], "confidence": 0.8, "source": "seed1"},
        {"xyxy": [60, 60, 80, 80], "confidence": 0.7, "source": "seed1"},
    ])
    gt = [Box(10, 10, 30, 30, 1.0, "ground_truth")]
    examples = select_examples(value, gt, POLICY)
    assert [item[1] for item in examples] == ["ground_truth", "matched_oof_proposal"]
    assert all(item[0] == 1 for item in examples)


def test_context_expansion_is_clipped_to_image():
    assert expand_box(Box(0, 0, 20, 20, 1.0), 100, 80, 0.25) == (0, 0, 23, 23)


def test_proposals_are_sorted_and_capped_after_nms():
    value = record([
        {"xyxy": [0, 0, 10, 10], "confidence": 0.2, "source": "a"},
        {"xyxy": [20, 20, 30, 30], "confidence": 0.9, "source": "b"},
        {"xyxy": [40, 40, 50, 50], "confidence": 0.4, "source": "c"},
        {"xyxy": [60, 60, 70, 70], "confidence": 0.3, "source": "d"},
    ])
    boxes = proposal_boxes(value, 0.01, 0.5, 3)
    assert [box.confidence for box in boxes] == [0.9, 0.4, 0.3]


def test_degenerate_border_proposal_is_discarded():
    value = record([
        {"xyxy": [0, 10, 0, 30], "confidence": 0.9, "source": "bad"},
        {"xyxy": [5, 10, 15, 30], "confidence": 0.8, "source": "good"},
    ])
    boxes = proposal_boxes(value, 0.01, 0.5, 3)
    assert len(boxes) == 1
    assert boxes[0].source == "good"
