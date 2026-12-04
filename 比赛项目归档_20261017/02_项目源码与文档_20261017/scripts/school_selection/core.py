"""Pure, testable contracts for the school-selection B0--B4 pipeline."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    source: str = "global"

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


def four_tiles(width: int, height: int, overlap_fraction: float = 0.10) -> list[tuple[int, int, int, int]]:
    """Return TL/TR/BL/BR crops with a frozen full-axis overlap fraction."""
    if width <= 1 or height <= 1:
        raise ValueError("image dimensions must exceed one pixel")
    if not 0.0 <= overlap_fraction < 0.5:
        raise ValueError("overlap_fraction must be in [0, 0.5)")
    half_overlap_x = width * overlap_fraction / 2.0
    half_overlap_y = height * overlap_fraction / 2.0
    left_end = min(width, math.ceil(width / 2.0 + half_overlap_x))
    right_start = max(0, math.floor(width / 2.0 - half_overlap_x))
    top_end = min(height, math.ceil(height / 2.0 + half_overlap_y))
    bottom_start = max(0, math.floor(height / 2.0 - half_overlap_y))
    return [
        (0, 0, left_end, top_end),
        (right_start, 0, width, top_end),
        (0, bottom_start, left_end, height),
        (right_start, bottom_start, width, height),
    ]


def remap_box(box: Box, tile: tuple[int, int, int, int], width: int, height: int) -> Box:
    x0, y0, _, _ = tile
    return Box(
        x1=min(width, max(0.0, box.x1 + x0)),
        y1=min(height, max(0.0, box.y1 + y0)),
        x2=min(width, max(0.0, box.x2 + x0)),
        y2=min(height, max(0.0, box.y2 + y0)),
        confidence=box.confidence,
        source=box.source,
    )


def iou(left: Box, right: Box) -> float:
    x1, y1 = max(left.x1, right.x1), max(left.y1, right.y1)
    x2, y2 = min(left.x2, right.x2), min(left.y2, right.y2)
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = left.area + right.area - intersection
    return intersection / union if union else 0.0


def nms(boxes: Iterable[Box], iou_threshold: float) -> list[Box]:
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be in [0, 1]")
    pending = sorted(boxes, key=lambda box: box.confidence, reverse=True)
    kept: list[Box] = []
    while pending:
        current = pending.pop(0)
        kept.append(current)
        pending = [candidate for candidate in pending if iou(current, candidate) < iou_threshold]
    return kept


def routing_features(seed_scores: list[float], threshold: float, max_box_area_ratio: float | None) -> dict:
    if len(seed_scores) != 3 or any(not 0.0 <= score <= 1.0 for score in seed_scores):
        raise ValueError("exactly three seed scores in [0,1] are required")
    # ``fsum`` keeps pilot routing byte-stable across the local Python 3.11 and
    # cloud Python 3.13 runtimes; ordinary left-to-right addition differed in
    # the last decimal place for four members.
    ensemble = math.fsum(seed_scores) / 3.0
    votes = sum(score >= threshold for score in seed_scores)
    return {
        "global_seed_scores": seed_scores,
        "global_ensemble_score": ensemble,
        "threshold_distance": abs(ensemble - threshold),
        "seed_score_spread": max(seed_scores) - min(seed_scores),
        "positive_votes": votes,
        "max_box_area_ratio": max_box_area_ratio,
    }


def route_uncertain(features: dict, config: dict) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if features["positive_votes"] in (1, 2):
        reasons.append("seed_vote_disagreement")
    if features["threshold_distance"] <= float(config["threshold_margin"]):
        reasons.append("near_image_threshold")
    if features["seed_score_spread"] >= float(config["seed_spread_min"]):
        reasons.append("large_seed_spread")
    area = features.get("max_box_area_ratio")
    if (
        area is not None
        and features["global_ensemble_score"] >= float(config["image_threshold"])
        and area <= float(config["small_box_area_ratio_max"])
    ):
        reasons.append("small_positive_box")
    return bool(reasons), reasons


_JSON_OBJECT = re.compile(r"\{.*?\}", flags=re.DOTALL)
EVIDENCE_TYPES = {
    "visible_flame", "smoke_or_steam", "artificial_light", "reflection",
    "sunset_or_sunlight", "red_object", "welding_spark", "uncertain", "none",
}


def parse_qwen_json(raw: str) -> dict:
    """Parse the registered compact JSON response; reject free-form repairs."""
    match = _JSON_OBJECT.search(raw.strip())
    if not match:
        raise ValueError("Qwen response has no JSON object")
    value = json.loads(match.group(0))
    required = {"visible_flame", "confidence", "evidence_type", "reason"}
    if set(value) != required:
        raise ValueError(f"Qwen keys must be exactly {sorted(required)}")
    if type(value["visible_flame"]) is not int or value["visible_flame"] not in (0, 1):
        raise ValueError("visible_flame must be integer 0 or 1")
    confidence = value["confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be numeric in [0,1]")
    if value["evidence_type"] not in EVIDENCE_TYPES:
        raise ValueError("unknown evidence_type")
    if not isinstance(value["reason"], str) or not value["reason"].strip():
        raise ValueError("reason must be a non-empty string")
    return value


def fuse_qwen(yolo_pred: int, yolo_score: float, positive_votes: int, qwen: dict | None, config: dict) -> tuple[int, str]:
    """Apply the conservative, pre-registered semantic correction boundary."""
    if qwen is None:
        return yolo_pred, "qwen_unavailable_yolo_fallback"
    visible = int(qwen["visible_flame"])
    confidence = float(qwen["confidence"])
    if yolo_pred == 1 and visible == 0:
        can_veto = (
            confidence >= float(config["negative_confidence_min"])
            and yolo_score <= float(config["veto_score_max"])
            and positive_votes <= int(config["veto_positive_votes_max"])
        )
        return (0, "qwen_conservative_veto") if can_veto else (1, "protected_yolo_positive")
    if yolo_pred == 0 and visible == 1 and confidence >= float(config["positive_confidence_min"]):
        return 1, "qwen_high_confidence_rescue"
    return yolo_pred, "qwen_no_change"
