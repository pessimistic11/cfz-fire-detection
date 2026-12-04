"""Frozen pixel evidence and same-image decision, with no model initialization."""

import hashlib
import io
import json
import math
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image, ImageOps


_PROTOCOL_PATH = Path(__file__).with_name("protocol_20261124.json")
PROTOCOL_SHA256 = "1a3648f92e60cb57f8ae2d862400c635c1b46703419ca7f1f95cf4ac44600fde"
_protocol_bytes = _PROTOCOL_PATH.read_bytes()
if hashlib.sha256(_protocol_bytes).hexdigest() != PROTOCOL_SHA256:
    raise ValueError(f"Frozen protocol SHA-256 mismatch: {_PROTOCOL_PATH}")
_PROTOCOL = json.loads(_protocol_bytes)
VISUAL = _PROTOCOL["visual"]
BRIGHT = _PROTOCOL["bright"]
HSV = _PROTOCOL["hsv_control"]
DETECTOR = _PROTOCOL["detector"]
PAIR = _PROTOCOL["matching"]
LIGHT_LABELS = frozenset(DETECTOR["light_labels"])


def decode_rgb(raw):
    """Read original RGB pixels in the same EXIF coordinate frame as V_official."""
    with Image.open(io.BytesIO(raw), formats=["JPEG", "PNG"]) as source:
        return np.asarray(ImageOps.exif_transpose(source).convert("RGB"))


def probability(logit):
    if logit >= 0:
        return 1 / (1 + math.exp(-logit))
    exponent = math.exp(logit)
    return exponent / (1 + exponent)


def context_box(box, width, height):
    """Scale a half-open rectangle about its center and round outward."""
    left, top, right, bottom = box
    scale_num, scale_den = DETECTOR["context_scale_ratio"]
    margin_den = 2 * scale_den
    margin_x = ((right - left) * (scale_num - scale_den) + margin_den - 1) // margin_den
    margin_y = ((bottom - top) * (scale_num - scale_den) + margin_den - 1) // margin_den
    return [max(0, left - margin_x), max(0, top - margin_y),
            min(width, right + margin_x), min(height, bottom + margin_y)]


def _number(value, what):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"Expected a number for {what}: {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Nonfinite {what}: {value!r}")
    return result


def _int_box(box, width, height):
    if len(box) != 4 or any(type(item) is not int for item in box):
        raise ValueError(f"Expected integer XYXY: {box!r}")
    left, top, right, bottom = box
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError(f"Visual box outside image or empty: {box!r}")
    return list(box)


def _component_rle(labels, label, box, dx, dy):
    left, top, right, bottom = box
    component = labels[top:bottom, left:right] == label
    # A signed difference of each padded row gives alternating starts and ends.
    edges = np.diff(np.pad(component.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    ys, xs = np.nonzero(edges)
    return [[int(y) + top + dy, int(start) + left + dx, int(end) + left + dx]
            for y, start, end in zip(ys[::2], xs[::2], xs[1::2])]


def _bright_evidence(gray, box):
    left, top, right, bottom = box
    crop = gray[top:bottom, left:right]
    threshold = max(BRIGHT["min_y_inclusive"],
                    int(np.percentile(crop, BRIGHT["quantile"], method=BRIGHT["quantile_method"])))
    num, labels, stats, centroids = cv2.connectedComponentsWithStatsWithAlgorithm(
        (crop >= threshold).astype(np.uint8), BRIGHT["connectivity"], cv2.CV_32S, cv2.CCL_SAUF)
    valid = [label for label in range(1, num)
             if stats[label, cv2.CC_STAT_AREA] >= BRIGHT["min_component_pixels_inclusive"]]
    weights = np.bincount(labels.ravel(), weights=(crop.astype(np.int16) - BRIGHT["weight_offset"]).ravel(),
                          minlength=num)
    valid.sort(key=lambda label: (-weights[label], stats[label, cv2.CC_STAT_TOP],
                                  stats[label, cv2.CC_STAT_LEFT], label))
    components = []
    ratio_num, ratio_den = BRIGHT["relative_weight_min_inclusive_ratio"]
    offset = BRIGHT["pixel_center_offset"]
    for label in valid:
        if int(weights[label]) * ratio_den < int(weights[valid[0]]) * ratio_num:
            break
        x, y, width, height, area = map(int, stats[label])
        bbox = [x, y, x + width, y + height]
        cx, cy = centroids[label]
        components.append({
            "label": label, "area": area, "weight": int(weights[label]),
            "box": [x + left, y + top, x + width + left, y + height + top],
            "centroid": [float(cx) + left + offset, float(cy) + top + offset],
            "rle": _component_rle(labels, label, bbox, left, top),
        })
    area_num, area_den = BRIGHT["max_component_view_area_inclusive_ratio"]
    insufficient = []
    if not components:
        insufficient.append("no_valid_bright_component")
    if len(components) > BRIGHT["max_significant_components_inclusive"]:
        insufficient.append("too_many_significant_components")
    if any(c["area"] * area_den > crop.size * area_num for c in components):
        insufficient.append("oversized_significant_component")
    return {"threshold_y": threshold, "view_area": crop.size, "valid_component_count": len(valid),
            "components": components, "insufficient_reasons": insufficient}


def analyze_image(rgb, view_boxes, logits, *, hsv_control=False):
    """Extract frozen single-image evidence from uint8 EXIF-corrected RGB."""
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Image must be an EXIF-corrected HxWx3 uint8 RGB array")
    height, width = rgb.shape[:2]
    if not width or not height:
        raise ValueError("Image is empty")
    if len(view_boxes) != VISUAL["views"] or len(logits) != VISUAL["views"]:
        raise ValueError("Expected 21 ordered boxes and logits")
    boxes = [_int_box(box, width, height) for box in view_boxes]
    values = [_number(value, "visual logit") for value in logits]
    whole = [0, 0, width, height]
    if boxes[VISUAL["full_index"]] != whole:
        raise ValueError("First visual box must be the whole image")
    highest = values.index(max(values))
    p = probability(values[highest])
    control = int(p >= VISUAL["fire_p_min_inclusive"])
    expanded = context_box(boxes[highest], width, height) if control else None
    bright = _bright_evidence(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), boxes[highest]) if control else None
    result = {"width": width, "height": height, "boxes": boxes, "logits": values, "p": p,
              "highest_view_index": highest, "highest_view_box": boxes[highest], "baseline_visual": control,
              "whole_crop": whole, "context_crop": expanded if expanded != whole else None,
              "bright": bright}
    if hsv_control:
        red = False
        if control:
            h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
            red = bool(np.any(((h <= HSV["hue_max_inclusive"]) | (h >= HSV["hue_min_inclusive"]))
                              & (s >= HSV["saturation_min_inclusive"]) & (v >= HSV["value_min_inclusive"])))
        result["baseline_visual_hsv"] = int(red)
    return result


def _detection(detection, view, width, height):
    label = detection["text_label"]
    if not isinstance(label, str):
        raise ValueError(f"Expected string text_label: {label!r}")
    normalized = re.sub(r"^[\s.]+|[\s.]+$", "", label.lower())
    score = _number(detection["score"], "detector score")
    if not 0 <= score <= 1:
        raise ValueError(f"Detector score outside [0, 1]: {score}")
    if len(detection["box"]) != 4:
        raise ValueError(f"Expected detector box in XYXY: {detection['box']!r}")
    raw = [_number(v, "detector coordinate") for v in detection["box"]]
    clipped = [max(0.0, min(x, limit)) for x, limit in zip(raw, (width, height, width, height))]
    left, top, right, bottom = clipped
    if right <= left or bottom <= top:
        status = "empty_box"
    elif normalized == DETECTOR["flame_label"]:
        status = "flame"
    elif normalized not in LIGHT_LABELS:
        status = "unrecognized_phrase"
    elif score < DETECTOR["light_min_score_inclusive"]:
        status = "light_below_min_score"
    else:
        area_num, area_den = DETECTOR["light_box_image_area_max_inclusive_ratio"]
        area = (right - left) * (bottom - top)
        status = "light_box_too_large" if area * area_den > width * height * area_num else "light"
    return {"view": view, "text_label": label, "normalized_text_label": normalized, "score": score,
            "box_input": raw, "box": clipped, "kind": status}


def _detector_evidence(evidence, rows):
    if not evidence["baseline_visual"]:
        if rows and (len(rows) != 1 or rows[0].get("status") != "not_triggered"
                     or rows[0].get("view") is not None or rows[0].get("crop") is not None
                     or rows[0].get("detections") != []):
            raise ValueError("Unexpected detector output for below-threshold image")
        return "not_triggered", []
    expected = {"whole": evidence["whole_crop"]}
    if evidence["context_crop"] is not None:
        expected["context"] = evidence["context_crop"]
    by_view = {}
    for row in rows:
        view = row.get("view")
        if row.get("status") != "ok":
            raise ValueError(f"Detector did not complete view {view}: {row.get('error', row.get('status'))}")
        if view not in expected or view in by_view:
            raise ValueError(f"Unexpected or duplicate detector view: {view!r}")
        if _int_box(row["crop"], evidence["width"], evidence["height"]) != expected[view]:
            raise ValueError(f"Detector crop mismatch for {view}: {row['crop']!r} != {expected[view]!r}")
        if not isinstance(row["detections"], list):
            raise ValueError(f"Expected detections list for {view}")
        by_view[view] = row["detections"]
    if by_view.keys() != expected.keys():
        raise ValueError(f"Missing detector views: {sorted(expected.keys() - by_view.keys())}")
    detections = [_detection(det, view, evidence["width"], evidence["height"])
                  for view in expected for det in by_view[view]]
    return "ok" if detections else "ok_no_boxes", detections


def _inside(point, box):
    x, y = point
    left, top, right, bottom = box
    return left <= x < right and top <= y < bottom


def _pair_component(component, detections):
    matches = []
    coverage_num, coverage_den = PAIR["light_min_component_pixel_coverage_inclusive_ratio"]
    offset = BRIGHT["pixel_center_offset"]
    for index, detection in enumerate(detections):
        if detection["kind"] != "light":
            continue
        left, top, right, bottom = detection["box"]
        first_x = math.ceil(left - offset)
        end_x = math.ceil(right - offset)
        covered = sum(max(0, min(end, end_x) - max(start, first_x))
                      for y, start, end in component["rle"] if top <= y + offset < bottom)
        center = _inside(component["centroid"], detection["box"])
        matches.append({"detection_index": index, "centroid_inside": center, "covered_pixels": covered,
                        "coverage": covered / component["area"],
                        "matched": center and covered * coverage_den >= component["area"] * coverage_num})
    return matches


def decide(evidence, detector_rows=()):
    """Combine analyze_image evidence and B's output for the same image."""
    status, detections = _detector_evidence(evidence, detector_rows)
    decision = {"detector_status": status, "detections": detections, "matches": [],
                "flame_indices": [i for i, det in enumerate(detections) if det["kind"] == "flame"],
                "protected_view_indices": [], "unmatched_component_labels": []}
    if not evidence["baseline_visual"]:
        return dict(decision, prediction=0, reasons=["visual_below_threshold"])
    bright = evidence["bright"]
    if bright["insufficient_reasons"]:
        reasons = list(bright["insufficient_reasons"])
        if decision["flame_indices"]:
            reasons.append("detector_flame")
        return dict(decision, prediction=1, reasons=reasons)

    matched_centers = []
    for component in bright["components"]:
        pairs = _pair_component(component, detections)
        decision["matches"].append({"component_label": component["label"], "light_pairs": pairs})
        if any(pair["matched"] for pair in pairs):
            matched_centers.append(component["centroid"])
        else:
            decision["unmatched_component_labels"].append(component["label"])

    decision["protected_view_indices"] = [
        i for i, (box, logit) in enumerate(zip(evidence["boxes"], evidence["logits"]))
        if box != evidence["whole_crop"] and probability(logit) >= VISUAL["fire_p_min_inclusive"]
        and not any(_inside(center, box) for center in matched_centers)
    ]
    reasons = []
    if decision["flame_indices"]:
        reasons.append("detector_flame")
    if decision["unmatched_component_labels"]:
        reasons.append("unmatched_bright_component")
    if decision["protected_view_indices"]:
        reasons.append("high_score_view_separate_from_matched_light")
    return dict(decision, prediction=int(bool(reasons)), reasons=reasons or ["all_bright_components_match_light"])


def recheck(rgb, view_boxes, logits, detector_rows=(), *, hsv_control=False):
    """Decide one image from corrected RGB and its two model outputs."""
    evidence = analyze_image(rgb, view_boxes, logits, hsv_control=hsv_control)
    return {**evidence, **decide(evidence, detector_rows)}
