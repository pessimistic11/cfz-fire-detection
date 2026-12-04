"""CPU verification of geometric, numerical and five-fold invariants."""
from collections import Counter
from dataclasses import replace
import math
from pathlib import Path
import tempfile
import time

import b_multiscale_eval as audit
import multiscale_rule as rule
from PIL import UnidentifiedImageError


def assert_error(function, expected=ValueError):
    try:
        function()
    except expected:
        return
    raise AssertionError(f"Expected {expected.__name__}")


def synthetic():
    assert rule.matches((2, 0, 12, 11), (0, 0, 10, 10))
    assert not rule.matches((3, 0, 13, 11), (0, 0, 10, 10))
    assert not rule.matches((0, 0, 10, 10), (0, 0, 10, 10))
    assert not rule.matches((10, 0, 30, 20), (0, 0, 10, 10))
    boxes = audit.h0_view_boxes()(100, 100)
    paired = rule.geometry(boxes)
    assert paired[0] == ()
    assert all(len(paired[i]) == 1 for i in rule.SMALL)
    assert sum(len(paired[i]) for i in rule.MID) == len(rule.SMALL)
    assert all(s in paired[m] for s in rule.SMALL for m in paired[s])

    logits = [-9.0] * 21
    logits[5] = logits[6] = 0.0
    neighbor = paired[5][0]
    logits[neighbor] = -1.0
    evidence = rule.summarize_views(boxes, logits)
    assert evidence.winner == 5 and evidence.support_index == neighbor
    assert rule.decide(evidence, 0.9, 1) == (1, "adjacent_support")
    assert rule.decide(replace(evidence, support_logit=math.nextafter(-1.0, -math.inf)), 0.9, 1) == (
        0, "gap_too_large")
    assert rule.decide(replace(evidence, support_logit=-2.0), 0.9, 2) == (1, "adjacent_support")
    assert rule.decide(evidence, 0.5, 0) == (1, "high_score")
    assert rule.decide(replace(evidence, score=rule.T0), rule.T0, 0) == (1, "high_score")
    assert rule.decide(replace(evidence, score=math.nextafter(rule.T0, 0)), rule.T0, 0) == (0, "below_h0")
    boundary_logit = math.log(rule.T0 / (1 - rule.T0))
    while rule.sigmoid(boundary_logit) < rule.T0:
        boundary_logit = math.nextafter(boundary_logit, math.inf)
    below_logit = math.nextafter(boundary_logit, -math.inf)
    assert rule.sigmoid(below_logit) < rule.T0 <= rule.sigmoid(boundary_logit)
    assert rule.decide(replace(evidence, support_logit=below_logit), 0.9, 8) == (0, "support_below_h0")
    assert rule.decide(replace(evidence, support_logit=boundary_logit), 0.9, 8) == (1, "adjacent_support")

    logits[0] = 0.0
    winner_all = rule.summarize_views(boxes, logits)
    assert winner_all.winner == 0 and rule.decide(winner_all, 0.9, 0) == (1, "full_image")
    logits[0] = -9.0
    logits[neighbor] = 0.0
    medium = rule.summarize_views(boxes, logits)
    assert medium.winner == neighbor and medium.support_index == 5
    assert rule.decide(medium, 0.9, 0) == (1, "adjacent_support")
    separated = [(0, 0, 100, 100)] + [(0, 0, 60, 60)] * 4 + [(70, 70, 100, 100)] * 16
    logits[neighbor] = -3.0
    assert rule.decide(rule.summarize_views(separated, logits), 0.9, 0) == (1, "no_adjacent_match")
    assert_error(lambda: rule.summarize_views(boxes, logits[:-1]))
    assert_error(lambda: rule.summarize_views(boxes, [math.nan, *logits[1:]]))
    assert_error(lambda: rule.summarize_views(boxes, [math.inf, *logits[1:]]))
    assert_error(lambda: rule.summarize_views([(0, 0, 0, 100), *boxes[1:]], logits))
    assert_error(lambda: rule.decide(evidence, 0.1, math.nan))
    # Frozen decoder fails on malformed images before touching model state.
    forward = audit.h0_view_boxes().__globals__["VisualInference"]
    with tempfile.TemporaryDirectory(dir=audit.HERE) as temporary:
        bad = Path(temporary) / "bad.png"
        bad.write_bytes(b"invalid image")
        assert_error(lambda: object.__new__(forward).score(bad), UnidentifiedImageError)
        assert_error(lambda: object.__new__(forward).score(Path(temporary) / "missing.jpg"), FileNotFoundError)


def true_geometry():
    baseline = audit.read_json(audit.OLD_H0)["per_image"]
    boxes_for = audit.h0_view_boxes()
    counts = Counter()
    for row in baseline:
        adjacent = rule.geometry(boxes_for(row["width"], row["height"]))
        counts.update(len(adjacent[small]) for small in rule.SMALL)
    assert len(baseline) == 1200 and counts == {1: 19200}, counts
    return {"frozen_original_dimensions": len(baseline), "small_frames_by_matching_medium_count": dict(counts)}


def test_pipeline():
    labels = audit.labels_d(audit.INPUT_LABELS)
    folds = audit.ensure_protocol(audit.INPUT_LABELS, labels)
    assert Counter(folds.values()) == {i: 160 for i in range(5)}
    for counts in audit.read_json(audit.PROTOCOL)["stratum_counts_by_fold"].values():
        assert max(counts) - min(counts) <= 1
    boxes = audit.h0_view_boxes()(100, 100)
    # Synthetic construct: H0 hits both classes, the multiscale rule removes
    # only unsupported lower-confidence negatives and all true fires survive.
    views = {}
    for key, row in labels.items():
        logits = [-10.0] * 21
        if row["fire_label"] == 1:
            logits[0] = -3.0
        else:
            logits[5] = -2.0
        views[key] = rule.summarize_views(boxes, logits)
    passing, passing_flips, frozen = audit.evaluate_d(labels, views, folds)
    assert passing["decision"] == "ADVANCE_TO_D_RETROSPECTIVE_R"
    assert passing["oof_metrics"]["multiscale"]["human_unweighted"]["tp"] == 57
    assert passing["oof_metrics"]["multiscale"]["human_unweighted"]["fp"] == 0
    assert passing["oof_metrics"]["fixed"]["human_unweighted"]["fp"] == 227
    assert len(passing_flips) == len(frozen) == 743
    constant = rule.summarize_views(boxes, [0.0] * 21)
    stopped, _, frozen = audit.evaluate_d(labels, dict.fromkeys(labels, constant), folds)
    assert stopped["decision"] == "STOP" and frozen is None
    assert stopped["gates"]["avoids_lower_fixed_f1_without_small_fire_gain"]
    return {"fold_sizes": dict(Counter(folds.values())), "synthetic_outcomes": [passing["decision"], stopped["decision"]]}


def main():
    started = time.perf_counter()
    synthetic()
    receipt = {
        "status": "PASS",
        "checks": ["integer 80% overlap, strict area and half-open center",
                   "middle/small winner and earliest tie", "U=t0, inclusive top and support thresholds",
                   "gap exactly 1 and 2", "global/high/unmatched pass-through", "malformed views, NaN, infinity",
                   "sealed decoder missing/bad image", "fold size, strata, fit gates and both decisions"],
        "original_geometry": true_geometry(), "pipeline": test_pipeline(),
        "protocol": audit.bind(audit.PROTOCOL), "verify_script": audit.bind(Path(__file__)),
        "seconds": round(time.perf_counter() - started, 3),
    }
    path = audit.HERE / "B_边界与折成员核验_20261124.json"
    audit.write(path, receipt)
    print(receipt)


if __name__ == "__main__":
    main()

