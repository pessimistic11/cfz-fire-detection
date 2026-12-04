"""Metrics and threshold rules; all-negative sources deliberately have null F1/AUC."""
from __future__ import annotations

import math
from bisect import bisect_left


def summarize(labels, scores=None, threshold=None, predictions=None):
    labels = [int(y) for y in labels]
    if not labels or any(y not in (0, 1) for y in labels):
        raise ValueError("nonempty binary labels required")
    if scores is not None:
        scores = [float(s) for s in scores]
        if len(scores) != len(labels) or any(not math.isfinite(s) or not 0 <= s <= 1 for s in scores):
            raise ValueError("scores must be finite probabilities matching labels")
    if predictions is None:
        predictions = [int(s >= threshold) for s in scores]
    predictions = list(predictions)
    if len(predictions) != len(labels) or any(type(p) is not int or p not in (0, 1) for p in predictions):
        raise ValueError("integer binary predictions required")
    tp = sum(y == 1 and p == 1 for y, p in zip(labels, predictions))
    fp = sum(y == 0 and p == 1 for y, p in zip(labels, predictions))
    fn = sum(y == 1 and p == 0 for y, p in zip(labels, predictions))
    tn = sum(y == 0 and p == 0 for y, p in zip(labels, predictions))
    pos, neg = tp + fn, fp + tn
    result = {"n": len(labels), "positive": pos, "negative": neg, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
              "precision": tp / (tp + fp) if tp + fp else 0.0,
              "recall": tp / pos if pos else None, "specificity": tn / neg if neg else None,
              "f1": 2 * tp / (2 * tp + fp + fn) if pos else None,
              "positive_rate": (tp + fp) / len(labels), "roc_auc": None, "pr_auc": None, "average_precision": None}
    if scores is not None and pos and neg:
        from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score
        precision, recall, _ = precision_recall_curve(labels, scores)
        result.update(roc_auc=float(roc_auc_score(labels, scores)), pr_auc=float(auc(recall, precision)),
                      average_precision=float(average_precision_score(labels, scores)))
    return result


def choose_threshold(labels, scores, recall_floor=0.94):
    """Inclusive score>=T. Cover boundaries and every score-free interval."""
    labels = [int(y) for y in labels]
    scores = [float(s) for s in scores]
    summarize(labels, scores, threshold=0.0)
    if not any(labels):
        raise ValueError("threshold calibration needs positive examples")
    values = sorted(set([0.0, 1.0] + scores))
    candidates = [(v, 0.0, v, v) for v in values]
    candidates += [((a+b)/2, b-a, a, b) for a, b in zip(values, values[1:]) if a < b]
    ordered = sorted(zip(scores, labels))
    ordered_scores = [s for s, y in ordered]
    prefix_positive = [0]
    for score, label in ordered:
        prefix_positive.append(prefix_positive[-1] + label)
    positives = sum(labels)
    negatives = len(labels)-positives
    eligible = []
    for threshold, width, lower, upper in candidates:
        index = bisect_left(ordered_scores, threshold)
        tp = positives-prefix_positive[index]
        fp = len(labels)-index-tp
        fn, tn = positives-tp, negatives-fp
        metrics = {"n": len(labels), "positive": positives, "negative": negatives,
                   "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                   "f1": 2*tp/(2*tp+fp+fn), "recall": tp/positives,
                   "precision": tp/(tp+fp) if tp+fp else 0.0,
                   "specificity": tn/negatives if negatives else None,
                   "positive_rate": (tp+fp)/len(labels)}
        if metrics["recall"] >= recall_floor:
            eligible.append({"threshold": threshold, "plateau_width": width, "lower": lower, "upper": upper, "metrics": metrics})
    if not eligible:
        raise ValueError("no threshold satisfies recall constraint")
    return max(eligible, key=lambda c: (c["metrics"]["f1"], c["metrics"]["recall"], c["plateau_width"], -c["threshold"]))
