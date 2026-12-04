"""The one frozen threshold rule: exact F1, recall, widest empty plateau, lower boundary.

Semantics equal scripts/rev2_full_review_20261007/statistics.py choose_threshold (the
attempt2-fixed rule): every distinct decision set is enumerated over the exact-rational
F1; adjacent representable floats with no representable midpoint use the upper endpoint so
that rounding can never include a lower-scored sample; prediction is score >= threshold.
"""
import math
from fractions import Fraction

from .common import InputError


def _bit(value):
    if type(value) is int and value in (0, 1):
        return value
    if type(value) is str and value in ('0', '1'):
        return int(value)
    raise InputError('Expected integer 0/1 label, got ' + repr(value))


def _probability(value):
    if type(value) not in (int, float, str) or type(value) is bool:
        raise InputError('Probability must be a number, not bool or container')
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise InputError('Invalid probability') from exc
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise InputError('Probability outside finite [0,1]: ' + repr(value))
    return result


def confusion(labels, scores, threshold):
    result = {'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0}
    for label, score in zip(labels, scores):
        predicted = score >= threshold
        result[('tp' if predicted else 'fn') if label else ('fp' if predicted else 'tn')] += 1
    return result


def metrics(confusion_counts):
    tp, fp, fn, tn = (confusion_counts[key] for key in ('tp', 'fp', 'fn', 'tn'))
    n = tp + fp + fn + tn
    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn, 'n': n,
            'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            'recall': tp / (tp + fn) if tp + fn else None,
            'precision': tp / (tp + fp) if tp + fp else None,
            'specificity': tn / (fp + tn) if fp + tn else None}


def choose_threshold(labels, scores):
    """Return (threshold, confusion, trace) for one pool under the frozen rule."""
    labels = [_bit(value) for value in labels]
    scores = [_probability(value) for value in scores]
    if not labels or len(labels) != len(scores):
        raise InputError('Empty or mismatched threshold members')
    groups = {}
    for label, score in zip(labels, scores):
        pos, neg = groups.get(score, (0, 0))
        groups[score] = pos + label, neg + 1 - label
    values = sorted(groups)
    total_pos = sum(labels)
    tp, fp, removed = total_pos, len(labels) - total_pos, 0
    best, chosen, trace = None, None, []
    for low, high in zip([0.0] + values, values + [1.0]):
        representative = (low + high) / 2
        # Consecutive representable floats may have no representable midpoint; with >=,
        # using low would include that sample and change the plateau, so use the upper
        # endpoint, which still represents the intended (low, high] rule.
        midpoint_unrepresentable = high > low and representative <= low
        if midpoint_unrepresentable:
            representative = high
        while removed < len(values) and values[removed] < representative:
            pos, neg = groups[values[removed]]
            tp -= pos
            fp -= neg
            removed += 1
        fn = total_pos - tp
        denominator = 2 * tp + fp + fn
        rank = (Fraction(2 * tp, denominator) if denominator else Fraction(0),
                Fraction(tp, total_pos) if total_pos else Fraction(0),
                high - low, -representative)
        trace.append({'interval': [low, high], 'representative': representative,
                      'midpoint_unrepresentable': midpoint_unrepresentable,
                      'f1': float(rank[0]), 'recall': float(rank[1]), 'width': high - low})
        if best is None or rank > best:
            best, chosen = rank, representative
    # The score=1 terminal interval cannot exclude score=1; recompute the real confusion
    # at the chosen representative instead of interpreting a degenerate interval.
    final = confusion(labels, scores, chosen)
    trace.append({'chosen': chosen, 'confusion': final, 'metrics': metrics(final)})
    return chosen, final, trace


def cross_check_statistics(labels, scores, threshold):
    """Optional local equivalence check against the independent review implementation."""
    try:
        from scripts.rev2_full_review_20261007.statistics import choose_threshold as independent
    except Exception:  # noqa: BLE001 - sklearn/numpy may be absent on the execution host
        return {'available': False}
    value, counts = independent(labels, scores)
    return {'available': True, 'equal': value == threshold and counts == confusion(labels, scores, threshold),
            'independent_threshold': value}
