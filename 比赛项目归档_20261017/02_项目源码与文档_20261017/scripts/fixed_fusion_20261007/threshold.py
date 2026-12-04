"""Exact fixed threshold rule, aggregate equal scores without rounding."""
import math
from fractions import Fraction
from .common import IntegrityError

def select(scores, labels):
    if len(scores) != len(labels) or not scores or set(labels) != {0, 1}:
        raise IntegrityError('Calibration pool must contain both official classes')
    if any(type(y) is not int for y in labels) or any(not math.isfinite(s) or not 0 <= s <= 1 for s in scores):
        raise IntegrityError('Invalid threshold input')
    groups = {}
    for s, y in zip(scores, labels):
        counts = groups.setdefault(float(s), [0, 0])
        counts[y] += 1
    u = sorted(groups)
    pos = sum(labels); tp, fp, fn, tn = pos, len(labels)-pos, 0, 0
    best = None
    for k in range(len(u)+1):
        if k:
            ng, pg = groups[u[k-1]]
            tp -= pg; fn += pg; fp -= ng; tn += ng
        if k == 0:
            t, w, kind = u[0]/2, u[0], 'all_positive'
        elif k < len(u):
            lo, hi = u[k-1], u[k]
            t = (lo+hi)/2
            if t <= lo: t = hi
            w, kind = hi-lo, 'middle'
        else:
            lo = u[-1]; t = (lo+1)/2
            if t <= lo: t = math.nextafter(lo, math.inf)
            w, kind = 1-lo, 'all_negative'
        c = {'tp':tp, 'fp':fp, 'fn':fn, 'tn':tn}
        key = (Fraction(2*tp, max(1,2*tp+fp+fn)), Fraction(tp,pos), w, -t)
        if best is None or key > best[0]:
            best = key, {'threshold':t, 'plateau_width':w, 'kind':kind, 'confusion':c}
    return {**best[1], 'n_candidates':len(u)+1}
