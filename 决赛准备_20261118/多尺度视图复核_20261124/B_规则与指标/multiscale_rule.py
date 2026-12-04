"""Per-image decision over the original, ordered H0 views."""
from dataclasses import dataclass
import math

T0 = 0.014730332884937525
T_GRID = (T0, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.97, 0.99)
G_GRID = (1.0, 2.0)
MID = range(1, 5)
SMALL = range(5, 21)
N_VIEWS = 21


def sigmoid(value):
    # Same stable implementation as H0.
    return 1 / (1 + math.exp(-value)) if value >= 0 else math.exp(value) / (1 + math.exp(value))


def area(box):
    left, top, right, bottom = box
    return (right - left) * (bottom - top)


def matches(medium, small):
    ml, mt, mr, mb = medium
    sl, st, sr, sb = small
    small_area = area(small)
    overlap = max(0, min(mr, sr) - max(ml, sl)) * max(0, min(mb, sb) - max(mt, st))
    return (area(medium) > small_area and 2 * ml <= sl + sr < 2 * mr
            and 2 * mt <= st + sb < 2 * mb and 5 * overlap >= 4 * small_area)


def geometry(boxes):
    if len(boxes) != N_VIEWS or any(len(box) != 4 or any(type(v) is not int for v in box) for box in boxes):
        raise ValueError("Expected 21 integer-coordinate half-open view boxes")
    x0, y0, width, height = boxes[0]
    if x0 != 0 or y0 != 0 or not all(0 <= l < r <= width and 0 <= t < b <= height for l, t, r, b in boxes):
        raise ValueError("View boxes must have positive area inside the original image")
    medium = {i: tuple(j for j in SMALL if matches(boxes[i], boxes[j])) for i in MID}
    return {0: (), **medium, **{j: tuple(i for i in MID if j in medium[i]) for j in SMALL}}


@dataclass(frozen=True)
class ViewEvidence:
    score: float
    max_logit: float
    winner: int
    neighbor_indices: tuple[int, ...]
    support_index: int | None
    support_logit: float | None

    @property
    def support_score(self):
        return None if self.support_logit is None else sigmoid(self.support_logit)

    @property
    def logit_gap(self):
        return None if self.support_logit is None else self.max_logit - self.support_logit


def summarize_views(boxes, logits):
    if len(logits) != N_VIEWS or any(type(v) not in (int, float) or not math.isfinite(v) for v in logits):
        raise ValueError("Expected 21 finite logits in H0 view order")
    adjacent = geometry(boxes)
    # max returns the first index when several views tie.
    winner = max(range(N_VIEWS), key=logits.__getitem__)
    neighbors = adjacent[winner]
    support = max(neighbors, key=logits.__getitem__) if neighbors else None
    return ViewEvidence(sigmoid(logits[winner]), logits[winner], winner, neighbors, support,
                        None if support is None else logits[support])


def decide(evidence, upper, gap):
    """Return an integer prediction and the reason for it."""
    if not math.isfinite(upper) or not T0 <= upper <= 1 or not math.isfinite(gap) or gap < 0:
        raise ValueError("Invalid high-score threshold or logit gap")
    if evidence.score < T0:
        return 0, "below_h0"
    if evidence.score >= upper:
        return 1, "high_score"
    if evidence.winner == 0:
        return 1, "full_image"
    if evidence.support_logit is None:
        return 1, "no_adjacent_match"
    if evidence.support_score < T0:
        return 0, "support_below_h0"
    if evidence.logit_gap > gap:
        return 0, "gap_too_large"
    return 1, "adjacent_support"


def predict(boxes, logits, upper, gap):
    return decide(summarize_views(boxes, logits), upper, gap)[0]

