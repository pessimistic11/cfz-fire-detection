"""Bootstrap CI for image-level F1 / P / R.

Pure stdlib, no ultralytics dependency. Used to attach 95% CIs to blind
eval reports.

Usage:
  python -m scripts.bootstrap_metric_ci \
      --scores-csv F:/AI/fire_project/runs/blind_eval/<dir>/per_image_scores.csv
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path


def _confusion(rows):
    tp = sum(1 for r in rows if r["true"] == 1 and r["pred"] == 1)
    fp = sum(1 for r in rows if r["true"] == 0 and r["pred"] == 1)
    fn = sum(1 for r in rows if r["true"] == 1 and r["pred"] == 0)
    tn = sum(1 for r in rows if r["true"] == 0 and r["pred"] == 0)
    return tp, fp, fn, tn


def _metrics(tp, fp, fn, tn):
    P = tp / max(1, tp + fp) if (tp + fp) else 0.0
    R = tp / max(1, tp + fn) if (tp + fn) else 0.0
    F = 2 * P * R / max(1e-9, P + R) if (P + R) else 0.0
    return P, R, F


def bootstrap_ci(scores_csv: Path, n_resamples: int = 2000, seed: int = 42,
                 stratified_by: str = "label", alpha: float = 0.05):
    """Stratified bootstrap (by true label) → F1, P, R 95% CIs.

    `scores_csv` must have columns: true_label, pred (0/1).
    """
    rows = list(csv.DictReader(open(scores_csv, encoding="utf-8-sig")))
    if not rows:
        raise SystemExit("empty scores csv")
    for r in rows:
        r["true"] = int(r.get("true_label", r.get("label", 0)))
        r["pred"] = int(r.get("pred", r.get("final_pred", 0)))

    # Stratified by label (so resamples preserve class balance)
    pos = [r for r in rows if r["true"] == 1]
    neg = [r for r in rows if r["true"] == 0]
    rng = random.Random(seed)
    Fs, Ps, Rs = [], [], []
    for _ in range(n_resamples):
        sample = [rng.choice(pos) for _ in range(len(pos))] + \
                 [rng.choice(neg) for _ in range(len(neg))]
        tp, fp, fn, tn = _confusion(sample)
        p, r, f = _metrics(tp, fp, fn, tn)
        Fs.append(f); Ps.append(p); Rs.append(r)
    Fs.sort(); Ps.sort(); Rs.sort()
    lo = int(alpha / 2 * n_resamples)
    hi = int((1 - alpha / 2) * n_resamples) - 1
    tp, fp, fn, tn = _confusion(rows)
    P, R, F = _metrics(tp, fp, fn, tn)
    return {
        "n": len(rows), "n_pos": len(pos), "n_neg": len(neg),
        "n_resamples": n_resamples, "alpha": alpha,
        "point": {"precision": round(P, 4), "recall": round(R, 4), "f1": round(F, 4),
                  "tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "f1_ci": [round(Fs[lo], 4), round(Fs[hi], 4)],
        "precision_ci": [round(Ps[lo], 4), round(Ps[hi], 4)],
        "recall_ci": [round(Rs[lo], 4), round(Rs[hi], 4)],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores-csv", required=True, type=Path)
    p.add_argument("--out", default=None, type=Path,
                   help="Optional path to write bootstrap.json (default: alongside csv)")
    p.add_argument("--n-resamples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    res = bootstrap_ci(args.scores_csv, n_resamples=args.n_resamples, seed=args.seed)
    print(json.dumps(res, indent=2))
    out = args.out or args.scores_csv.parent / "bootstrap.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()