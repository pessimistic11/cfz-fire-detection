"""A3 feasibility diagnostic: statistical-prior veto separability.

Question (theory map, route A3): do the 158 N3 false-positive negatives
(smoke/steam/lights/overexposure) carry global image-statistics signatures
that separate them from the 78 true negatives, under source-aware checks?

This is a DIAGNOSTIC, not a formal candidate: no gate claims, no submission
implications.  Pure CPU; uses only the frozen authoritative OOF + official
images.  Output: features.csv, auc_summary.json, README.md under
F:/AI/fire_project/runs/stats_veto_feasibility_20261001.
"""
from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.yolo_hardneg_retrain_20261001 import protocol as P

FROZEN = P.FROZEN_THRESHOLD
OUT = Path("F:/AI/fire_project/runs/stats_veto_feasibility_20261001")
IMAGE_DIR = P.RUN_ROOT / "dataset" / "images" / "all"

FEATURES = (
    "highlight_ratio_95", "highlight_ratio_98", "mean_v", "median_v",
    "sat_mean", "sat_p90", "warm_ratio", "rb_mean", "bright_warm_ratio", "gray_bright_ratio",
)


def extract(path: Path) -> dict[str, float]:
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    v = arr.max(axis=2)
    delta = v - arr.min(axis=2)
    sat = np.where(v > 0, delta / np.maximum(v, 1e-6), 0.0)
    warm = (r > 1.15 * b) & (r > 0.39)
    return {
        "highlight_ratio_95": float((v >= 0.95).mean()),
        "highlight_ratio_98": float((v >= 0.98).mean()),
        "mean_v": float(v.mean()),
        "median_v": float(np.median(v)),
        "sat_mean": float(sat.mean()),
        "sat_p90": float(np.percentile(sat, 90)),
        "warm_ratio": float(warm.mean()),
        "rb_mean": float((r - b).mean()),
        "bright_warm_ratio": float((warm & (v > 0.8)).mean()),
        "gray_bright_ratio": float(((sat < 0.12) & (v > 0.85)).mean()),
    }


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney AUC of feature separating pos (higher) vs neg."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.concatenate([pos, neg])
    ranks = np.empty(len(order), dtype=float)
    sort_idx = np.argsort(order, kind="stable")
    sorted_vals = order[sort_idx]
    i = 0
    while i < len(sorted_vals):
        j = i
        while j + 1 < len(sorted_vals) and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        ranks[sort_idx[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    r_pos = ranks[:len(pos)].sum()
    n_pos, n_neg = len(pos), len(neg)
    return float((r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    oof_rows = P.load_authoritative_oof()
    negatives = [row for row in oof_rows if row["true_label"] == 0]
    fp_names = {row["file_name"] for row in negatives if row["ensemble_score"] >= FROZEN}
    tn_names = {row["file_name"] for row in negatives if row["ensemble_score"] < FROZEN}
    if len(fp_names) != P.HARD_NEG_EXPECTED or len(tn_names) != 78:
        raise ValueError(f"cohort mismatch: fp={len(fp_names)} tn={len(tn_names)}")

    feature_rows = []
    begin = time.time()
    for row in oof_rows:
        name = row["file_name"]
        feats = extract(IMAGE_DIR / name)
        feats["file_name"] = name
        feats["true_label"] = row["true_label"]
        feats["n3_score"] = row["ensemble_score"]
        feats["cohort"] = "FP" if name in fp_names else ("TN" if name in tn_names else "POS")
        feats["source_family"] = row["source_family"]
        feature_rows.append(feats)
    elapsed = time.time() - begin

    with (OUT / "features.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(feature_rows[0].keys()))
        writer.writeheader()
        writer.writerows(feature_rows)

    fp = [r for r in feature_rows if r["cohort"] == "FP"]
    tn = [r for r in feature_rows if r["cohort"] == "TN"]
    summary: dict = {"n_fp": len(fp), "n_tn": len(tn), "seconds": elapsed,
                     "feature_auc_overall": {}, "feature_auc_per_source": {}, "notes": []}
    for feat in FEATURES:
        pos_vals = np.array([r[feat] for r in fp])
        neg_vals = np.array([r[feat] for r in tn])
        summary["feature_auc_overall"][feat] = auc(pos_vals, neg_vals)
        per_source = {}
        for source in sorted({r["source_family"] for r in feature_rows}):
            sp = np.array([r[feat] for r in fp if r["source_family"] == source])
            sn = np.array([r[feat] for r in tn if r["source_family"] == source])
            per_source[source] = auc(sp, sn)
        summary["feature_auc_per_source"][feat] = per_source

    # Source-wise logistic check on the three strongest overall features,
    # trained on 4 sources' FP/TN, evaluated on the held-out source (AUC).
    ranked = sorted(FEATURES, key=lambda f: abs(summary["feature_auc_overall"][f] - 0.5), reverse=True)
    top3 = ranked[:3]
    summary["logistic_top3_features"] = top3

    def logistic_fit(X: np.ndarray, y: np.ndarray, iters: int = 3000, lr: float = 0.5) -> np.ndarray:
        # design() already supplies the bias column.
        w = np.zeros(X.shape[1], dtype=np.float64)
        for _ in range(iters):
            p = 1.0 / (1.0 + np.exp(-(X @ w)))
            grad = X.T @ (p - y) / len(y)
            w -= lr * grad
        return w

    sources = sorted({r["source_family"] for r in feature_rows})
    logo_auc = {}
    for held in sources:
        train = [r for r in feature_rows if r["source_family"] != held and r["cohort"] in ("FP", "TN")]
        test = [r for r in feature_rows if r["source_family"] == held and r["cohort"] in ("FP", "TN")]
        if not test or not any(r["cohort"] == "FP" for r in test) or not any(r["cohort"] == "TN" for r in test):
            logo_auc[held] = None
            continue
        means = np.array([np.mean([r[f] for r in train]) for f in top3], dtype=np.float64)
        stds = np.array([np.std([r[f] for r in train]) + 1e-9 for f in top3], dtype=np.float64)

        def design(rows: list[dict]) -> np.ndarray:
            X = np.array([[(r[f] - means[i]) / stds[i] for i, f in enumerate(top3)] for r in rows], dtype=np.float64)
            return np.concatenate([X, np.ones((len(X), 1), dtype=np.float64)], axis=1)

        Xtr = design(train)
        ytr = np.array([1.0 if r["cohort"] == "FP" else 0.0 for r in train])
        w = logistic_fit(Xtr, ytr)
        Xte = design(test)
        scores = 1.0 / (1.0 + np.exp(-(Xte @ w)))
        yte = np.array([1.0 if r["cohort"] == "FP" else 0.0 for r in test])
        logo_auc[held] = auc(scores[yte == 1], scores[yte == 0])
    summary["logistic_logo_auc"] = logo_auc
    summary["notes"] = [
        "diagnostic only: separability of the 158 N3 false positives vs 78 true negatives, "
        "no gate claims; LOGO logistic trained on FP/TN of 4 sources, AUC on held-out source.",
    ]

    (OUT / "auc_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"feature_auc_overall": summary["feature_auc_overall"],
                      "logistic_top3": top3, "logistic_logo_auc": logo_auc}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
