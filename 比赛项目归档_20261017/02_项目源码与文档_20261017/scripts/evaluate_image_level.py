"""Image-level F1 evaluator with category breakdown.

Tiny utility used by ad-hoc F1 reporting (CLI eval, multi-scale sweep
post-processing). Differs from `evaluate_blind_image_level.py` in that
this is *not* the official blind-eval script — it accepts a CSV of
(file_name, pred, true_label) and computes overall + per-category
metrics, writing a Markdown table.

Usage:
  python -m scripts.evaluate_image_level \\
      --scores F:/AI/fire_project/runs/<dir>/per_image_scores.csv \\
      --labels F:/AI/fire_project/datasets/fire_yolo/labels_image.json \\
      --out F:/AI/fire_project/runs/<dir>/image_level_eval.json
"""
from __future__ import annotations
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def load_scores(p: Path) -> list[dict]:
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def load_labels(p: Path) -> dict:
    raw = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return {e["file_name"]: (int(e["label"]), e.get("category", ""))
                for e in raw if "file_name" in e}
    return {fn: (int(v), "") for fn, v in raw.items()}


def confusion(rows):
    tp = fp = fn = tn = 0
    for r in rows:
        t, p_ = r["true"], int(r["pred"])
        if t == 1 and p_ == 1: tp += 1
        elif t == 0 and p_ == 1: fp += 1
        elif t == 1 and p_ == 0: fn += 1
        else: tn += 1
    return tp, fp, fn, tn


def metrics(tp, fp, fn, tn):
    P = tp / max(1, tp + fp) if (tp + fp) else 0
    R = tp / max(1, tp + fn) if (tp + fn) else 0
    return P, R, 2 * P * R / max(1e-9, P + R) if (P + R) else 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scores", required=True, type=Path)
    p.add_argument("--labels", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()

    labels = load_labels(args.labels)
    rows = []
    for r in load_scores(args.scores):
        fn = r["file_name"]
        if fn not in labels:
            continue
        true, cat = labels[fn]
        rows.append({"file_name": fn, "true": true,
                     "pred": int(r.get("pred", r.get("final_pred", 0))),
                     "category": cat})
    if not rows:
        raise SystemExit("no rows after intersecting scores with labels")
    tp, fp, fn, tn = confusion(rows)
    P, R, F = metrics(tp, fp, fn, tn)
    pc = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "n": 0})
    for r in rows:
        c = r["category"] or "unknown"
        pc[c]["n"] += 1
        if r["true"] == 1 and r["pred"] == 1: pc[c]["tp"] += 1
        elif r["true"] == 0 and r["pred"] == 1: pc[c]["fp"] += 1
        elif r["true"] == 1 and r["pred"] == 0: pc[c]["fn"] += 1
        else: pc[c]["tn"] += 1
    per_cat = {}
    for c, d in pc.items():
        p_, r_, f_ = metrics(d["tp"], d["fp"], d["fn"], d["tn"])
        per_cat[c] = {"n": d["n"], "precision": round(p_, 4),
                      "recall": round(r_, 4), "f1": round(f_, 4),
                      "tp": d["tp"], "fp": d["fp"], "fn": d["fn"], "tn": d["tn"]}
    result = {
        "overall": {"precision": round(P, 4), "recall": round(R, 4), "f1": round(F, 4),
                    "tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "n_total": len(rows), "per_category": per_cat,
    }
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"F1={F:.4f}  P={P:.4f}  R={R:.4f}  TP={tp} FP={fp} FN={fn} TN={tn}")
    for c, s in sorted(per_cat.items()):
        print(f"  {c:25s} n={s['n']:3d} F1={s['f1']:.3f} P={s['precision']:.3f} R={s['recall']:.3f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()