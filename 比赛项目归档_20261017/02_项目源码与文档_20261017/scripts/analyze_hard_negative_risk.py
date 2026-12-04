"""Analyze hard-negative risk in a candidate's false positives.

Categorizes FP images by their `category` field (smoke_no_flame,
clear_background, etc.) and reports FP-rate per category. Used to
decide whether a candidate is safe to promote: if FP concentrates in
high-risk categories (smoke_no_flame / clear_background), the candidate
likely over-reports fire on innocuous scenes.

Usage:
  python -m scripts.analyze_hard_negative_risk \\
      --scores F:/AI/fire_project/runs/<dir>/per_image_scores.csv \\
      --out F:/AI/fire_project/runs/<dir>/hardneg_risk.md
"""
from __future__ import annotations
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


HIGH_RISK = {"smoke_no_flame", "clear_background"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scores", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()

    rows = list(csv.DictReader(open(args.scores, encoding="utf-8-sig")))
    by_cat = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "n": 0})
    for r in rows:
        c = r.get("category", "unknown")
        t = int(r.get("true_label", r.get("true", 0)))
        pr = int(r.get("pred", r.get("final_pred", 0)))
        by_cat[c]["n"] += 1
        if t == 1 and pr == 1: by_cat[c]["tp"] += 1
        elif t == 0 and pr == 1: by_cat[c]["fp"] += 1
        elif t == 1 and pr == 0: by_cat[c]["fn"] += 1
        else: by_cat[c]["tn"] += 1

    md = ["# Hard-negative risk analysis",
          "",
          "| Category | n | FP | FN | FP_rate | high_risk |",
          "|---|---:|---:|---:|---:|:---:|"]
    high_risk_fp_total = 0
    low_risk_fp_total = 0
    for c in sorted(by_cat):
        d = by_cat[c]
        n = d["n"]; fp = d["fp"]
        rate = fp / n if n else 0
        is_high = "⚠️" if c in HIGH_RISK else ""
        md.append(f"| {c} | {n} | {fp} | {d['fn']} | {rate:.3f} | {is_high} |")
        if c in HIGH_RISK: high_risk_fp_total += fp
        else: low_risk_fp_total += fp

    md.append("")
    md.append(f"**HIGH-RISK FP total**: {high_risk_fp_total}")
    md.append(f"**LOW-RISK  FP total**: {low_risk_fp_total}")
    md.append("")
    if high_risk_fp_total > 0:
        md.append("⚠️ Some FPs fall in high-risk categories (smoke_no_flame / clear_background). "
                 "Consider retraining or a tighter threshold before promoting this candidate.")
    else:
        md.append("✅ No FP in high-risk categories — safe to promote from FP-structure perspective.")

    args.out.write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {args.out}  HIGH={high_risk_fp_total}  LOW={low_risk_fp_total}")


if __name__ == "__main__":
    main()