"""Append-only blind evaluation record CSV.

Helper for the discipline described in
`docs/validation/independent_validation_protocol.md` §4: every formal
blind eval appends one row to docs/validation/blind_eval_records.md
with a strict schema. This script lets the eval pipeline do that
append reliably (in CSV form), without manual editing of the markdown
ledger.

Usage:
  python -m scripts.append_blind_eval_record \\
      --date 2026-07-15 --candidate risk_aware_slicecomp_conf014 \\
      --pool blind_val_v1_dev \\
      --frozen-yaml configs/frozen_candidates/20260715_120000.yaml \\
      --f1-ci 0.85,0.88 --p 0.94 --r 0.92 \\
      --key-category clear_background --notes "clean baseline"
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime
from pathlib import Path


SCHEMA = [
    "date", "candidate", "eval_pool", "frozen_yaml",
    "f1_ci", "P", "R", "key_category", "pollution", "notes",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--record-path", default=Path("docs/validation/blind_eval_records.md"),
                   type=Path)
    p.add_argument("--date", required=True)
    p.add_argument("--candidate", required=True)
    p.add_argument("--eval-pool", required=True)
    p.add_argument("--frozen-yaml", required=True)
    p.add_argument("--f1-ci", required=True, help='e.g. "0.85,0.88"')
    p.add_argument("--P", type=float, required=True)
    p.add_argument("--R", type=float, required=True)
    p.add_argument("--key-category", default="")
    p.add_argument("--pollution", default="no")
    p.add_argument("--notes", default="")
    args = p.parse_args()

    args.record_path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not args.record_path.exists()
    with open(args.record_path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SCHEMA)
        if is_new:
            w.writeheader()
        w.writerow({
            "date": args.date,
            "candidate": args.candidate,
            "eval_pool": args.eval_pool,
            "frozen_yaml": args.frozen_yaml,
            "f1_ci": args.f1_ci,
            "P": args.P,
            "R": args.R,
            "key_category": args.key_category,
            "pollution": args.pollution,
            "notes": args.notes,
        })
    print(f"appended to {args.record_path}")


if __name__ == "__main__":
    main()