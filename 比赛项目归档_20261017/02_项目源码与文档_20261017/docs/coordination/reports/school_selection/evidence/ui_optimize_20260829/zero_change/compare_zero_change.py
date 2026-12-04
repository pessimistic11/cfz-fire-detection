"""Compare before/after prediction snapshots for the zero-change acceptance.

Usage:
    .venv-school-demo/Scripts/python.exe .agent_tmp/ui_optimize_20260829/compare_zero_change.py

Exits non-zero if any decision-relevant field differs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BEFORE = HERE / "baseline" / "prediction_baseline.json"
AFTER = HERE / "after" / "prediction_baseline.json"


def diff_node(path: str, before, after, diffs: list[str]) -> None:
    if type(before) is not type(after):
        diffs.append(f"{path}: type {type(before).__name__} -> {type(after).__name__}")
        return
    if isinstance(before, dict):
        for key in sorted(set(before) | set(after)):
            if key not in before:
                diffs.append(f"{path}.{key}: only in AFTER ({after[key]!r})")
            elif key not in after:
                diffs.append(f"{path}.{key}: only in BEFORE ({before[key]!r})")
            else:
                diff_node(f"{path}.{key}", before[key], after[key], diffs)
    elif isinstance(before, list):
        if len(before) != len(after):
            diffs.append(f"{path}: list length {len(before)} -> {len(after)}")
            return
        for index, (b, a) in enumerate(zip(before, after)):
            diff_node(f"{path}[{index}]", b, a, diffs)
    elif before != after:
        diffs.append(f"{path}: {before!r} -> {after!r}")


def main() -> None:
    before = json.loads(BEFORE.read_text(encoding="utf-8"))
    after = json.loads(AFTER.read_text(encoding="utf-8"))
    diffs: list[str] = []
    diff_node("baseline", before, after, diffs)

    print(f"before: {BEFORE}")
    print(f"after:  {AFTER}")
    if diffs:
        print(f"\nMISMATCHES ({len(diffs)}):")
        for item in diffs:
            print(" -", item)
        sys.exit(1)
    print("\nRESULT: 预测零变化 PASS — 所有决策相关字段逐值一致")


if __name__ == "__main__":
    main()
