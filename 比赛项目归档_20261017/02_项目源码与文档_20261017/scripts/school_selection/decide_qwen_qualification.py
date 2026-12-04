"""Apply the frozen fold-1 Qwen qualification gate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def decide(base: dict, adapter: dict, gate: dict) -> dict:
    specificity = adapter.get("specificity")
    if specificity is None:
        specificity = adapter["tn"] / (adapter["tn"] + adapter["fp"]) if adapter["tn"] + adapter["fp"] else 0.0
    checks = {
        "member_count": int(adapter["n"]) == int(gate["expected_members"]),
        "both_prediction_classes": adapter["tp"] + adapter["fp"] > 0 and adapter["tn"] + adapter["fn"] > 0,
        "f1": float(adapter["f1"]) >= float(gate["minimum_f1"]),
        "recall": float(adapter["recall"]) >= float(gate["minimum_recall"]),
        "specificity": float(specificity) >= float(gate["minimum_specificity"]),
        "f1_gain": float(adapter["f1"]) - float(base["f1"]) >= float(gate["minimum_f1_gain_over_base"]),
    }
    return {
        "qualified": all(checks.values()),
        "checks": checks,
        "base": {key: base[key] for key in ("n", "tp", "fp", "fn", "tn", "precision", "recall", "f1")},
        "adapter": {**{key: adapter[key] for key in ("n", "tp", "fp", "fn", "tn", "precision", "recall", "f1")}, "specificity": specificity},
        "f1_gain": float(adapter["f1"]) - float(base["f1"]),
        "formal_five_fold_unlocked": all(checks.values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refuse existing output: {args.output}")
    base = json.loads(args.base.read_text(encoding="utf-8"))
    adapter = json.loads(args.adapter.read_text(encoding="utf-8"))
    config = json.loads(args.config.read_text(encoding="utf-8"))
    gate = {"expected_members": config["evaluation"]["members"], **config["qualification_gate"]}
    result = decide(base, adapter, gate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

