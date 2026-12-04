"""Multi-candidate submission factory.

Reads configs/candidates_val.yaml, runs each candidate via the right
predict_submit_*.py (single / ensemble / triggered_slice), validates
each submission JSON, and writes a summary.json + per-candidate details.
"""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml


def run_one(candidate: dict, args, output_dir: Path) -> dict:
    name = candidate["name"]
    sub_path = output_dir / f"submission_{name}.json"
    details_path = output_dir / f"submission_{name}.details.csv"
    common = [
        "--images-dir", str(args.images_dir),
        "--output-json-path", str(sub_path),
        "--threshold", str(candidate["threshold"]),
        "--device", args.device,
    ]

    mode = candidate["mode"]
    if mode == "single":
        cmd = [sys.executable, "-m", "scripts.predict_submit_json",
               "--model", candidate["model"]] + common
    elif mode == "ensemble":
        cmd = [sys.executable, "-m", "scripts.predict_submit_ensemble_json"]
        for m in candidate["models"]:
            cmd += ["--model", m["path"], "--weight", str(m["weight"])]
        cmd += common
    elif mode == "triggered_slice":
        # The triggered-slice runner takes --candidates + --candidate.
        cmd = [sys.executable, "-m", "scripts.predict_submit_triggered_slice_fusion_json",
               "--candidates", str(args.candidates_yaml),
               "--candidate", name,
               "--images-dir", str(args.images_dir),
               "--output-dir", str(output_dir),
               "--device", args.device]
    else:
        return {"name": name, "submission_path": str(sub_path), "valid": False,
                "errors": [f"unsupported mode: {mode}"], "return_code": -1}

    print(f"\n>> {name} ({mode})", flush=True)
    rc = subprocess.run(cmd, capture_output=True, text=True)
    print(rc.stdout[-400:] if rc.stdout else "", flush=True)
    if rc.returncode != 0:
        print(f"  [stderr] {rc.stderr[-300:]}", file=sys.stderr, flush=True)
        return {"name": name, "submission_path": str(sub_path),
                "valid": False, "errors": [rc.stderr.strip()],
                "return_code": rc.returncode}

    if not sub_path.exists():
        return {"name": name, "submission_path": str(sub_path),
                "valid": False, "errors": ["submission.json not written"],
                "return_code": rc.returncode}
    submission = json.loads(sub_path.read_text())
    pos = sum(1 for v in submission.values() if v == 1)
    neg = sum(1 for v in submission.values() if v == 0)
    return {
        "name": name, "submission_path": str(sub_path),
        "valid": True, "errors": [],
        "entry_count": len(submission),
        "positive_count": pos, "negative_count": neg,
        "return_code": 0,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--candidates", required=True, type=Path)
    p.add_argument("--images-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--device", default="0")
    p.add_argument("--only", default="",
                   help="If set, only run candidate with this name.")
    args = p.parse_args()

    # Runtime blind-path guard: refuse to predict on any blind pool or
    # the lockbox. The check runs before any model load or directory read.
    from scripts.blind_path_guard import assert_not_blind_path
    args.images_dir = assert_not_blind_path(args.images_dir, kind="--images-dir")

    cfg = yaml.safe_load(args.candidates.read_text(encoding="utf-8"))
    args.candidates_yaml = args.candidates
    output_dir = Path(cfg.get("output_dir", args.output_dir))
    if output_dir != args.output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for c in cfg["candidates"]:
        if args.only and c["name"] != args.only:
            continue
        results.append(run_one(c, args, output_dir))

    summary = {
        "total": len(results),
        "valid": sum(1 for r in results if r.get("valid")),
        "invalid": sum(1 for r in results if not r.get("valid")),
        "candidates": results,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()