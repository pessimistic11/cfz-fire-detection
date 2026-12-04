"""CLI for the N3 three-threshold portfolio rev2 run (see RUNBOOK_20261016.md).

Engineering-revision commands (all from the project root, python from the recorded venv):

  python -m scripts.n3_threshold_portfolio_rev2_20261016 prepare --protocol P --run-root R
  python -m scripts.n3_threshold_portfolio_rev2_20261016 envprobe --run-root R
  python -m scripts.n3_threshold_portfolio_rev2_20261016 bridge --run-root R
  python -m scripts.n3_threshold_portfolio_rev2_20261016 sourcediff --run-root R
  python -m scripts.n3_threshold_portfolio_rev2_20261016 anchor --run-root R          # evaluation-only, no GPU
  python -m scripts.n3_threshold_portfolio_rev2_20261016 replay --run-root R          # receipt re-evaluation, no GPU
  python -m scripts.n3_threshold_portfolio_rev2_20261016 oof --run-root R             # CPU diagnostics only if explicitly desired
  python -m scripts.n3_threshold_portfolio_rev2_20261016 battery --run-root R         # optional; evidence is reused by default
  python -m scripts.n3_threshold_portfolio_rev2_20261016 verify --run-root R --stage inputs|engineering
  python -m scripts.n3_threshold_portfolio_rev2_20261016.review_materials --run-root R --stage g0
  # FRESH rev2 G0 signed by the coordinating reviewer -> release/engineering_release_rev2_20261016.json
  python -m scripts.n3_threshold_portfolio_rev2_20261016 score --run-root R --release R/release/engineering_release_rev2_20261016.json --device 0
  python -m scripts.n3_threshold_portfolio_rev2_20261016 derive --run-root R
  python -m scripts.n3_threshold_portfolio_rev2_20261016 accept --run-root R --independent
  python -m scripts.n3_threshold_portfolio_rev2_20261016.review_materials --run-root R --stage g1
  # G1 signed by the independent reviewer -> acceptance/G1_signoff_rev2_20261016.json
  python -m scripts.n3_threshold_portfolio_rev2_20261016 package --run-root R

No anchor worker and no GPU replay commands exist in rev2: GPU anchor reruns are forbidden
by the rev2 instruction; the frozen attempt1 raw evidence is re-evaluated instead.
"""
from __future__ import annotations

import argparse
import json
import sys

from .common import DEFAULT_RUN_ROOT, PROTOCOL_PATH, PYTHON_EXE


def _print(payload) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=1, default=str)
    if len(text) > 4000:
        text = text[:4000] + "\n... (truncated for console; full receipt on disk)"
    print(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="scripts.n3_threshold_portfolio_rev2_20261016", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    item = sub.add_parser("prepare")
    item.add_argument("--protocol", default=str(PROTOCOL_PATH))
    item.add_argument("--run-root", default=str(DEFAULT_RUN_ROOT))
    item.add_argument("--workers", type=int, default=8)

    item = sub.add_parser("verify")
    item.add_argument("--run-root", default=str(DEFAULT_RUN_ROOT))
    item.add_argument("--stage", required=True, choices=["inputs", "engineering", "scores", "merged", "acceptance", "delivery"])

    item = sub.add_parser("envprobe")
    item.add_argument("--run-root", default=str(DEFAULT_RUN_ROOT))

    item = sub.add_parser("bridge")
    item.add_argument("--run-root", default=str(DEFAULT_RUN_ROOT))

    item = sub.add_parser("sourcediff")
    item.add_argument("--run-root", default=str(DEFAULT_RUN_ROOT))

    item = sub.add_parser("battery")
    item.add_argument("--run-root", default=str(DEFAULT_RUN_ROOT))

    item = sub.add_parser("oof")
    item.add_argument("--run-root", default=str(DEFAULT_RUN_ROOT))

    item = sub.add_parser("anchor")
    item.add_argument("--run-root", default=str(DEFAULT_RUN_ROOT))

    item = sub.add_parser("replay")
    item.add_argument("--run-root", default=str(DEFAULT_RUN_ROOT))

    item = sub.add_parser("score")
    item.add_argument("--run-root", default=str(DEFAULT_RUN_ROOT))
    item.add_argument("--release", required=True)
    item.add_argument("--device", default="0")

    item = sub.add_parser("derive")
    item.add_argument("--run-root", default=str(DEFAULT_RUN_ROOT))

    item = sub.add_parser("accept")
    item.add_argument("--run-root", default=str(DEFAULT_RUN_ROOT))
    item.add_argument("--independent", action="store_true", required=True)

    item = sub.add_parser("package")
    item.add_argument("--run-root", default=str(DEFAULT_RUN_ROOT))

    args = parser.parse_args(argv)

    if args.command == "prepare":
        from .prepare_stage import run_prepare

        _print(run_prepare(args.run_root, protocol_path=args.protocol, workers=args.workers))
    elif args.command == "verify":
        from .verify_stage import run_verify

        result = run_verify(args.run_root, args.stage)
        _print(result)
        return 0 if result.get("pass") else 2
    elif args.command == "envprobe":
        from .env_report import write_environment_report

        report, path = write_environment_report(args.run_root)
        _print({"environment": str(path), "environment_sha256": report["environment_sha256"],
                "pip_check_exit": report["pip_check"]["exit_code"], "gpu": report["gpu"]})
    elif args.command == "bridge":
        from .bridge_stage import run_bridge

        result = run_bridge(args.run_root)
        _print({"pass": result["pass"], "artifacts": len(result["artifact_copies"]),
                "raw_anchor": result["raw_anchor_files_count"],
                "env_reuse_valid": result["environment_comparison"]["env_reuse_valid"]})
        return 0 if result["pass"] else 2
    elif args.command == "sourcediff":
        from .source_diff_stage import run_source_diff

        result = run_source_diff(args.run_root)
        _print({"pass": result["pass"], "counts": result["counts"],
                "numeric_ok": result["numeric_files_byte_identical"],
                "unclassified": result["unclassified_changes"]})
        return 0 if result["pass"] else 2
    elif args.command == "battery":
        from .battery_stage import run_preprocess_battery, run_unit_battery

        battery = run_preprocess_battery(args.run_root)
        pytest_receipt = run_unit_battery(args.run_root, PYTHON_EXE)
        _print({"preprocess_battery_pass": battery["pass"], "pytest_pass": pytest_receipt["pass"],
                "pytest_exit": pytest_receipt["exit_code"]})
        return 0 if battery["pass"] and pytest_receipt["pass"] else 2
    elif args.command == "oof":
        from .oof_stage import run_oof_diagnostics

        _print(run_oof_diagnostics(args.run_root))
    elif args.command == "anchor":
        from .anchor_stage import run_anchor_eval

        result = run_anchor_eval(args.run_root)
        _print({"comparison_pass": result["pass"], "blocks": len(result["results"]),
                "max_single_seed": result["max_single_seed_error_overall"],
                "max_ensemble": result["max_ensemble_error_overall"]})
        return 0 if result["pass"] else 2
    elif args.command == "replay":
        from .oof_stage import run_replay_reeval

        result = run_replay_reeval(args.run_root)
        _print({"replay_reeval_pass": result["pass"],
                "bounded_vs_reference": result["bounded_vs_reference_on_this_platform"]["max_abs_diff"]})
        return 0 if result["pass"] else 2
    elif args.command == "score":
        from .score_stage import run_score

        result = run_score(args.run_root, release_path=args.release, device=args.device)
        _print({"merged": result["merged"]["rows"], "csv_sha256": result["merged"]["csv_sha256"]})
    elif args.command == "derive":
        from .derive_stage import run_derive

        result = run_derive(args.run_root)
        _print({"candidates": {k: v["positive"] for k, v in result["candidates"].items()}})
    elif args.command == "accept":
        from .accept_stage import run_accept

        result = run_accept(args.run_root, independent=args.independent)
        _print({"state": result["state"], "decision": result["decision"]})
    elif args.command == "package":
        from .package_stage import run_package

        result = run_package(args.run_root)
        _print({"state": result["state"], "submission_ready": result["submission_ready"],
                "recheck_pass": result["offline_recheck"]["pass"]})
    else:  # pragma: no cover
        parser.error(f"unknown command: {args.command}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
