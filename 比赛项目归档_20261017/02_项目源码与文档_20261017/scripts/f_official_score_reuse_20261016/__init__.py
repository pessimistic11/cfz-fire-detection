"""F_official score-reuse task CLI (frozen candidate; no training, no new thresholds).

Commands (per the task book):
  prepare    --protocol <path> --run-root <dir>
  verify     --run-root <dir> --stage inputs|engineering
  sourcediff --run-root <dir> [--prior <prior run root>]
  anchor     --run-root <dir> --device 0
  anchor     --run-root <dir> --reuse-prior <prior run root>   (CPU evidence-reuse bridge)
  review     --run-root <dir> --stage g0|g1
  score      --run-root <dir> --g0 <signed G0> --device 0
  merge      --run-root <dir>
  derive     --run-root <dir>
  accept     --run-root <dir> --independent
  package    --run-root <dir> --prepare-only
  package    --run-root <dir> --g1 <signed G1>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="scripts.f_official_score_reuse_20261016")
    sub = parser.add_subparsers(dest="command", required=True)

    def with_run_root(sub_parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
        sub_parser.add_argument("--run-root", required=True)
        return sub_parser

    p = with_run_root(sub.add_parser("prepare"))
    p.add_argument("--protocol", default=None)
    p.add_argument("--workers", type=int, default=8)

    p = with_run_root(sub.add_parser("verify"))
    p.add_argument("--stage", required=True, choices=["inputs", "engineering"])

    p = with_run_root(sub.add_parser("anchor"))
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--reuse-prior", default=None,
                   help="CPU evidence-reuse bridge: path to a prior attempt run root whose GPU anchor "
                        "evidence is reused under full SHA binding (no GPU work)")

    p = with_run_root(sub.add_parser("sourcediff"))
    p.add_argument("--prior", default=None, help="prior attempt run root (default: attempt1_20261016)")

    p = with_run_root(sub.add_parser("review"))
    p.add_argument("--stage", required=True, choices=["g0", "g1"])

    p = with_run_root(sub.add_parser("score"))
    p.add_argument("--g0", required=True)
    p.add_argument("--device", type=int, default=0)

    with_run_root(sub.add_parser("merge"))
    with_run_root(sub.add_parser("derive"))

    p = with_run_root(sub.add_parser("accept"))
    p.add_argument("--independent", action="store_true")
    p.add_argument("--g0", default=None)

    p = with_run_root(sub.add_parser("package"))
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--g1", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    from . import common

    run_root = Path(args.run_root)

    if args.command == "prepare":
        from .prepare_stage import run_prepare
        protocol = Path(args.protocol) if args.protocol else common.PROTOCOL_PATH
        receipt = run_prepare(run_root, protocol_path=protocol, workers=args.workers)
        print(f"PREPARED members={receipt['images_rehashed']} members_sha256={receipt['members_sha256']}")
        return 0

    if args.command == "verify":
        if args.stage == "inputs":
            from .verify_stage import verify_inputs
            receipt = verify_inputs(run_root)
        else:
            from .verify_stage import verify_engineering
            receipt = verify_engineering(run_root)
        print(f"VERIFY {args.stage} pass={receipt['pass']}")
        return 0

    if args.command == "sourcediff":
        from .sourcediff import run_sourcediff
        prior = Path(args.prior) if args.prior else common.PRIOR_ANCHOR_RUN_ROOT
        doc = run_sourcediff(run_root, prior_root=prior)
        identical = all(entry["byte_identical"] for entry in doc["numeric_path_files"].values())
        print(f"SOURCEDIFF changed={doc['counts']['changed']} added={doc['counts']['added']} "
              f"removed={doc['counts']['removed']} numeric_identical={identical}")
        return 0

    if args.command == "anchor":
        from .anchor_stage import run_anchor, run_anchor_reuse
        if args.reuse_prior:
            comparison = run_anchor_reuse(run_root, prior_root=Path(args.reuse_prior))
            print(f"ANCHOR REUSE pass={comparison['pass']} mode={comparison['mode']}")
        else:
            comparison = run_anchor(run_root, device=args.device)
            print(f"ANCHOR DONE pass={comparison['pass']}")
        return 0

    if args.command == "review":
        from .review_materials import write_g0_draft, write_g1_draft
        if args.stage == "g0":
            result = write_g0_draft(run_root)
        else:
            result = write_g1_draft(run_root)
        print(f"REVIEW {args.stage} draft={result['draft']} sha={result['draft_sha256']}")
        return 0

    if args.command == "score":
        from .score_stage import run_score
        stage = run_score(run_root, g0_path=Path(args.g0), device=args.device)
        print(f"SCORE ALL_SHARDS_VERIFIED seconds={stage['total_seconds']:.1f}")
        return 0

    if args.command == "merge":
        from .score_stage import run_merge
        receipt = run_merge(run_root)
        print(f"MERGE VERIFIED rows={receipt['rows']} positive={receipt['positive']} csv_sha={receipt['csv_sha256'][:12]}")
        return 0

    if args.command == "derive":
        from .derive_stage import run_derive
        receipt = run_derive(run_root)
        print(f"DERIVED positive={receipt['positive']} json_sha={receipt['json_sha256'][:12]}")
        return 0

    if args.command == "accept":
        from .accept_stage import run_accept
        aggregate = run_accept(run_root, independent=args.independent,
                               g0_path=Path(args.g0) if args.g0 else None)
        print(f"ACCEPTED_EVIDENCE_COMPLETE aggregate_sha={aggregate['aggregate_sha256'][:12]}")
        return 0

    if args.command == "package":
        from .package_stage import run_package
        if args.prepare_only and args.g1:
            raise SystemExit("package takes either --prepare-only or --g1, not both")
        result = run_package(run_root, prepare_only=args.prepare_only,
                             g1_path=Path(args.g1) if args.g1 else None)
        print(f"PACKAGE {result['mode']} target={result['target']}")
        return 0

    raise SystemExit(f"unknown command: {args.command}")


if __name__ == "__main__":
    sys.exit(main())
