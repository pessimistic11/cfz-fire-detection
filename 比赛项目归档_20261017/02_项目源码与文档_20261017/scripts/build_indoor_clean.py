"""CLI entry point for the Indoor Fire Smoke clean builder.

See :file:`docs/superpowers/specs/2026-07-26-indoor-clean-builder-design.md`
§7 for the contract. The CLI is pure stdlib + PyYAML + Pillow (only for
dHash); it never imports torch / ultralytics / transformers.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from scripts.indoor_clean.pipeline import PipelineError, build_clean_manifests


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="build_indoor_clean.py",
        description=(
            "Indoor Fire Smoke clean builder (Step 1-7). "
            "Reads Roboflow YOLO export; emits train/holdout splits, "
            "manifest SHA-256s, dedup log, quarantine list. "
            "Refuses to overwrite existing output directories."
        ),
    )
    parser.add_argument(
        "--source-pool",
        required=True,
        help="Absolute path to the Indoor Fire Smoke Roboflow export root.",
    )
    parser.add_argument(
        "--train-out",
        required=True,
        help="Destination directory for the cleaned 80% train split.",
    )
    parser.add_argument(
        "--holdout-out",
        required=True,
        help="Destination directory for the 20% indoor_domain_holdout split.",
    )
    parser.add_argument(
        "--salt",
        default="indoor_clean_2026_07_26",
        help="Salt for the deterministic 80/20 family-group split hash.",
    )
    parser.add_argument(
        "--cross-sha-pool",
        action="append",
        default=[],
        help=(
            "Optional directory whose image bytes are checked for exact-SHA "
            "collisions with the cleaned pool. Pass multiple times for "
            "multiple pools. The official train pool is recommended."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run every read-only step but do not write train/holdout directories.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the PipelineResult summary dict as canonical JSON bytes.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        result = build_clean_manifests(
            source_pool=args.source_pool,
            train_out=args.train_out,
            holdout_out=args.holdout_out,
            salt=args.salt,
            cross_sha_pool=tuple(args.cross_sha_pool),
            dry_run=args.dry_run,
        )
    except PipelineError as exc:
        sys.stderr.write(f"build_indoor_clean: pipeline error: {exc}\n")
        return 3
    if args.json:
        sys.stdout.write(json.dumps(result.summary, indent=2, sort_keys=True))
        sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())