"""CLI: python -m scripts.competition_delivery_20261014 <stage> [options]

stages:
  verify-source   re-hash frozen C1 assets against expectations (read-only)
  stage-release   copy the 76-file package into a new staging dir, byte-checked
  audit-anonymity scan released members for identity material (findings only)
  build-manifest  inventory C_delivery/attempt dir with SHAs into one JSON

Exit codes: 0 pass; 2 identity/binding failure; 3 usage error.
Stages never write outside --out-dir (staging target) except receipts.
No GPU, no network, no third-party imports.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import delivery_kit

SOURCE_PACKAGE_DEFAULT = "F:/AI/fire_project/dist/c1_combined_delivery_20261011/package_attempt3/c1_combined_20261011"
SOURCE_TAR_DEFAULT = "F:/AI/fire_project/dist/c1_combined_delivery_20261011/package_attempt3/c1_combined_20261011.tar"


def _write_receipt(path: Path, payload: dict) -> None:
    delivery_kit._write_json_exclusive(path, payload)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="role-C delivery kit")
    parser.add_argument("stage", choices=["verify-source", "stage-release", "audit-anonymity", "build-manifest"])
    parser.add_argument("--source", default=SOURCE_PACKAGE_DEFAULT, help="frozen package dir (read-only)")
    parser.add_argument("--tar", default=SOURCE_TAR_DEFAULT, help="frozen original tar (read-only)")
    parser.add_argument("--target", default=None, help="staging dir for stage-release")
    parser.add_argument("--out-dir", default=None, help="dir receiving receipts/manifests")
    parser.add_argument("--receipt-name", default=None, help="override receipt file name (exclusive create)")
    parser.add_argument("--extra-json", default=None, help="optional JSON with extra fields for build-manifest")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir) if args.out_dir else None
    try:
        if args.stage == "verify-source":
            report = delivery_kit.check_source_identity(Path(args.source), Path(args.tar))
            if out_dir is not None:
                name = args.receipt_name or "source_verification_20261014.json"
                _write_receipt(out_dir / name, report)
            print(report["pass"])
            return 0 if report["pass"] else 2

        if args.stage == "stage-release":
            if args.target is None:
                print("--target is required for stage-release", file=sys.stderr)
                return 3
            report = delivery_kit.stage_release(Path(args.source), Path(args.target))
            if out_dir is not None:
                name = args.receipt_name or "stage_release_20261014.json"
                _write_receipt(out_dir / name, report)
            print(report["pass"])
            return 0 if report["pass"] else 2

        if args.stage == "audit-anonymity":
            report = delivery_kit.audit_anonymity(Path(args.source))
            if out_dir is not None:
                name = args.receipt_name or "anonymity_audit_20261014.json"
                _write_receipt(out_dir / name, report)
            print(json.dumps({"findings": len(report["findings"]), "members_scanned": len(report["members_scanned"])}, ensure_ascii=False))
            return 0

        if args.stage == "build-manifest":
            if args.source is None or out_dir is None:
                print("--source (attempt dir) and --out-dir are required", file=sys.stderr)
                return 3
            extra = {}
            if args.extra_json:
                with open(args.extra_json, "r", encoding="utf-8") as f:
                    extra = json.load(f)
            manifest = delivery_kit.build_manifest(Path(args.source), out_dir / "C_delivery_manifest_20261014.json", extra)
            print(json.dumps({"entries": len(manifest["entries"])}, ensure_ascii=False))
            return 0

    except delivery_kit.IdentityError as exc:
        print(f"identity failure: {exc}", file=sys.stderr)
        return 2
    return 3


if __name__ == "__main__":
    sys.exit(main())
