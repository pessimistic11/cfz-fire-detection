"""Strictly verify an N3 upload bundle before spending GPU time."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_bundle(root: Path, *, verify_all_hashes: bool = True) -> dict:
    required = [
        "bundle_manifest.json", "n3_config.json", "yolo11n.pt",
        "manifests/official1100_grouped_folds.csv", "manifests/fold_summary.json",
        "scripts/n3_cloud_runner.py", "scripts/n3_calibrate_oof.py",
    ]
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"missing bundle files: {missing}")
    payload = json.loads((root / "bundle_manifest.json").read_text(encoding="utf-8"))
    with (root / "manifests" / "official1100_grouped_folds.csv").open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1100 or sum(int(row["label"]) for row in rows) != 864:
        raise ValueError("official manifest count/labels changed")
    image_names = {path.name for path in (root / "dataset" / "images" / "all").iterdir() if path.is_file()}
    label_stems = {path.stem for path in (root / "dataset" / "labels" / "all").iterdir() if path.is_file()}
    expected_names = {row["file_name"] for row in rows}
    if image_names != expected_names:
        raise ValueError("bundle image members differ from manifest")
    if label_stems != {Path(name).stem for name in expected_names}:
        raise ValueError("bundle label members differ from manifest")
    checked = 0
    if verify_all_hashes:
        expected = {row["path"]: row for row in payload["files"]}
        for relative, record in expected.items():
            path = root / relative
            if not path.is_file() or path.stat().st_size != int(record["bytes"]) or sha256_file(path) != record["sha256"]:
                raise ValueError(f"bundle hash/size mismatch: {relative}")
            checked += 1
    return {
        "ok": True, "members": len(rows), "positives": 864, "negatives": 236,
        "folds": sorted({int(row["fold"]) for row in rows}), "hashes_checked": checked,
        "pretrained_sha256": sha256_file(root / "yolo11n.pt"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, default=Path("."))
    parser.add_argument("--quick", action="store_true", help="skip the full file hash pass")
    args = parser.parse_args(argv)
    print(json.dumps(verify_bundle(args.bundle_root.resolve(), verify_all_hashes=not args.quick), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
