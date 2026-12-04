"""Build the offline-data B5 five-fold training bundle for an NVIDIA 4090 host."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "requirements-b5-reviewer.txt",
    "configs/school_selection_20260826/b5_candidate_reviewer.json",
    "runs/school_selection_20260826/stage4/b5_oof_proposals_formal_v2.jsonl",
    "artifacts/torch_cache/hub/checkpoints/mobilenet_v3_small-047dcff4.pth",
    "data/b5_20260826_v2/crop_manifest.csv",
    "data/b5_20260826_v2/build_summary.json",
    "scripts/school_selection/__init__.py",
    "scripts/school_selection/core.py",
    "scripts/school_selection/official_json.py",
    "scripts/school_selection/unified_infer.py",
    "scripts/school_selection/generate_b5_oof_proposals.py",
    "scripts/school_selection/build_b5_crops.py",
    "scripts/school_selection/train_b5_reviewer.py",
    "scripts/cloud/run_b5_five_fold.sh",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(output_dir: Path) -> dict:
    staging = output_dir / "b5_4090_bundle"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    inventory = []
    sources = [ROOT / value for value in FILES]
    sources.extend(sorted((ROOT / "data/b5_20260826_v2/crops").glob("*.jpg")))
    # Label-blind held-out inference must score every OOF proposal from the
    # original image. Training crops alone are insufficient and using only
    # label-selected crops would leak ground-truth selection into evaluation.
    sources.extend(sorted(
        path for path in (ROOT / "dist/n3_nvidia_20260820/dataset/images/all").iterdir() if path.is_file()
    ))
    for source in sources:
        if not source.is_file():
            raise FileNotFoundError(source)
        relative = source.relative_to(ROOT)
        target = staging / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        inventory.append({"path": relative.as_posix(), "bytes": target.stat().st_size, "sha256": sha256(target)})
    manifest = {
        "schema_version": 1,
        "protocol": "b5_mobilenetv3_small_source_isolated_oof_v1",
        "files": len(inventory),
        "bytes": sum(item["bytes"] for item in inventory),
        "inventory": inventory,
    }
    (staging / "bundle_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    archive = output_dir / "b5_4090_bundle.zip"
    if archive.exists():
        archive.unlink()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as handle:
        for path in sorted(staging.rglob("*")):
            if path.is_file():
                handle.write(path, path.relative_to(staging))
    return {
        "ok": True,
        "files": len(inventory),
        "uncompressed_bytes": manifest["bytes"],
        "archive": str(archive),
        "archive_bytes": archive.stat().st_size,
        "archive_sha256": sha256(archive),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist" / "b5_4090_20260826")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(json.dumps(build(args.output_dir), ensure_ascii=False))


if __name__ == "__main__":
    main()
