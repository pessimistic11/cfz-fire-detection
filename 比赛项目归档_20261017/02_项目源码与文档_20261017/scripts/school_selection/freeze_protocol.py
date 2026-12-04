"""Validate and hash the school-selection protocol before GPU work."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


REQUIRED = ("experiment_matrix.json", "routing_and_tiling.json", "qwen_verifier.json", "output_schema.json")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def freeze(config_dir: Path, fold_manifest: Path, baseline_predictions: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"refuse existing protocol lock: {output}")
    files = []
    for name in REQUIRED:
        path = config_dir / name
        value = json.loads(path.read_text(encoding="utf-8"))
        files.append({"name": name, "sha256": sha256(path), "schema_version": value.get("schema_version")})
    matrix = json.loads((config_dir / REQUIRED[0]).read_text(encoding="utf-8"))
    if [row["id"] for row in matrix["experiments"]] != ["B0", "B1", "B2", "B3", "B4"]:
        raise ValueError("experiment matrix must contain B0--B4 in order")
    payload = {
        "schema_version": 1,
        "protocol": "school_selection_20260826_b0_b4",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "configs": files,
        "inputs": {
            "fold_manifest": {"path": str(fold_manifest), "sha256": sha256(fold_manifest)},
            "baseline_predictions": {"path": str(baseline_predictions), "sha256": sha256(baseline_predictions)},
        },
        "anti_leakage": "routing and pilot membership are computed without true_label; labels merge only in evaluation",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--fold-manifest", type=Path, required=True)
    parser.add_argument("--baseline-predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = freeze(args.config_dir, args.fold_manifest, args.baseline_predictions, args.output)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

