"""Build the shared Qwen official880 + Indoor v2 mixed_pilot_v1 manifest."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from scripts.build_qwen_pilot_manifest import select_stratified_pilot
from scripts.experiment_manifest import sha256_file

OFFICIAL_MANIFEST = Path(r"data\training\qwen_official880_seed20260721\manifest.jsonl")
INDOOR_MANIFEST = Path(r"F:\AI\fire_project\datasets\indoor_v2_20260810\train\manifest.csv")
OUTPUT_DIR = Path(r"data\training\qwen_mixed_pilot_v1_20260813")
SELECTION_SEED = 20260813


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def _load_indoor(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [{
        "file_name": row["file_name"], "label": int(row["label"]),
        "source": "indoor", "family": row["family"], "sha256": row["sha256"],
    } for row in rows]


def build_manifest(official_manifest: Path, indoor_manifest: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"refuse existing output: {output_dir}")
    official = _load_jsonl(official_manifest)
    if len(official) != 880 or Counter(row["label"] for row in official) != Counter({1: 691, 0: 189}):
        raise ValueError("official manifest must contain 880 rows with 691/189 labels")
    indoor, indoor_summary = select_stratified_pilot(
        _load_indoor(indoor_manifest), positive_count=384, negative_count=128,
        seed=SELECTION_SEED,
    )
    official_normalized = [{
        "file_name": row["file_name"], "label": int(row["label"]),
        "source": "official_train", "family": row["family"],
    } for row in official]
    combined = official_normalized + indoor
    combined.sort(key=lambda row: (row["source"], row["family"], row["label"], row["file_name"]))
    output_dir.mkdir(parents=True)
    manifest_path = output_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in combined:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = Counter((row["source"], row["label"]) for row in combined)
    summary = {
        "kind": "qwen_mixed_pilot_v1",
        "selection_seed": SELECTION_SEED,
        "samples": len(combined),
        "positive": sum(row["label"] == 1 for row in combined),
        "negative": sum(row["label"] == 0 for row in combined),
        "positive_rate": sum(row["label"] == 1 for row in combined) / len(combined),
        "official_positive": counts[("official_train", 1)],
        "official_negative": counts[("official_train", 0)],
        "indoor_positive": counts[("indoor", 1)],
        "indoor_negative": counts[("indoor", 0)],
        "official_manifest": str(official_manifest.resolve()),
        "official_manifest_sha256": sha256_file(official_manifest),
        "indoor_manifest": str(indoor_manifest.resolve()),
        "indoor_manifest_sha256": sha256_file(indoor_manifest),
        "manifest_sha256": sha256_file(manifest_path),
        "training_seeds": [20260721, 20260722],
        "indoor_selection": indoor_summary,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-manifest", type=Path, default=OFFICIAL_MANIFEST)
    parser.add_argument("--indoor-manifest", type=Path, default=INDOOR_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)
    print(json.dumps(build_manifest(args.official_manifest, args.indoor_manifest, args.output_dir), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
