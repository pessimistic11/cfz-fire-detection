"""Freeze a balanced, source-isolated fold-1 Qwen qualification pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def rank_key(row: dict, seed: int) -> str:
    return hashlib.sha256(f"{seed}\0{row['file_name']}".encode()).hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def build(train_path: Path, eval_path: Path, output_dir: Path, per_label: int, seed: int) -> dict:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refuse non-empty output directory: {output_dir}")
    train, evaluation = load_jsonl(train_path), load_jsonl(eval_path)
    train_families = {row["source_family"] for row in train}
    eval_families = {row["source_family"] for row in evaluation}
    if train_families & eval_families:
        raise ValueError("qualification train/eval source families overlap")
    selected = []
    for label in (0, 1):
        candidates = sorted((row for row in train if int(row["label"]) == label), key=lambda row: rank_key(row, seed))
        if len(candidates) < per_label:
            raise ValueError(f"not enough label={label} candidates")
        selected.extend(candidates[:per_label])
    selected.sort(key=lambda row: rank_key(row, seed ^ 0x5A5A5A5A))
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_path = output_dir / "train_balanced.jsonl"
    frozen_eval_path = output_dir / "eval_heldout.jsonl"
    write_jsonl(selected_path, selected)
    write_jsonl(frozen_eval_path, evaluation)
    summary = {
        "schema_version": 1,
        "protocol": "qwen_fold1_source_isolated_balanced_qualification",
        "seed": seed,
        "train_n": len(selected),
        "train_by_label": dict(Counter(int(row["label"]) for row in selected)),
        "train_by_source_family": dict(Counter(row["source_family"] for row in selected)),
        "eval_n": len(evaluation),
        "eval_by_label": dict(Counter(int(row["label"]) for row in evaluation)),
        "train_source_families": sorted(train_families),
        "eval_source_families": sorted(eval_families),
        "source_overlap": [],
        "train_sha256": hashlib.sha256(selected_path.read_bytes()).hexdigest(),
        "eval_sha256": hashlib.sha256(frozen_eval_path.read_bytes()).hexdigest(),
        "important_boundary": "This balanced subset is an engineering qualification pilot, not the formal five-fold adapter training protocol.",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--per-label", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260826)
    args = parser.parse_args()
    print(json.dumps(build(args.train, args.eval, args.output_dir, args.per_label, args.seed), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

