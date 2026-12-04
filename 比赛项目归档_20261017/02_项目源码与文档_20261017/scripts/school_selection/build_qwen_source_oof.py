"""Build five source-isolated Qwen train/eval manifests from the N3 ledger."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def build(rows: list[dict], output_dir: Path) -> dict:
    if len(rows) != 1100:
        raise ValueError(f"expected 1100 N3 members, got {len(rows)}")
    names = [row["file_name"] for row in rows]
    if len(names) != len(set(names)):
        raise ValueError("duplicate N3 member")
    folds = sorted({int(row["fold"]) for row in rows})
    if folds != [0, 1, 2, 3, 4]:
        raise ValueError(f"expected folds 0--4, got {folds}")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refuse non-empty output directory: {output_dir}")
    records = []
    for heldout in folds:
        train_source_families = {row["source_family"] for row in rows if int(row["fold"]) != heldout}
        eval_source_families = {row["source_family"] for row in rows if int(row["fold"]) == heldout}
        if train_source_families & eval_source_families:
            raise ValueError(f"source leakage in fold {heldout}")
        train = []
        evaluation = []
        for row in sorted(rows, key=lambda item: item["file_name"].casefold()):
            target = evaluation if int(row["fold"]) == heldout else train
            target.append({
                "file_name": row["file_name"],
                "label": int(row["label"]),
                "source": "official1100",
                "source_family": row["source_family"],
                "outer_fold": heldout,
                "split": "eval" if target is evaluation else "train",
                "category": "visible_flame" if int(row["label"]) else "no_visible_flame",
            })
        fold_dir = output_dir / f"fold{heldout}"
        train_path, eval_path = fold_dir / "train.jsonl", fold_dir / "eval.jsonl"
        write_jsonl(train_path, train)
        write_jsonl(eval_path, evaluation)
        records.append({
            "fold": heldout,
            "train_n": len(train),
            "train_positive": sum(row["label"] for row in train),
            "train_negative": sum(1 - row["label"] for row in train),
            "eval_n": len(evaluation),
            "eval_positive": sum(row["label"] for row in evaluation),
            "eval_negative": sum(1 - row["label"] for row in evaluation),
            "train_source_families": sorted(train_source_families),
            "eval_source_families": sorted(eval_source_families),
            "source_overlap": [],
            "train_sha256": sha256(train_path),
            "eval_sha256": sha256(eval_path),
        })
    summary = {
        "schema_version": 1,
        "protocol": "qwen2vl_official1100_source_family_oof",
        "members": len(rows),
        "folds": records,
        "important_boundary": "Each adapter may train only on train.jsonl and may be evaluated only on the matching held-out eval.jsonl.",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n3-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    with args.n3_manifest.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    print(json.dumps(build(rows, args.output_dir), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

