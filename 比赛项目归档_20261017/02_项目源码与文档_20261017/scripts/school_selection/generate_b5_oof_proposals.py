"""Generate B5 proposals with the fold-specific N3 models that never saw each held-out image."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from scripts.school_selection.unified_infer import run_b0


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "school_selection_20260826" / "b5_candidate_reviewer.json"


def config_sha256(config: dict) -> str:
    payload = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_fold_rows(path: Path, expected_images: int) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    names = [row["file_name"] for row in rows]
    if len(rows) != expected_images or len(names) != len(set(names)):
        raise ValueError(f"fold manifest must contain {expected_images} unique images")
    folds = {int(row["fold"]) for row in rows}
    if folds != set(range(5)):
        raise ValueError(f"expected folds 0..4, got {sorted(folds)}")
    return rows


def generate(config: dict, device: str, selected_fold: int | None = None, limit: int | None = None) -> list[dict]:
    manifest_path = PROJECT_ROOT / config["fold_manifest"]
    rows = load_fold_rows(manifest_path, int(config["expected_images"]))
    images_dir = PROJECT_ROOT / config["images_dir"]
    seeds = [int(seed) for seed in config["seeds"]]
    proposal = config["proposal_inference"]
    digest = config_sha256(config)
    records: list[dict] = []
    for fold in range(5):
        if selected_fold is not None and fold != selected_fold:
            continue
        fold_rows = [row for row in rows if int(row["fold"]) == fold]
        if limit is not None:
            fold_rows = fold_rows[:limit]
        image_paths = [(images_dir / row["file_name"]).resolve() for row in fold_rows]
        missing = [str(path) for path in image_paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"missing held-out images: {missing[:3]}")
        inference_config = {
            "model_paths": [
                str((PROJECT_ROOT / config["oof_model_path_template"].format(fold=fold, seed=seed)).resolve())
                for seed in seeds
            ],
            "seeds": seeds,
            **proposal,
        }
        fold_records = run_b0(image_paths, inference_config, device)
        metadata = {row["file_name"]: row for row in fold_rows}
        for record in fold_records:
            row = metadata[record["file_name"]]
            record.update({
                "fold": fold,
                "label_blinded": True,
                "proposal_authority": "N3_OOF_fold_models",
                "source_family": row["source_family"],
                "original_sha256": row["sha256"],
                "b5_config_sha256": digest,
                "eligible_for_formal_oof": selected_fold is None and limit is None,
            })
        records.extend(fold_records)
    if selected_fold is None and limit is None:
        names = [record["file_name"] for record in records]
        if len(records) != int(config["expected_images"]) or len(names) != len(set(names)):
            raise RuntimeError("formal proposal generation did not cover every image exactly once")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--fold", type=int, choices=range(5))
    parser.add_argument("--limit", type=int, help="engineering smoke only; output cannot enter formal OOF")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    records = generate(config, args.device, args.fold, args.limit)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps({
        "ok": True,
        "records": len(records),
        "formal_oof": args.fold is None and args.limit is None,
        "config_sha256": config_sha256(config),
        "output": str(args.output_jsonl),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
