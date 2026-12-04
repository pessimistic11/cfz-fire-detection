"""Re-attest unchanged B5 OOF proposals after adding training-only config fields."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from scripts.school_selection.build_b5_crops import read_jsonl
from scripts.school_selection.generate_b5_oof_proposals import config_sha256


TRAINING_ONLY_ADDITIONS = {
    "loss", "scheduler", "num_workers", "automatic_mixed_precision", "augmentation"
}


def legacy_compatible_sha(config: dict) -> str:
    legacy = copy.deepcopy(config)
    for key in TRAINING_ONLY_ADDITIONS:
        legacy["training"].pop(key, None)
    return config_sha256(legacy)


def reattest(records: list[dict], config: dict, expected_images: int) -> list[dict]:
    names = [record["file_name"] for record in records]
    if len(records) != expected_images or len(names) != len(set(names)):
        raise ValueError("source proposals must cover every image exactly once")
    source_hashes = {record.get("b5_config_sha256") for record in records}
    if len(source_hashes) != 1:
        raise ValueError("source proposals contain mixed config hashes")
    source_hash = next(iter(source_hashes))
    compatible_hash = legacy_compatible_sha(config)
    if source_hash != compatible_hash:
        raise ValueError(f"current config is not a training-only extension of source config: {source_hash} != {compatible_hash}")
    target_hash = config_sha256(config)
    output = []
    for record in records:
        if record.get("proposal_authority") != "N3_OOF_fold_models" or not record.get("eligible_for_formal_oof"):
            raise ValueError("source includes non-formal or non-OOF proposals")
        updated = dict(record)
        updated["b5_config_sha256"] = target_hash
        updated["proposal_reattestation"] = {
            "from_config_sha256": source_hash,
            "to_config_sha256": target_hash,
            "scope": "training_only_fields_added_after_proposal_generation",
            "proposal_payload_reused_without_change": True,
        }
        output.append(updated)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    output = reattest(read_jsonl(args.input_jsonl), config, int(config["expected_images"]))
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as handle:
        for record in output:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps({
        "ok": True,
        "records": len(output),
        "legacy_compatible_sha256": legacy_compatible_sha(config),
        "target_config_sha256": config_sha256(config),
        "output": str(args.output_jsonl),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
