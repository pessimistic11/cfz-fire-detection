"""Verify the self-contained Qwen mixed-pilot cloud upload bundle."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

DEFAULT_ZIP = Path(r"F:\AI\fire_project\cloud_upload\qwen_mixed_pilot_v1_20260813.zip")
REQUIRED_MEMBERS = {
    "fire_project/scripts/qwen2vl_lora_train_v2.py",
    "fire_project/scripts/qwen_multisource_precheck.py",
    "fire_project/scripts/cloud/qwen2vl_mixed_pilot_dual_seed_runner.sh",
    "fire_project/scripts/cloud/monitor_qwen_runs_5min.sh",
    "fire_project/data/training/qwen_mixed_pilot_v1_20260813/manifest.jsonl",
    "fire_project/data/derived/fire_yolo_val/manifest.csv",
    "fire_project/requirements-train-cloud.txt",
}
EXPECTED_COUNTS = {
    "official_train_images": 880,
    "official_val_images": 220,
    "indoor_selected_images": 512,
    "training_records": 1392,
    "official_training_records": 880,
    "indoor_training_records": 512,
    "eval_records": 220,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_bundle(zip_path: Path, expected_sha256: str | None = None) -> dict:
    errors: list[str] = []
    actual_sha256 = sha256_file(zip_path)
    if expected_sha256 and actual_sha256.casefold() != expected_sha256.casefold():
        errors.append("zip_sha256_mismatch")

    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        name_set = set(names)
        if len(names) != len(name_set):
            errors.append("duplicate_archive_member")
        missing = sorted(REQUIRED_MEMBERS - name_set)
        if missing:
            errors.append(f"missing_required_members:{','.join(missing)}")
        bad_crc = archive.testzip()
        if bad_crc:
            errors.append(f"crc_failure:{bad_crc}")

        counts = {
            "official_train_images": sum(name.startswith("data/fire_yolo/images/train/") for name in names),
            "official_val_images": sum(name.startswith("data/fire_yolo/images/val/") for name in names),
            "indoor_selected_images": sum(name.startswith("data/indoor_v2_20260810/train/images/") for name in names),
        }
        manifest_name = "fire_project/data/training/qwen_mixed_pilot_v1_20260813/manifest.jsonl"
        records = [
            json.loads(line)
            for line in archive.read(manifest_name).decode("utf-8").splitlines()
            if line.strip()
        ] if manifest_name in name_set else []
        counts["training_records"] = len(records)
        counts["official_training_records"] = sum(row.get("source") == "official_train" for row in records)
        counts["indoor_training_records"] = sum(row.get("source") == "indoor" for row in records)
        for row in records:
            prefix = {
                "official_train": "data/fire_yolo/images/train/",
                "indoor": "data/indoor_v2_20260810/train/",
            }.get(row.get("source"))
            if prefix is None:
                errors.append(f"unknown_training_source:{row.get('source')}")
                continue
            if f"{prefix}{row.get('file_name')}" not in name_set:
                errors.append(f"missing_training_image:{row.get('source')}:{row.get('file_name')}")

        eval_manifest_name = "fire_project/data/derived/fire_yolo_val/manifest.csv"
        eval_records = list(csv.DictReader(io.StringIO(archive.read(eval_manifest_name).decode("utf-8-sig")))) \
            if eval_manifest_name in name_set else []
        counts["eval_records"] = len(eval_records)
        for row in eval_records:
            if f"data/fire_yolo/images/val/{row.get('file_name')}" not in name_set:
                errors.append(f"missing_eval_image:{row.get('file_name')}")
        for key, expected in EXPECTED_COUNTS.items():
            if counts[key] != expected:
                errors.append(f"count_mismatch:{key}:{counts[key]}!={expected}")

        for shell_name in (
            "fire_project/scripts/cloud/qwen2vl_mixed_pilot_dual_seed_runner.sh",
            "fire_project/scripts/cloud/monitor_qwen_runs_5min.sh",
        ):
            if shell_name not in name_set:
                continue
            shell = archive.read(shell_name)
            if b"\r\n" in shell:
                errors.append(f"crlf_shell:{shell_name}")
            if not shell.startswith(b"#!/usr/bin/env bash\n"):
                errors.append(f"invalid_shebang:{shell_name}")

    return {
        "ok": not errors,
        "zip": str(zip_path),
        "zip_size": zip_path.stat().st_size,
        "zip_sha256": actual_sha256,
        "member_count": len(names),
        **counts,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--expected-sha256")
    args = parser.parse_args(argv)
    result = verify_bundle(args.zip, args.expected_sha256)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
