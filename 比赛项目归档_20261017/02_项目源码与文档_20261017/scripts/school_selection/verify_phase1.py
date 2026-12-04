"""Audit every required first-stage school-selection artifact."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def verify(root: Path) -> dict:
    config_dir = root / "configs" / "school_selection_20260826"
    pilot_dir = root / "runs" / "school_selection_20260826" / "pilot"
    lock = json.loads((config_dir / "protocol_lock_v2.json").read_text(encoding="utf-8"))
    config_checks = []
    for record in lock["configs"]:
        path = config_dir / record["name"]
        actual = sha256(path)
        if actual != record["sha256"]:
            raise ValueError(f"config SHA mismatch: {path}")
        config_checks.append({"path": str(path), "sha256": actual})

    with (pilot_dir / "pilot_members_label_blind_v2.csv").open(newline="", encoding="utf-8-sig") as handle:
        members = list(csv.DictReader(handle))
    if len(members) != 24 or len({row["file_name"] for row in members}) != 24:
        raise ValueError("pilot manifest must contain 24 unique members")
    forbidden = {"label", "true_label", "target"}
    if forbidden & set(members[0]):
        raise ValueError("pilot manifest leaks ground truth")
    names = {row["file_name"] for row in members}

    yolo = jsonl(pilot_dir / "yolo_pilot_v3.jsonl")
    b3 = jsonl(pilot_dir / "qwen_b3_pilot_v1.jsonl")
    b4 = jsonl(pilot_dir / "qwen_b4_pilot_v1.jsonl")
    for kind, rows in (("yolo", yolo), ("b3", b3), ("b4", b4)):
        current = {row["file_name"] for row in rows}
        if len(rows) != 24 or current != names:
            raise ValueError(f"{kind} predictions do not exactly match pilot membership")
    if any(row["qwen_parsed"] is None for row in b3 + b4):
        raise ValueError("Qwen pilot has a parse failure")

    evaluation = json.loads((pilot_dir / "pilot_evaluation_v1.json").read_text(encoding="utf-8"))
    if evaluation["members"] != 24 or set(evaluation["metrics"]) != {"B0", "B1", "B2", "B3", "B4"}:
        raise ValueError("pilot evaluation is incomplete")
    summary = json.loads((pilot_dir / "yolo_pilot_v3.summary.json").read_text(encoding="utf-8"))
    if summary["output_sha256"] != sha256(pilot_dir / "yolo_pilot_v3.jsonl"):
        raise ValueError("YOLO summary/output SHA mismatch")
    smoke = jsonl(pilot_dir / "qwen_b3_prompt_v2_smoke4.jsonl")
    if len(smoke) != 4 or any(row["qwen_parsed"] is None for row in smoke):
        raise ValueError("v2 prompt smoke check is incomplete")
    return {
        "schema_version": 1,
        "ok": True,
        "scope": "school_selection_phase1_engineering_pilot",
        "config_checks": config_checks,
        "pilot_members": 24,
        "ground_truth_absent_from_routing_manifest": True,
        "yolo_predictions": len(yolo),
        "qwen_b3_predictions": len(b3),
        "qwen_b4_predictions": len(b4),
        "qwen_parse_success": len(b3) + len(b4),
        "qwen_parse_total": len(b3) + len(b4),
        "evaluation_modes": sorted(evaluation["metrics"]),
        "v2_prompt_smoke_members": len(smoke),
        "important_boundary": "Formal 1100-image B0-B4 OOF is not part of phase 1 and remains unexecuted.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify(args.root.resolve())
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        if args.output.exists():
            raise FileExistsError(f"refuse existing output: {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

