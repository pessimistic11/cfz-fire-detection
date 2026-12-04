"""Standalone independent recomputation for the N3 three-threshold candidates.

This script deliberately shares NO code with the package that produced the scores and
labels: it re-reads the raw per-seed shard JSONL files, re-runs ``math.fsum/3`` and the
strict ``>=`` comparison itself, and compares against the merged CSV and the candidate
JSONs image by image.  Written as a plain script so it can also be executed from a
foreign working directory.

Usage:
  python independent_recompute.py --run-root R --protocol P --output OUT.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import sys
from pathlib import Path

THRESHOLD_IDS = ("N3_BASE", "N3_LOW", "N3_HIGH")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def reject_duplicate_keys(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise ValueError(f"duplicate key {key}")
        seen[key] = value
    return seen


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    if args.output.exists():
        raise SystemExit(f"refusing existing output: {args.output}")

    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    thresholds = {}
    for entry in protocol["thresholds"]:
        thresholds[str(entry["id"])] = float(str(entry["value_decimal"]))
    if sorted(thresholds) != sorted(THRESHOLD_IDS):
        raise SystemExit("protocol threshold ids unexpected")
    seeds = [int(seed) for seed in protocol["seed_order"]]

    members_file = args.run_root / "inputs" / "members_20261016.json"
    members_doc = read_json(members_file)
    member_names = [rec["file_name"] for rec in members_doc["records"]]
    member_sha = {rec["file_name"]: rec["sha256"] for rec in members_doc["records"]}

    # ---- rebuild per-seed scores straight from the raw shard files
    seed_scores: dict[int, dict[str, float]] = {seed: {} for seed in seeds}
    shard_files = {}
    for seed in seeds:
        for shard_dir in sorted((args.run_root / "scores" / f"seed{seed}").glob("shard_*")):
            scores_path = shard_dir / "scores_20261016.jsonl"
            receipt = read_json(shard_dir / "shard_receipt_20261016.json")
            if receipt.get("state") != "VERIFIED":
                raise SystemExit(f"shard not VERIFIED: {shard_dir}")
            actual = sha256_file(scores_path)
            if actual != receipt["scores_sha256"]:
                raise SystemExit(f"shard sha mismatch: {shard_dir}")
            shard_files[f"seed{seed}/{shard_dir.name}"] = actual
            for row in read_jsonl(scores_path):
                name = row["file_name"]
                if int(row["seed"]) != seed:
                    raise SystemExit(f"row seed mismatch in {scores_path}: {name}")
                if name in seed_scores[seed]:
                    raise SystemExit(f"duplicate member {name} in seed {seed}")
                value = float(row["seed_score"])
                if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                    raise SystemExit(f"score out of range for {name}")
                if row["image_sha256"] != member_sha[name]:
                    raise SystemExit(f"image sha binding mismatch for {name}")
                boxes = row.get("boxes")
                if boxes is None:
                    raise SystemExit(f"boxes missing for {name}")
                seed_scores[seed][name] = value
        if set(seed_scores[seed]) != set(member_names):
            raise SystemExit(f"seed {seed} member set mismatch")

    recomputed_ensemble = {}
    for name in member_names:
        recomputed_ensemble[name] = math.fsum(seed_scores[seed][name] for seed in seeds) / 3.0

    # ---- compare with the merged CSV
    merged_csv = args.run_root / "merged" / "n3_scores_20261016.csv"
    merged_rows = list(csv.DictReader(merged_csv.open(encoding="utf-8", newline="")))
    if [row["file_name"] for row in merged_rows] != member_names:
        raise SystemExit("merged csv row order differs from member order")
    merged_mismatches = []
    for row in merged_rows:
        name = row["file_name"]
        if row["image_sha256"] != member_sha[name]:
            merged_mismatches.append({"file_name": name, "field": "image_sha256"})
            continue
        for seed in seeds:
            if float(row[f"seed{seed}"]) != seed_scores[seed][name]:
                merged_mismatches.append({"file_name": name, "field": f"seed{seed}"})
        if float(row["ensemble_score"]) != recomputed_ensemble[name]:
            merged_mismatches.append({"file_name": name, "field": "ensemble_score"})
    if merged_mismatches:
        raise SystemExit(f"merged csv mismatches: {merged_mismatches[:5]}")

    # ---- per-candidate label recomputation and comparison
    candidates = {}
    for candidate_id in THRESHOLD_IDS:
        json_path = args.run_root / "candidates" / candidate_id / f"{candidate_id}_20261016.json"
        raw = json_path.read_text(encoding="utf-8-sig")
        labels = json.loads(raw, object_pairs_hook=reject_duplicate_keys)
        if not isinstance(labels, dict):
            raise SystemExit(f"candidate {candidate_id} is not a JSON object")
        if len(labels) != len(member_names) or set(labels) != set(member_names):
            raise SystemExit(f"candidate {candidate_id} member set mismatch")
        threshold = thresholds[candidate_id]
        independent = {name: int(recomputed_ensemble[name] >= threshold) for name in member_names}
        mismatches = [name for name in member_names if labels[name] != independent[name]]
        bad_values = [name for name in member_names if type(labels[name]) is not int or labels[name] not in (0, 1)]
        if mismatches or bad_values:
            raise SystemExit(f"candidate {candidate_id} label mismatches: {mismatches[:5]} bad={bad_values[:5]}")
        positive = sum(independent.values())
        candidates[candidate_id] = {
            "json": str(json_path),
            "json_sha256": sha256_file(json_path),
            "threshold_decimal": str(next(e["value_decimal"] for e in protocol["thresholds"] if str(e["id"]) == candidate_id)),
            "threshold_double": threshold,
            "members": len(member_names),
            "positive": positive,
            "negative": len(member_names) - positive,
            "label_mismatches_vs_independent_recompute": 0,
            "zero_score_labels": {
                "zero_count": sum(1 for name in member_names if recomputed_ensemble[name] == 0.0),
                "zero_positive_count": sum(1 for name in member_names if recomputed_ensemble[name] == 0.0 and independent[name] == 1),
            },
        }

    # ---- nesting and boundary evidence
    def labels_of(candidate_id: str) -> dict[str, int]:
        return json.loads((args.run_root / "candidates" / candidate_id / f"{candidate_id}_20261016.json").read_text(encoding="utf-8-sig"))

    base = labels_of("N3_BASE")
    low = labels_of("N3_LOW")
    high = labels_of("N3_HIGH")
    nesting_high_in_base = [name for name in member_names if high[name] == 1 and base[name] == 0]
    nesting_base_in_low = [name for name in member_names if base[name] == 1 and low[name] == 0]
    nesting_high_in_low = [name for name in member_names if high[name] == 1 and low[name] == 0]
    boundary_watch = []
    for candidate_id, threshold in thresholds.items():
        for name in member_names:
            score = recomputed_ensemble[name]
            if score == threshold or abs(score - threshold) < 1e-12:
                boundary_watch.append({"file_name": name, "candidate": candidate_id, "score": score, "label": int(score >= threshold)})
    close_to_threshold = []
    for candidate_id, threshold in thresholds.items():
        for name in member_names:
            distance = abs(recomputed_ensemble[name] - threshold)
            if distance < 1e-5:
                close_to_threshold.append({"file_name": name, "candidate": candidate_id, "distance": distance})

    payload = {
        "schema_version": 1,
        "scope": "n3_threshold_portfolio_rev2_20261016_independent_recompute",
        "implementation": "standalone_independent_recompute_v1",
        "run_root": str(args.run_root),
        "protocol": str(args.protocol),
        "protocol_sha256": sha256_file(args.protocol),
        "members_file": str(members_file),
        "members_file_sha256": sha256_file(members_file),
        "seeds": seeds,
        "shard_files_sha256": shard_files,
        "merged_csv_sha256": sha256_file(merged_csv),
        "merged_mismatches": 0,
        "candidates": candidates,
        "nesting": {
            "HIGH_minus_BASE_violations": nesting_high_in_base[:10],
            "BASE_minus_LOW_violations": nesting_base_in_low[:10],
            "HIGH_minus_LOW_violations": nesting_high_in_low[:10],
            "pass": not (nesting_high_in_base or nesting_base_in_low or nesting_high_in_low),
        },
        "boundary_watch": boundary_watch[:20],
        "close_to_threshold_members": close_to_threshold[:20],
        "close_to_threshold_count": len(close_to_threshold),
        "pass": True,
    }
    payload_bytes = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=1) + "\n"
    digest = hashlib.sha256(payload_bytes.encode("utf-8")).hexdigest()
    payload["payload_sha256"] = digest
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"pass": payload["pass"], "candidates": {k: v["positive"] for k, v in candidates.items()}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
