# -*- coding: utf-8 -*-
"""Independent full-5313 recomputation for the F_official acceptance stage.

A separate implementation that does NOT import the main merge/derive code: it reads the
33 raw worker CSVs (by their recorded shas), the pinned visual CSV and the frozen member
list, applies the frozen arithmetic itself, and compares the resulting label map against
the derived candidate JSON. Run with the task interpreter.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run_root = Path(args.run_root)
    out_path = Path(args.out)
    if out_path.exists():
        raise SystemExit(f"refusing to overwrite: {out_path}")

    inputs_manifest = read_json(run_root / "inputs" / "inputs_manifest_20261016.json")
    members = read_json(run_root / "inputs" / "members_20261016.json")
    names = [rec["file_name"] for rec in members["records"]]
    if len(names) != 5313 or len(set(names)) != 5313:
        raise SystemExit("member list shape drift")

    visual_csv = Path(inputs_manifest["sealed_inputs"]["visual_csv"]["sealed"])
    visual = {}
    with visual_csv.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        if header[1] != "old_visual_score":
            raise SystemExit("visual column position drift")
        for row in reader:
            visual[row[0]] = float(row[1])
    if set(visual) != set(names):
        raise SystemExit("visual member mismatch")

    per_seed: dict[int, dict[str, tuple[float, str]]] = {}
    shard_audit = []
    for seed in (20260721, 20260722, 20260723):
        seed_scores: dict[str, tuple[float, str]] = {}
        for shard_index in range(11):
            shard_dir = run_root / "scores" / f"seed{seed}" / f"shard_{shard_index:02d}"
            state = read_json(shard_dir / "state.json")
            if state.get("state") != "VERIFIED":
                raise SystemExit(f"shard not verified: {shard_dir}")
            attempts = [a for a in state["attempts"] if a.get("status") == "VERIFIED"]
            if len(attempts) != 1:
                raise SystemExit(f"attempt ambiguity: {shard_dir}")
            attempt_dir = shard_dir / attempts[0]["dir"]
            receipt = read_json(attempt_dir / "shard_receipt_20261016.json")
            scores_path = attempt_dir / "scores_raw.csv"
            actual = sha256_file(scores_path)
            if actual != receipt["scores_sha256"]:
                raise SystemExit(f"scores sha drift: {scores_path}")
            with scores_path.open(encoding="utf-8", newline="") as handle:
                reader = csv.reader(handle)
                if next(reader) != ["file_name", "score"]:
                    raise SystemExit("scores header drift")
                for row in reader:
                    if row[0] in seed_scores:
                        raise SystemExit(f"duplicate score row: {row[0]}")
                    seed_scores[row[0]] = (float(row[1]), actual)
            shard_audit.append({"seed": seed, "shard": shard_index, "scores_sha256": actual})
        if set(seed_scores) != set(names):
            raise SystemExit(f"seed {seed} member set drift")
        per_seed[seed] = seed_scores

    threshold = 0.15372359783699113
    labels = {}
    for name in names:
        yn_mean = sum([per_seed[20260721][name][0], per_seed[20260722][name][0],
                       per_seed[20260723][name][0]]) / 3.0
        f_score = (yn_mean + visual[name]) / 2.0
        labels[name] = int(f_score >= threshold)
    positive = sum(labels.values())

    candidate_path = run_root / "candidates" / "F_official_20261016.json"
    candidate_sha = sha256_file(candidate_path)
    candidate = read_json(candidate_path)
    label_mismatches = [n for n in names if candidate.get(n) != labels[n]] if set(candidate) == set(names) else ["<member-set>"]

    receipt = {
        "schema_version": 1,
        "scope": "f_official_score_reuse_20261016_independent_recompute",
        "pass": not label_mismatches,
        "members": len(names),
        "positive": positive,
        "negative": len(names) - positive,
        "threshold_decimal": "0.15372359783699113",
        "arithmetic": "plain sum([s1,s2,s3])/3.0; (yn_mean + old_visual)/2.0; >= compared unrounded",
        "candidate_json": str(candidate_path),
        "candidate_json_sha256": candidate_sha,
        "label_mismatches_vs_candidate": len(label_mismatches) if label_mismatches != ["<member-set>"] else len(names),
        "mismatch_examples": label_mismatches[:5],
        "shards_audited": len(shard_audit),
        "visual_csv": str(visual_csv),
        "visual_csv_sha256": sha256_file(visual_csv),
        "independent": True,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"pass": receipt["pass"], "positive": positive, "out": str(out_path)}))
    return 0 if receipt["pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
