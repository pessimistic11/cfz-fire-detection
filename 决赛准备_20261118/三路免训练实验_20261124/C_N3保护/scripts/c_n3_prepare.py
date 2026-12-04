"""C / N3 protection: build the label-free input manifest for the N3 extraction.

Joins A's shared visual cache (per-image p, highest view box) with the frozen
light-only result (visual / light_only_prompt), keeps only images the light
branch withdrew while the pure-0.55 baseline alarmed, and resolves each image to
an absolute path.  Labels are never read here.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

BASE = Path("F:/AI/决赛准备_20261118")
A_CACHE = BASE / "光源定位复判实施_20261124/A/R1_b_handoff_01"
LIGHT = BASE / "光源定位复判实施_20261124/D/只查光源实测_20261124_尝试2/只查光源结果_20261124.json"
OUT = BASE / "三路免训练实验_20261124/C_N3保护/out"
RESEARCH_ROOT = Path("F:/AI/离线火情规则研究_1200张_20261123")
INDEPENDENT_ROOT = BASE / "光源定位复判实施_20261124/C/independent_01"
T0 = 0.55


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8").read().splitlines()
            if line.strip()]


def main():
    light = json.load(open(LIGHT, encoding="utf-8"))
    groups = {
        "historical_D": {
            "cache": A_CACHE / "A_D284_recheck.jsonl",
            "root": RESEARCH_ROOT,
            "light_rows": light["groups"]["historical_D"]["rows"],
        },
        "independent_49": {
            "cache": A_CACHE / "A_C49_recheck.jsonl",
            "root": INDEPENDENT_ROOT,
            "light_rows": light["groups"]["independent_49"]["rows"],
        },
    }
    records = []
    checks = []
    for name, group in groups.items():
        cache = {row["image_id"]: row for row in load_jsonl(group["cache"])}
        rows = group["light_rows"]
        if set(cache) != set(rows):
            raise SystemExit(f"{name}: cache ids and light ids differ")
        for image_id in cache:
            cached = cache[image_id]
            light_row = rows[image_id]
            visual = int(light_row["visual"])
            light_only = int(light_row["light_only_prompt"])
            joint = int(light_row["joint"])
            if int(cached["baseline_visual"]) != visual:
                raise SystemExit(f"{image_id}: visual baseline mismatch")
            if int(cached["prediction"]) != joint:
                raise SystemExit(
                    f"{image_id}: A cache prediction is not the joint scheme "
                    f"({cached['prediction']} vs {joint})")
            if visual != 1 or light_only != 0:
                continue
            path = group["root"] / cached["path"]
            if not path.is_file():
                raise SystemExit(f"{image_id}: image missing at {path}")
            digest = sha256_file(path)
            if digest != cached["image_sha256"]:
                raise SystemExit(f"{image_id}: sha256 mismatch")
            p = float(cached["p"])
            if not (0.0 <= p <= 1.0):
                raise SystemExit(f"{image_id}: non-finite probability")
            if p < T0:
                raise SystemExit(f"{image_id}: p below the frozen 0.55 threshold")
            records.append({
                "image_id": image_id,
                "image_sha256": digest,
                "source_group": name,
                "source_subgroup": cached["source_group"],
                "absolute_path": str(path),
                "relative_path": cached["path"],
                "width": int(cached["width"]),
                "height": int(cached["height"]),
                "p_original": p,
                "highest_view_index": int(cached["highest_view_index"]),
                "highest_view_box": [int(value) for value in cached["highest_view_box"]],
                "baseline_visual": visual,
                "baseline_light_only": light_only,
            })
    if len(records) != 25:
        raise SystemExit(f"expected 25 protectable images, got {len(records)}")
    order = {"historical_D": 0, "independent_49": 1}
    records.sort(key=lambda r: (order[r["source_group"]], r["image_id"]))
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = OUT / "C_N3输入清单_20261124.jsonl"
    with open(manifest, "w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    receipt = {
        "scope": "label-free protectable set: pure-0.55 alarm and light-only withdrawal",
        "inputs": {
            "A_cache_historical": sha256_file(A_CACHE / "A_D284_recheck.jsonl"),
            "A_cache_independent": sha256_file(A_CACHE / "A_C49_recheck.jsonl"),
            "light_result": sha256_file(LIGHT),
        },
        "members": len(records),
        "by_group": {name: sum(1 for r in records if r["source_group"] == name)
                     for name in groups},
        "manifest": str(manifest),
        "manifest_sha256": sha256_file(manifest),
        "threshold_p_inclusive": T0,
        "labels_read": False,
    }
    (OUT / "C_N3输入清单回执_20261124.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
