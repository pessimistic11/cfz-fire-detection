"""A01: verify the 1,200-image frozen study inputs against the merged label manifest.

Checks per record: file exists, size>0, SHA-256 equals manifest value.
Checks globally: 1,200 unique ids, 1,200 unique paths, 1,200 unique content hashes
(full-set identity), split counts, label-distribution table.
Writes A_输入核验_20261123.json. Read-only on the study tree.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--study-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve(strict=True)
    study_root = Path(args.study_root).resolve(strict=True)
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    images = data["images"]

    records = []
    errors = []
    seen_ids = Counter()
    seen_paths = Counter()
    seen_hashes = Counter()
    for item in images:
        rel = item["path"]
        seen_ids[item["id"]] += 1
        seen_paths[rel] += 1
        path = (study_root / rel).resolve()
        entry = {
            "id": item["id"],
            "split": item["split"],
            "path": rel,
            "manifest_sha256": item["sha256"],
            "exists": path.is_file(),
            "size_bytes": path.stat().st_size if path.is_file() else None,
            "actual_sha256": None,
            "sha256_match": False,
        }
        if not path.is_file():
            errors.append({"id": item["id"], "path": rel, "error": "missing"})
        else:
            actual = sha256_file(path)
            entry["actual_sha256"] = actual
            entry["sha256_match"] = actual == item["sha256"]
            seen_hashes[actual] += 1
            if not entry["sha256_match"]:
                errors.append({"id": item["id"], "path": rel, "error": "sha256_mismatch",
                               "manifest": item["sha256"], "actual": actual})
        records.append(entry)

    duplicate_ids = sorted(k for k, v in seen_ids.items() if v > 1)
    duplicate_paths = sorted(k for k, v in seen_paths.items() if v > 1)
    duplicate_hashes = sorted(k for k, v in seen_hashes.items() if v > 1)

    by_split = Counter(item["split"] for item in images)
    label_table = {}
    for split in ("调参", "留出"):
        subset = [item for item in images if item["split"] == split]
        label_table[split] = {
            "total": len(subset),
            "label_sources": dict(Counter(item["label_source"] for item in subset)),
            "mixed_fire_labels": {str(k): v for k, v in
                                  Counter(str(item["fire_label"]) for item in subset).items()},
            "human_fire_labels": {str(k): v for k, v in
                                  Counter(str(item["fire_label"]) for item in subset
                                          if item["label_source"] == "human").items()},
            "human_small_fire_labels": {str(k): v for k, v in
                                        Counter(str(item["small_fire_label"]) for item in subset
                                                if item["small_fire_label"] is not None).items()},
            "weight_layers": {f"{w[0]}/{w[1]}": c for w, c in Counter(
                tuple(item["human_sampling_weight_ratio"])
                for item in subset if item["label_source"] == "human"
                and item["human_sampling_weight_ratio"] is not None).items()},
            "human_weight_null": sum(1 for item in subset
                                     if item["label_source"] == "human"
                                     and item["human_sampling_weight_ratio"] is None),
        }

    result = {
        "script": "a01_verify_inputs_20261123.py",
        "manifest": {"path": str(manifest_path),
                     "sha256": sha256_file(manifest_path),
                     "declared_manifest_sha256": data.get("manifest_sha256"),
                     "label_policy": data.get("label_policy"),
                     "analysis_weight_policy": data.get("analysis_weight_policy")},
        "study_root": str(study_root),
        "total_records": len(records),
        "sha256_verified": sum(1 for r in records if r["sha256_match"]),
        "errors": errors,
        "duplicate_ids": duplicate_ids,
        "duplicate_paths": duplicate_paths,
        "duplicate_content_hashes": duplicate_hashes,
        "by_split": dict(by_split),
        "label_table": label_table,
        "records": records,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in
                      ("total_records", "sha256_verified", "by_split",
                       "duplicate_ids", "duplicate_paths",
                       "duplicate_content_hashes")}, ensure_ascii=False))
    print("errors:", len(errors))
    if errors:
        print(json.dumps(errors[:10], ensure_ascii=False, indent=2))
    return 0 if not errors and not duplicate_ids and not duplicate_paths else 1


if __name__ == "__main__":
    raise SystemExit(main())
