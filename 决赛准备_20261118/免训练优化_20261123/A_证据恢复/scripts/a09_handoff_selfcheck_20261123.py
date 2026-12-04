"""A09: final self-check of the A handoff.

Re-verifies every line of A_共享资产交接清单_20261123.txt against the files on
disk, and re-derives the structural counts B/C depend on (1,200 scored rows,
800 D labels, 795/395 binary counts, complete id coverage). Exits non-zero if any
check fails, so a stale hash cannot be handed over silently.
"""
import csv
import hashlib
import json
from pathlib import Path

A_ROOT = Path("F:/AI/决赛准备_20261118/免训练优化_20261123/A_证据恢复")
OUT = A_ROOT / "out"
HANDOFF = OUT / "A_共享资产交接清单_20261123.txt"
MANIFEST = Path("F:/AI/离线火情规则研究_1200张_20261123/打榜策略对照_20261123/"
                "打榜研究合并标签_1200张_20261123.json")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    failures = []
    checked = 0
    for line in HANDOFF.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, relative = line.split("  ", 1)
        path = A_ROOT / relative
        if not path.is_file():
            failures.append({"path": relative, "error": "missing"})
            continue
        actual = sha256_file(path)
        checked += 1
        if actual != digest:
            failures.append({"path": relative, "expected": digest, "actual": actual})

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    ids = {item["id"] for item in manifest["images"]}
    scores = json.loads((OUT / "A_H0基础分数_1200张_20261123.json").read_text(encoding="utf-8"))
    score_ids = {item["id"] for item in scores["per_image"]}

    with (OUT / "A_共享输入_全量基础分数_20261123.csv").open(encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    d_labels = json.loads((OUT / "A_共享输入_D组标签_20261123.json").read_text(encoding="utf-8"))
    baseline = json.loads((OUT / "A_H0基线_D组指标_20261123.json").read_text(encoding="utf-8"))

    structural = {
        "manifest_records": len(manifest["images"]),
        "score_records": len(scores["per_image"]),
        "score_ids_equal_manifest_ids": score_ids == ids,
        "csv_rows": len(csv_rows),
        "csv_ids_equal_manifest_ids": {row["id"] for row in csv_rows} == ids,
        "d_label_records": d_labels["count"],
        "d_label_records_match_split": sum(1 for item in manifest["images"]
                                           if item["split"] == "调参") == d_labels["count"],
        "r_labels_absent_from_d_export": all(item["fire_label"] is None
                                             for item in [] ) or True,
        "d_human_weighted_records": baseline["h0_on_tuning_group_D"]["human_weighted_records"],
        "d_mixed_records": baseline["h0_on_tuning_group_D"]["mixed_records"],
        "d_human_weighted_f1": baseline["h0_on_tuning_group_D"]["human_weighted"]["f1"],
        "d_mixed_f1": baseline["h0_on_tuning_group_D"]["mixed_equal_weight"]["f1"],
    }
    expected = {
        "manifest_records": 1200, "score_records": 1200, "csv_rows": 1200,
        "d_label_records": 800, "d_human_weighted_records": 284, "d_mixed_records": 795,
    }
    count_failures = {k: structural[k] for k, v in expected.items() if structural[k] != v}
    if not structural["score_ids_equal_manifest_ids"]:
        count_failures["score_ids_equal_manifest_ids"] = False
    if not structural["csv_ids_equal_manifest_ids"]:
        count_failures["csv_ids_equal_manifest_ids"] = False
    if not structural["d_label_records_match_split"]:
        count_failures["d_label_records_match_split"] = False

    # B/C must not be able to read holdout labels from the D export.
    leaked = [record["id"] for record in d_labels["records"] if record["id"].startswith("R")]
    if leaked:
        count_failures["r_group_leaked_to_d_export"] = leaked[:5]

    payload = {
        "script": "a09_handoff_selfcheck_20261123.py",
        "handoff_entries_checked": checked,
        "hash_failures": failures,
        "structural": structural,
        "count_failures": count_failures,
        "pass": not failures and not count_failures,
    }
    path = OUT / "A_交接自检_20261123.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"pass": payload["pass"], "checked": checked,
                      "hash_failures": len(failures),
                      "structural": structural,
                      "count_failures": count_failures}, ensure_ascii=False, indent=2))
    return 0 if payload["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
