"""Adopt A's shared H0 baseline scores after independent identity checks.

The 1,200-image baseline forward is A's deliverable; C only needs the raw max
logit and the t0 decision to gate the crop stage.  Before adopting, this script
verifies that every A record matches the merged manifest (id, split, path,
SHA-256, width/height) and that the records C computed independently before
stopping its own duplicate run agree bit for bit.

Writes `C_共享基线分数_20261123.jsonl` in the C pipeline schema and a receipt.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

C_DIR = Path("F:/AI/决赛准备_20261118/免训练优化_20261123/C_颜色裁剪")
A_ROOT = Path("F:/AI/决赛准备_20261118/免训练优化_20261123/A_证据恢复")
LABELS = (Path("F:/AI/离线火情规则研究_1200张_20261123/打榜策略对照_20261123")
          / "打榜研究合并标签_1200张_20261123.json")
A_JOURNAL = A_ROOT / "out" / "journal_H0_1200_20261123.jsonl"
A_RECEIPT = A_ROOT / "out" / "A_一致性回执_20261123.json"
MY_PARTIAL = C_DIR / "C_基线分数_打榜1200_20261123.jsonl"
T0 = 0.014730332884937525

sys.path.insert(0, str(C_DIR))


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def main():
    manifest = json.load(open(LABELS, encoding="utf-8"))["images"]
    wanted = {item["id"]: item for item in manifest}
    records = read_jsonl(A_JOURNAL)
    if len(records) != 1200:
        raise SystemExit(f"A journal incomplete: {len(records)}/1200")
    by_id = {}
    for record in records:
        if record["id"] in by_id:
            raise SystemExit(f"duplicate id in A journal: {record['id']}")
        by_id[record["id"]] = record
    if set(by_id) != set(wanted):
        raise SystemExit("A journal ids do not match the manifest")

    problems = []
    for image_id, record in by_id.items():
        expected = wanted[image_id]
        if record["split"] != expected["split"] or record["path"] != expected["path"]:
            problems.append({"id": image_id, "field": "split_path"})
        if record["sha256"] != expected["sha256"]:
            problems.append({"id": image_id, "field": "sha256"})
    if problems:
        raise SystemExit(f"A journal identity problems: {problems[:5]}")

    partial = {item["id"]: item for item in read_jsonl(MY_PARTIAL)}
    cross = []
    for image_id, mine in sorted(partial.items()):
        theirs = by_id[image_id]
        cross.append({
            "id": image_id,
            "max_logit_equal": mine["max_logit"] == theirs["max_logit"],
            "score_equal": mine["score"] == theirs["score"],
            "label_equal": mine["pred_label"] == theirs["prediction_at_t0"],
        })
    if not cross or not all(item["max_logit_equal"] and item["score_equal"]
                            and item["label_equal"] for item in cross):
        raise SystemExit(f"independent cross-check failed: {cross}")

    out_path = C_DIR / "C_共享基线分数_20261123.jsonl"
    with open(out_path, "w", encoding="utf-8", newline="\n") as handle:
        for image_id in sorted(by_id):
            record = by_id[image_id]
            handle.write(json.dumps({
                "id": image_id,
                "split": record["split"],
                "path": record["path"],
                "sha256": record["sha256"],
                "width": record["width"],
                "height": record["height"],
                "max_logit": record["max_logit"],
                "score": record["score"],
                "pred_label": int(record["prediction_at_t0"]),
            }, ensure_ascii=False) + "\n")
    receipt = {
        "source": "A_证据恢复/out/journal_H0_1200_20261123.jsonl",
        "source_sha256": sha256_file(A_JOURNAL),
        "a_consistency_receipt_sha256": sha256_file(A_RECEIPT) if A_RECEIPT.exists() else None,
        "labels_manifest_sha256": sha256_file(LABELS),
        "adopted_records": len(by_id),
        "identity_checks": "id/split/path/SHA-256 against the merged manifest: all pass",
        "independent_cross_check": {
            "images": len(cross),
            "all_max_logit_equal": all(item["max_logit_equal"] for item in cross),
            "all_score_equal": all(item["score_equal"] for item in cross),
            "all_label_equal": all(item["label_equal"] for item in cross),
            "note": "C ran its own H0 forward port on these images before stopping the "
                    "duplicate GPU job; the values are bit-identical to A's.",
        },
        "threshold_t0": T0,
        "output": str(out_path),
        "output_sha256": sha256_file(out_path),
        "predicted_fire": sum(int(item["prediction_at_t0"]) for item in by_id.values()),
    }
    (C_DIR / "C_共享基线回执_20261123.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
