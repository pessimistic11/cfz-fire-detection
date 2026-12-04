"""A08: verify the merged-label provenance chain.

The merged manifest embeds three upstream SHA-256 values. This checks each one
against the file it claims to describe, so a reviewer can see the 1,200-image
study input is built from the exact files named in the manifest rather than from
an edited copy.
"""
import hashlib
import json
from pathlib import Path

STUDY = Path("F:/AI/离线火情规则研究_1200张_20261123")
MANIFEST = STUDY / "打榜策略对照_20261123" / "打榜研究合并标签_1200张_20261123.json"
OUT = Path("F:/AI/决赛准备_20261118/免训练优化_20261123/A_证据恢复/out")

CLAIMS = [
    ("manifest_sha256", STUDY / "标注样本清单_1200张_20261123.json",
     "the 1,200-image frozen sample list"),
    ("human_review_sha256", STUDY / "人工复核_20261123" / "人工复核标签_400张_20261123.json",
     "the 400 human-reviewed labels"),
    ("ai_initial_csv_sha256",
     STUDY / "双Agent视觉初标_20261123" / "结果_20261123" / "汇总_20261123T071010885488Z"
           / "AI初标汇总_20261123.csv",
     "the AI initial label summary"),
]


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    checks = []
    for field, path, meaning in CLAIMS:
        declared = manifest.get(field)
        entry = {"field": field, "meaning": meaning, "declared": declared,
                 "path": str(path), "exists": path.is_file()}
        if path.is_file():
            actual = sha256_file(path)
            entry["actual"] = actual
            entry["match"] = actual == declared
        else:
            entry["match"] = False
        checks.append(entry)

    payload = {
        "script": "a08_provenance_chain_20261123.py",
        "merged_manifest": {"path": str(MANIFEST), "sha256": sha256_file(MANIFEST)},
        "checks": checks,
        "all_match": all(item["match"] for item in checks),
        "label_policy": manifest.get("label_policy"),
        "analysis_weight_policy": manifest.get("analysis_weight_policy"),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "A_标签来源链核验_20261123.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_match": payload["all_match"],
                      "checks": [{"field": c["field"], "match": c["match"]} for c in checks]},
                     ensure_ascii=False))
    return 0 if payload["all_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
