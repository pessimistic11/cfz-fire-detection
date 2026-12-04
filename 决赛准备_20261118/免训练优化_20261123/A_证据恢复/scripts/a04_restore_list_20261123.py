"""A04: build the exact training-fold restore list for the network-disk backup.

The local copy of 比赛项目归档_20261017 is a partial download: the archive receipt
counts 321,259 files / 130.97 GB logical, the local tree holds 4,814 files, and
`03_历史` (268,119 files) is absent. Every needed fold artifact is therefore
listed here with its archived destination path, byte size and SHA-256 taken from
the archive's own manifest, in two tiers:

  tier1  small evidence (eval_full/eval_pilot, seals, fit metadata, logs, ops,
         project scripts, bench/budget receipts) -- a few MB, needed first.
  tier2  the 15 `<task>_adapted/last.pt` weights -- 5.21 GB, only worth fetching
         once C's CPU geometry audit says warm-colour re-judging is promising.

Cache-probe .npy files, optimizer step logs and the `*_frozen` weights are
deliberately excluded: none of B/C/A needs them for the fold protocol.
"""
import hashlib
import json
from pathlib import Path

ARCHIVE_ROOT = Path("F:/AI/比赛项目归档_20261017")
MANIFEST = ARCHIVE_ROOT / "05_版本与清单_20261017" / "文件校验与原路径清单_20261017.jsonl"
OUT = Path("F:/AI/决赛准备_20261118/免训练优化_20261123/A_证据恢复/out")

RUN_PREFIX = "03_历史/runs/local_visual_adaptation_rev2_20261007_cloud_20261007/"
SMALL_LIMIT = 5 * 1024 * 1024
ADAPTED_TASKS = ["E0", "E1", "E2", "E3", "E4",
                 "D01", "D02", "D03", "D04", "D12", "D13", "D14",
                 "D23", "D24", "D34"]


def main():
    rows = []
    with MANIFEST.open(encoding="utf-8") as handle:
        for line in handle:
            if "local_visual_adaptation_rev2_20261007_cloud" not in line:
                continue
            row = json.loads(line)
            if not row["destination"].endswith("/"):
                rows.append(row)

    small, weights, excluded = [], [], []
    for row in rows:
        destination = row["destination"]
        relative = destination[len(RUN_PREFIX):]
        size = row["bytes"]
        if relative.endswith("last.pt"):
            task = relative.split("/")[1].replace("_adapted", "").replace("_frozen", "")
            if "_adapted" in relative and task in ADAPTED_TASKS:
                weights.append({"task": task, "archive_destination": destination,
                                "bytes": size, "sha256": row["sha256"],
                                "original_path": row["path"]})
            else:
                excluded.append({"archive_destination": destination, "reason": "frozen weight, not needed"})
        elif size <= SMALL_LIMIT and not relative.endswith(".npy"):
            small.append({"archive_destination": destination,
                          "relative": relative, "bytes": size,
                          "sha256": row["sha256"], "original_path": row["path"]})
        else:
            excluded.append({"archive_destination": destination,
                             "reason": "cache probe / large non-weight artifact"})

    # The rev2 source package is needed by B and C for the exact protocol; it is
    # present locally in 02, but pin its hashes so both sides read the same files.
    source_prefixes = ("project/scripts/local_visual_adaptation_rev2_20261007/",
                       "project/scripts/metric_advancement_execution_20261007/")
    source = [item for item in small
              if item["relative"].startswith(source_prefixes)]

    weights.sort(key=lambda item: ADAPTED_TASKS.index(item["task"]))
    payload = {
        "script": "a04_restore_list_20261123.py",
        "restore_status": "PERMANENTLY_UNAVAILABLE",
        "restore_status_evidence": {
            "confirmation": "队长 2026-11-24 确认：网盘内容已全部下载到本地，F 盘文件夹内没有即不存在",
            "full_depth_scan": "find F:/AI -type f (role_scores_20261007.json | eval_20261007.json | "
                               "predictions_20261007.csv | acceptance_eval_20261007.json) -> 0 hits",
            "adapted_scan": "find F:/AI -type d -name '*_adapted' -> 0 hits; "
                            "find F:/AI -type f -name last.pt -> only the two production "
                            "V_official copies (H0 pack and archive copy)",
        },
        "meaning": "this file is now a loss record, not an action list: it documents exactly what "
                   "was needed, its size and SHA-256 from the archive manifest, so the gap is "
                   "auditable. Nothing more can be restored locally or from the netdisk.",
        "finding": "local archive is a partial download; 03_历史 is absent "
                   "(archive receipt: 321259 files / 130.97 GB logical; local tree: 4814 files)",
        "manifest_used": {"path": str(MANIFEST),
                          "sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest()},
        "tiers": {
            "tier1_small_files": len(small),
            "tier1_mb": round(sum(item["bytes"] for item in small) / 1e6, 3),
            "tier2_adapted_weights": len(weights),
            "tier2_gb": round(sum(item["bytes"] for item in weights) / 2**30, 3),
        },
        "tier1_small_files": small,
        "tier2_adapted_weights": weights,
        "rev2_source_pinned": source,
        "excluded": excluded,
        "role_protocol_reference": {
            "outer_folds": 5,
            "inner_folds_per_outer": 4,
            "expected_outer_records": 1100,
            "expected_inner_records": 4400,
            "note": "outer o scored by Eo_adapted; inner i scored by Dij_adapted "
                    "excluding both outer o and inner i",
            "historical_reference_f1": 0.923257,
            "role_scores_branch": "visual.adapted",
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "A_训练折资产恢复清单_20261123.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["tiers"], ensure_ascii=False))
    print("excluded", len(excluded))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
