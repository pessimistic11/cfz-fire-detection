"""A06: assemble the A evidence inventory and the role-score verification statement.

Writes:
  A_证据清单_20261123.json        every A artifact, its SHA-256 and its meaning.
  A_已核验角色分数_20261123.json   the required role-score deliverable. When the
      fold artifacts are absent locally (the case here), it states NOT_FOUND with
      the exact archived locations, sizes and hashes to restore, the role protocol
      the file must satisfy, and what stays blocked until it arrives.

The inventory re-derives key counts from the score file itself, so a reader does
not have to trust a hand-written number.
"""
import hashlib
import json
from collections import Counter
from pathlib import Path

A_ROOT = Path("F:/AI/决赛准备_20261118/免训练优化_20261123/A_证据恢复")
OUT = A_ROOT / "out"
MANIFEST = Path("F:/AI/离线火情规则研究_1200张_20261123/打榜策略对照_20261123/"
                "打榜研究合并标签_1200张_20261123.json")
SCORES = OUT / "A_H0基础分数_1200张_20261123.json"
THRESHOLD = 0.014730332884937525

ROLE_FILES = [
    "eval_full/role_scores_20261007.json",
    "eval_full/eval_20261007.json",
    "eval_full/predictions_20261007.csv",
    "eval_full/acceptance_eval_20261007.json",
]
ARCHIVED_RUN = ("03_历史/runs/local_visual_adaptation_rev2_20261007_cloud_20261007/")
LOCAL_SEARCH_ROOTS = [
    "F:/AI/比赛项目归档_20261017/03_历史 (absent)",
    "F:/AI/比赛项目归档_20261017/02_项目源码与文档_20261017/runs",
    "F:/AI/比赛项目补充归档_20261018",
    "D:/DiskQuarantine-20261017 (empty)",
    "D:/ (maxdepth 7 filename scan)",
    "C:/Users/34756 (maxdepth 6 filename scan)",
    "F:/ (maxdepth 5 filename scan, outside F:/AI)",
    "F:/$RECYCLE.BIN (149 MB, no project payload)",
]


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    scores = json.loads(SCORES.read_text(encoding="utf-8"))
    per_image = scores["per_image"]
    score_by_id = {item["id"]: item for item in per_image}
    ids = [item["id"] for item in manifest["images"]]
    if set(ids) != set(score_by_id) or len(per_image) != 1200:
        raise SystemExit("score ids do not match the manifest exactly")

    mismatched_hash = [item["id"] for item in manifest["images"]
                       if score_by_id[item["id"]]["sha256"] != item["sha256"]]
    if mismatched_hash:
        raise SystemExit(f"score rows carry wrong image hash: {mismatched_hash[:5]}")

    counts = Counter()
    fire_by_split = Counter()
    fire_by_label = Counter()
    for item in manifest["images"]:
        score = score_by_id[item["id"]]
        prediction = int(score["score"] >= THRESHOLD)
        counts[("split", item["split"], prediction)] += 1
        fire_by_split[item["split"]] += prediction
        fire_by_label[(item["split"], str(item["fire_label"]), prediction)] += 1

    # Human-weighted baseline context on both frozen groups (D labels are shared
    # with B/C; R figures are recorded here only as A's neutral data description,
    # not as a candidate evaluation, which D owns).
    def weighted_metrics(split):
        rows = []
        for item in manifest["images"]:
            if item["split"] != split:
                continue
            if item["label_source"] == "human":
                if item["fire_label"] not in (0, 1):
                    continue
                ratio = item["human_sampling_weight_ratio"]
                weight = ratio[0] / ratio[1] if ratio else 1.0
            else:
                continue
            prediction = int(score_by_id[item["id"]]["score"] >= THRESHOLD)
            rows.append((int(item["fire_label"]), prediction, weight))
        tp = sum(w for l, p, w in rows if l == 1 and p == 1)
        fn = sum(w for l, p, w in rows if l == 1 and p == 0)
        fp = sum(w for l, p, w in rows if l == 0 and p == 1)
        tn = sum(w for l, p, w in rows if l == 0 and p == 0)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": precision, "recall": recall, "f1": f1,
                "records": len(rows)}

    def mixed_metrics(split):
        rows = []
        for item in manifest["images"]:
            if item["split"] != split or item["fire_label"] not in (0, 1):
                continue
            prediction = int(score_by_id[item["id"]]["score"] >= THRESHOLD)
            rows.append((int(item["fire_label"]), prediction))
        tp = sum(1 for l, p in rows if l == 1 and p == 1)
        fn = sum(1 for l, p in rows if l == 1 and p == 0)
        fp = sum(1 for l, p in rows if l == 0 and p == 1)
        tn = sum(1 for l, p in rows if l == 0 and p == 0)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": precision, "recall": recall, "f1": f1,
                "records": len(rows)}

    artifacts = []
    deliverable_names = [
        "A_输入核验_20261123.json",
        "A_一致性回执_20261123.json",
        "A_H0基础分数_1200张_20261123.json",
        "A_共享输入_D组标签_20261123.json",
        "A_共享输入_全量基础分数_20261123.csv",
        "A_H0基线_D组指标_20261123.json",
        "A_复现图与打榜图重合核验_20261123.json",
        "A_打榜图与官方1100重合核验_20261123.json",
        "A_训练折资产恢复清单_20261123.json",
        "A_标签来源链核验_20261123.json",
        "A_官方1100输入核验_20261123.json",
    ]
    for name in deliverable_names:
        path = OUT / name
        if path.exists():
            artifacts.append({"path": str(path), "bytes": path.stat().st_size,
                              "sha256": sha256_file(path)})
    scripts = []
    for path in sorted((A_ROOT / "scripts").glob("a0*.py")):
        scripts.append({"path": str(path), "bytes": path.stat().st_size,
                        "sha256": sha256_file(path)})

    inventory = {
        "script": "a06_evidence_inventory_20261123.py",
        "role": "technical A: leaderboard-study shared inputs, H0 baseline scores, "
                "time-boxed training-fold recovery",
        "status": {
            "leaderboard_scores": "SCORES_READY (1,200/1,200)",
            "training_fold_scores": "NOT_FOUND_PERMANENT",
            "training_fold_weights": "NOT_FOUND_PERMANENT",
        },
        "baseline_scores": {
            "path": str(SCORES),
            "sha256": sha256_file(SCORES),
            "model_identity": scores["model_identity"],
            "threshold": scores["threshold"],
            "recipe": scores["recipe"],
            "code": scores["code"],
            "weights": scores["weights"],
            "environment": scores["environment"],
            "images": scores["images"],
            "forward_seconds_sum": scores["forward_seconds_sum"],
            "forward_seconds_mean": scores["forward_seconds_mean"],
            "init_seconds": scores["init_seconds"],
            "fire_at_t0": scores["fire_at_t0"],
            "fire_by_split": dict(fire_by_split),
            "primary_signal": "max_logit (raw max over 21 views); score = sigmoid(max_logit) "
                              "reproduced with the frozen expression",
        },
        "baseline_metrics_view": {
            "note": "descriptive H0 numbers on the frozen groups; D owns candidate evaluation",
            "tuning_D": {"human_weighted": weighted_metrics("调参"),
                         "mixed_equal_weight": mixed_metrics("调参")},
            "holdout_R": {"human_weighted": weighted_metrics("留出"),
                          "mixed_equal_weight": mixed_metrics("留出")},
        },
        "input_integrity": {
            "manifest": {"path": str(MANIFEST), "sha256": sha256_file(MANIFEST)},
            "images_sha256_verified": "1200/1200",
            "duplicate_ids_paths_hashes": 0,
            "overlap_with_200_reproduction_images": 0,
            "overlap_with_official_1100_training_images": 0,
            "consistency": "24-image subset: labels identical to the official entry point, "
                           "scores bit-identical parent/child and across rename+directory+order "
                           "changes",
        },
        "artifacts": artifacts,
        "scripts": scripts,
    }
    (OUT / "A_证据清单_20261123.json").write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    role_statement = {
        "script": "a06_evidence_inventory_20261123.py",
        "status": "NOT_FOUND_PERMANENT",
        "restore_path": None,
        "permanent_loss_evidence": {
            "confirmation": "captain confirmed on 2026-11-24 that every netdisk artifact was "
                            "already downloaded locally and that anything absent from the F: "
                            "tree no longer exists",
            "full_depth_scan_f_ai": "0 hits for role_scores_20261007.json, eval_20261007.json, "
                                    "predictions_20261007.csv, acceptance_eval_20261007.json",
            "adapted_dirs": "0 directories named '*_adapted' anywhere on F:/AI",
            "last_pt": "only the two production V_official copies (H0 submission pack and the "
                       "archive copy) exist; none of the 30 fold weights",
            "other_drives": "D:/, C:/Users/34756 and F:/ outside F:/AI scanned by filename; "
                            "D:/DiskQuarantine-20261017 and F:/BaiduNetdiskDownload are empty; "
                            "recycle bins hold no project payload",
        },
        "requested_role_files": [
            {"archive_destination": ARCHIVED_RUN + relative,
             "required_branch": "visual.adapted (for role_scores_20261007.json)",
             "purpose": {
                 "role_scores_20261007.json": "outer/inner fold scores; B needs the baseline "
                                              "pool, C needs the lashed small-fire misses",
                 "eval_20261007.json": "fold-level metrics and threshold selection record",
                 "predictions_20261007.csv": "per-image fold predictions for pairing",
                 "acceptance_eval_20261007.json": "independent acceptance record",
             }.get(relative, "protocol evidence")}
            for relative in ROLE_FILES
        ],
        "why_not_found": "the local copy of 比赛项目归档_20261017 is a partial download: the "
                         "archive receipt records 321,259 files / 130.97 GB logical, while the "
                         "local tree holds 4,814 files and `03_历史` (268,119 files) is absent. "
                         "`F:/AI/fire_project` was deleted after archiving. The captain confirmed "
                         "on 2026-11-24 that the netdisk holds nothing beyond what is already on "
                         "disk, so this gap is permanent.",
        "search_scope": LOCAL_SEARCH_ROOTS,
        "required_role_protocol": {
            "outer_folds": 5,
            "inner_folds_per_outer": 4,
            "inner_roles_total": 20,
            "outer_records_expected": 1100,
            "inner_records_expected": 4400,
            "inner_record_layout": "each outer's 4 inner roles (Dij, i != o) score that "
                                   "outer's held-out images: 4 x 1100 = 4400 records",
            "rule": "row for outer o comes from Eo_adapted; row for outer o / inner i comes "
                    "from Dij_adapted which excludes both o and i; each inner role trains on "
                    "1100 - |outer o| images",
            "local_fold_cross_check": {
                "fold_sizes_from_official1100_grouped_folds_csv": {"0": 8, "1": 82, "2": 486,
                                                                   "3": 187, "4": 337},
                "derived_outer_pool_sizes": [1092, 1018, 614, 913, 763],
                "historical_report_outer_pool_sizes": [1092, 1018, 614, 913, 763],
                "match": True,
            },
            "fields_required": ["outer_fold", "held_fold", "model_task", "file_name",
                                "label", "score", "image_sha256", "evidence"],
            "score_semantics": "sigmoid-space probability, original precision preserved",
            "historical_check_value": {"f1": 0.923257,
                                       "meaning": "read-back check of the original nested protocol"},
        },
        "consequence": {
            "unaffected": "the leaderboard study runs on the frozen production weights only, so "
                          "the 1,200-image H0 baseline, the D-group parameter selection, C's "
                          "production-weight clip forward and the R-group paired review all "
                          "remain executable exactly as written",
            "B": "D-group H1/BU selection is possible; the 5-fold training-side isolation check "
                 "and the production delta calibration from the 5 Eo outer-fold score pools are "
                 "impossible",
            "C": "the CPU geometry audit and the production-model clip re-judging on the 1,200 "
                 "study images are possible on the production weights; fold-weight re-judging "
                 "and the production kappa calibration from the Eo pools are impossible",
            "overall": "no candidate can claim official training-side holdout evidence. If H1 or "
                       "H2 is ever promoted, the delta or kappa constant must come from the "
                       "D-group tuning pool instead of the Eo pool, which is a documented "
                       "protocol deviation requiring the captain's and D's written sign-off.",
            "recommendation": "keep H0 as the default submission; treat any H1/H2 result as "
                              "leaderboard-study evidence and let D decide whether the R-group "
                              "gate plus a D-calibrated constant is enough to change the pack",
        },
        "next_action": "no restore action exists. The gap is recorded so D can audit exactly what "
                       "was missing; A_训练折资产恢复清单_20261123.json is retained as a loss "
                       "record (paths, bytes, SHA-256) rather than a work item.",
    }
    (OUT / "A_已核验角色分数_20261123.json").write_text(
        json.dumps(role_statement, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "status": inventory["status"],
        "fire_at_t0": scores["fire_at_t0"],
        "fire_by_split": dict(fire_by_split),
        "forward_seconds_sum": scores["forward_seconds_sum"],
        "D_human_weighted": {k: round(v, 4) if isinstance(v, float) else v
                             for k, v in inventory["baseline_metrics_view"]["tuning_D"]["human_weighted"].items()},
        "D_mixed": {k: round(v, 4) if isinstance(v, float) else v
                    for k, v in inventory["baseline_metrics_view"]["tuning_D"]["mixed_equal_weight"].items()},
        "R_human_weighted": {k: round(v, 4) if isinstance(v, float) else v
                             for k, v in inventory["baseline_metrics_view"]["holdout_R"]["human_weighted"].items()},
        "R_mixed": {k: round(v, 4) if isinstance(v, float) else v
                    for k, v in inventory["baseline_metrics_view"]["holdout_R"]["mixed_equal_weight"].items()},
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
