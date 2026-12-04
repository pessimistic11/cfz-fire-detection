#!/usr/bin/env python3
"""N6.B 本地准备：构建五折 1:1 负例过采样清单、防泄漏审计与 4090 包。

协议：docs/coordination/N6B平衡负样本双模式训练计划.md（2026-08-29 冻结）
唯一变量：每折训练侧官方负例确定性过采样至与正例出现次数相等（有效 1:1）。
重复规则（无随机数）：r = P // N；负例按 sha256 升序，前 rem=P-r*N 张重复 r+1 次，
其余重复 r 次；正例 repeat_count=1。

用法：
  python scripts/n6b_prepare.py            # 构建清单+审计+包+zip
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
BASE_BUNDLE = PROJECT / "dist" / "dfs_h25_4090_20260829" / "dfs_h25_4090_bundle"
OUT_ROOT = PROJECT / "dist" / "n6b_4090_20260829"
BUNDLE = OUT_ROOT / "n6b_4090_bundle"
AUDIT_DIR = PROJECT / "data" / "n6b_20260829"

TRAINING_BLOCK = {
    "imgsz": 640, "epochs": 50, "batch": 16, "optimizer": "auto", "lr0": 0.01,
    "mosaic": 1.0, "close_mosaic": 10, "mixup": 0.0, "patience": 0,
    "deterministic": True, "workers": 4, "device": 0,
}
INFERENCE_BLOCK = {
    "imgsz": 640, "minimum_saved_confidence": 0.001,
    "image_score": "maximum fire bounding-box confidence; zero when no box",
    "ensemble_score": "arithmetic mean of the three fixed seed scores",
}
CALIBRATION_BLOCK = {
    "primary": "maximum pooled OOF image-level F1",
    "tie_break_1": "maximum Recall",
    "tie_break_2": "widest score-free threshold plateau",
    "tie_break_3": "closest to historical threshold 0.11",
    "weight_search": False,
}

EXEC_NOTES = """# N6.B RTX 4090 执行说明

本包执行冻结的 N6.B 单 seed（20260723）五折 OOF：官方负例确定性过采样至有效 1:1。
命令行沿用 runner 的 `N5.H` 别名，配置中的真实候选名是 `N6.B`。

## 验包与试运行

```bash
python scripts/n5_cloud_runner.py --bundle-root . --output-root /root/work/n6b_runs --candidate N5.H --stage verify
python scripts/n5_cloud_runner.py --bundle-root . --output-root /root/work/n6b_runs --candidate N5.H --stage all
```

runner 按折断点复用完整结果；不完整目录不覆盖，另起 retry 目录。只运行这一项，
不自动补 seed、不运行 N5.R、不改任何参数。

## 门槛归属（重要）

云端评估器输出的 screening/decision 使用旧 N5.H 规则（Recall>=0.94、TP损失<=3），
对 N6.B **不具权威性**。权威双门槛（Gate R 排名筛选 / Gate D 部署资格）在结果回收后
由本地 `scripts/n6b_evaluate.py` 按
`docs/coordination/N6B平衡负样本双模式训练计划.md` §5 一次性裁决。

## 回收

```bash
cd /root/work && tar -C /root/work -czf n6b_result_20260829.tar.gz n6b_runs
sha256sum n6b_result_20260829.tar.gz
```

本包数据集只含官方 1100 张图；DFS 图片与压力集未打包、不得上传。
"""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def build_config() -> dict:
    return {
        "schema_version": 1,
        "protocol": "n6b_balanced_negative_oversampling_dual_mode_oof_20260829",
        "candidate": "N6.B",
        "parent_protocol": "n3_yolo11n_official1100_source_family_oof_then_full_train",
        "architecture": "yolo11n",
        "seed": 20260723,
        "seeds": [20260723],
        "folds": 5,
        "training": TRAINING_BLOCK,
        "inference": INFERENCE_BLOCK,
        "calibration": CALIBRATION_BLOCK,
        "only_change": (
            "deterministic official-negative oversampling to an effective 1:1 "
            "positive:negative occurrence ratio in each official training fold; "
            "no external images; validation side unchanged"
        ),
        "oversampling": {
            "target_effective_ratio": "1:1 per fold",
            "rule": (
                "positives repeat_count=1; negatives repeat_count = P//N, plus one extra "
                "for the first (P mod N) negatives ordered by sha256 ascending; no RNG"
            ),
            "dataset_source": "official1100 only",
            "external_images_used": False,
            "dfs_used": False,
        },
        "single_seed_baseline": {
            "threshold": 0.0061644616, "tp": 843, "fp": 205, "fn": 21, "tn": 31,
            "f1": 0.881799, "recall": 0.975694,
        },
        "single_seed_promotion_gates": {
            "ranking_screening_f1_minimum": 0.884799,
            "ranking_screening_recall_minimum": 0.92,
            "ranking_screening_fp_maximum": 175,
            "note": (
                "authoritative N6.B gates are adjudicated locally by scripts/n6b_evaluate.py; "
                "the cloud evaluator applies legacy N5.H screening which is NON-AUTHORITATIVE for N6.B"
            ),
        },
        "deployment_gate_after_recovery": {
            "threshold_rule": (
                "highest-recall threshold on pooled official OOF with specificity >= 0.80 "
                "(FP <= 47/236); tie-break higher threshold"
            ),
            "official_oof_recall_minimum": 0.90,
            "stress_total_fpr_mean_maximum": 0.45,
            "stress_smoke_only_fpr_mean_maximum": 0.45,
            "stress_total_fpr_worst_fold_maximum": 0.60,
            "stress_evaluation_location": "local only; stress images never uploaded to cloud",
        },
    }


def build_fold_manifests(official: list[dict[str, str]]) -> list[dict]:
    folds = []
    for heldout in range(5):
        val_rows = [r for r in official if int(r["fold"]) == heldout]
        train_rows = [r for r in official if int(r["fold"]) != heldout]
        positives = [r for r in train_rows if int(r["label"]) == 1]
        negatives = [r for r in train_rows if int(r["label"]) == 0]
        if not positives or not negatives:
            raise ValueError(f"fold{heldout}: empty side P={len(positives)} N={len(negatives)}")
        p_count, n_count = len(positives), len(negatives)
        base_repeat = p_count // n_count
        remainder = p_count - base_repeat * n_count
        neg_sorted = sorted(negatives, key=lambda r: r["sha256"])
        records = []
        for r in positives:
            records.append([r["file_name"], "1", r["source_family"], "1", r["sha256"],
                            "official1100", "", ""])
        for i, r in enumerate(neg_sorted):
            repeat = base_repeat + 1 if i < remainder else base_repeat
            records.append([r["file_name"], "0", r["source_family"], str(repeat), r["sha256"],
                            "official1100", "", ""])
        neg_occurrences = sum(int(x[3]) for x in records if x[1] == "0")
        pos_occurrences = sum(int(x[3]) for x in records if x[1] == "1")
        if neg_occurrences != pos_occurrences:
            raise AssertionError("1:1 invariant violated")
        # 隔离检查：成员与 source family 均不得跨训练/留出
        train_names = {x[0] for x in records}
        val_names = {r["file_name"] for r in val_rows}
        train_fams = {r["source_family"] for r in train_rows}
        val_fams = {r["source_family"] for r in val_rows}
        if train_names & val_names:
            raise AssertionError(f"fold{heldout}: member leakage")
        if train_fams & val_fams:
            raise AssertionError(f"fold{heldout}: source-family leakage")
        folds.append({
            "heldout_fold": heldout,
            "official_train_images": len(train_rows),
            "positives": p_count, "negatives": n_count,
            "negative_base_repeat": base_repeat, "negatives_extra_one": remainder,
            "effective_positives": pos_occurrences, "effective_negatives": neg_occurrences,
            "effective_train_occurrences": pos_occurrences + neg_occurrences,
            "official_validation_images": len(val_rows),
            "member_overlap_with_val": 0, "family_overlap_with_val": 0,
        })
    return folds


def write_fold_csvs(fold_dir: Path, official: list[dict[str, str]]) -> dict[str, str]:
    hashes = {}
    header = ["file_name", "label", "source_family", "repeat_count", "sha256",
              "dataset_source", "component_id", "negative_subtype"]
    for heldout in range(5):
        val_rows = [r for r in official if int(r["fold"]) == heldout]
        train_rows = [r for r in official if int(r["fold"]) != heldout]
        positives = [r for r in train_rows if int(r["label"]) == 1]
        negatives = sorted((r for r in train_rows if int(r["label"]) == 0),
                           key=lambda r: r["sha256"])
        p_count, n_count = len(positives), len(negatives)
        base_repeat = p_count // n_count
        remainder = p_count - base_repeat * n_count
        out = fold_dir / f"fold{heldout}_train_h.csv"
        with out.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            for r in positives:
                writer.writerow([r["file_name"], "1", r["source_family"], "1", r["sha256"],
                                 "official1100", "", ""])
            for i, r in enumerate(negatives):
                repeat = base_repeat + 1 if i < remainder else base_repeat
                writer.writerow([r["file_name"], "0", r["source_family"], str(repeat), r["sha256"],
                                 "official1100", "", ""])
        hashes[f"fold{heldout}_train_h.csv"] = sha256_file(out)
    return hashes


def prune_dataset(bundle: Path, official_names: set[str]) -> tuple[int, int]:
    removed_images = removed_labels = 0
    official_stems = {Path(n).stem for n in official_names}
    for sub, is_label in (("images", False), ("labels", True)):
        folder = bundle / "dataset" / sub / "all"
        for path in folder.iterdir():
            if path.is_file() and path.stem not in official_stems:
                path.unlink()
                if is_label:
                    removed_labels += 1
                else:
                    removed_images += 1
    remaining_images = len(list((bundle / "dataset" / "images" / "all").iterdir()))
    remaining_labels = len(list((bundle / "dataset" / "labels" / "all").iterdir()))
    if remaining_images != 1100 or remaining_labels != 1100:
        raise AssertionError(
            f"dataset prune mismatch: images={remaining_images} labels={remaining_labels}")
    return removed_images, removed_labels


def rebuild_bundle_manifest(bundle: Path) -> dict:
    records = []
    for path in sorted(p for p in bundle.rglob("*") if p.is_file()
                       and p.name != "bundle_manifest.json"):
        records.append({
            "path": path.relative_to(bundle).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    payload = {
        "schema_version": 1,
        "kind": "n6b_balanced_negative_oversampling_single_seed_oof_bundle",
        "official_images": 1100,
        "external_images": 0,
        "file_count": len(records),
        "total_bytes_excluding_manifest": sum(r["bytes"] for r in records),
        "files": records,
    }
    (bundle / "bundle_manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return payload


def main() -> int:
    if not BASE_BUNDLE.is_dir():
        raise SystemExit(f"base bundle missing: {BASE_BUNDLE}")
    official = read_csv_rows(BASE_BUNDLE / "manifests" / "official1100_grouped_folds.csv")
    if len(official) != 1100 or len({r["file_name"] for r in official}) != 1100:
        raise SystemExit("official manifest must contain 1100 unique images")

    if BUNDLE.exists():
        shutil.rmtree(BUNDLE)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    shutil.copytree(BASE_BUNDLE, BUNDLE)

    # 清理 H25 专属文件，换成 N6.B 版本
    (BUNDLE / "configs" / "dfs_h25.json").unlink(missing_ok=True)
    (BUNDLE / "DFS_H25_云端执行说明.md").unlink(missing_ok=True)
    (BUNDLE / "云端执行说明.md").unlink(missing_ok=True)
    (BUNDLE / "N6B_云端执行说明.md").write_text(EXEC_NOTES, encoding="utf-8")
    (BUNDLE / "configs" / "n5_h.json").write_text(
        json.dumps(build_config(), ensure_ascii=False, indent=1), encoding="utf-8")

    removed_images, removed_labels = prune_dataset(BUNDLE, {r["file_name"] for r in official})
    fold_hashes = write_fold_csvs(BUNDLE / "n5_data" / "fold_manifests", official)
    folds = build_fold_manifests(official)
    payload = rebuild_bundle_manifest(BUNDLE)

    audit = {
        "schema_version": 1,
        "protocol": "n6b_local_preparation_audit_20260829",
        "ok": True,
        "inputs": {
            "base_bundle": str(BASE_BUNDLE),
            "official_manifest": {
                "path": str(BUNDLE / "manifests" / "official1100_grouped_folds.csv"),
                "rows": len(official),
                "sha256": sha256_file(BUNDLE / "manifests" / "official1100_grouped_folds.csv"),
            },
        },
        "rules": {
            "only_change": "official negative oversampling to effective 1:1",
            "deterministic": True,
            "rng_used": False,
            "external_images_used": False,
            "dfs_used": False,
            "stress_set_used": False,
            "validation_side_oversampled": False,
            "official_labels_modified": False,
        },
        "folds": folds,
        "config_sha256": sha256_file(BUNDLE / "configs" / "n5_h.json"),
        "fold_manifest_sha256": fold_hashes,
        "dataset_prune": {
            "removed_dfs_images": removed_images,
            "removed_dfs_labels": removed_labels,
            "remaining_images": 1100, "remaining_labels": 1100,
        },
        "bundle": {
            "root": str(BUNDLE),
            "file_count": payload["file_count"],
            "total_bytes_excluding_manifest": payload["total_bytes_excluding_manifest"],
        },
    }
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    (AUDIT_DIR / "n6b_local_preparation_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=1), encoding="utf-8")

    zip_path = OUT_ROOT / "n6b_4090_bundle.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(BUNDLE.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(BUNDLE).as_posix())
    print(f"bundle: {BUNDLE} files={payload['file_count']}")
    print(f"zip: {zip_path} bytes={zip_path.stat().st_size} sha256={sha256_file(zip_path)}")
    for f in folds:
        print(f"fold{f['heldout_fold']}: P={f['positives']} N={f['negatives']} "
              f"r={f['negative_base_repeat']}+{f['negatives_extra_one']} "
              f"effective={f['effective_positives']}+{f['effective_negatives']} "
              f"val={f['official_validation_images']}")
    print(f"audit: {AUDIT_DIR / 'n6b_local_preparation_audit.json'} ok=true")
    return 0


if __name__ == "__main__":
    sys.exit(main())
