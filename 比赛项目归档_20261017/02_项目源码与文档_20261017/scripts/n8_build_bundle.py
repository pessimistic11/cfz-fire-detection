#!/usr/bin/env python3
"""N8 frozen-input inventory and self-contained 4090 bundle builder.

Protocol (frozen): docs/coordination/N8二阶段否决器任务书.md §3/§4-N8.0.

Subcommands:
  inventory --out <runs/n8_YYYYMMDD/n8_0_inventory.json>
      Re-verify every frozen input: existence, SHA-256, counts, filename-set
      equality, per-image SHA against the official fold manifest. Records the
      two task-book path/count discrepancies found on 2026-08-30 (B5 crops live
      in the C-drive archive data dir; the DFS 328-image stress set lives in
      data/dfs_reliability_20260829, while F:/AI/fire_project/stress_sets holds
      an older 75-row risk manifest).
  bundle --staging <dist/n8_4090_YYYYMMDD> --zip <...zip>
      Stage reference inputs, official 1100 images, B5 crops, reusable
      inference code and the N8 scripts; run the blind-path guard plus an
      OpenFire/blind/lockbox grep over the staging tree; write manifest.json
      with per-file SHA-256; zip it for upload.

C-drive hygiene: everything heavy lands on F:/AI/fire_project (CLAUDE.md rule).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.blind_path_guard import find_forbidden_segment  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = Path("F:/AI/fire_project/c_drive_archive_20260830")
OFFICIAL_IMAGES = PROJECT_ROOT / "train" / "images"
FOLDS_MANIFEST = PROJECT_ROOT / "data" / "n3_20260820" / "official1100_grouped_folds.csv"
POOLED_CSV = ARCHIVE / "runs/n3_20260820/recovered/extracted/n3_runs_20260820/calibration/pooled_oof_predictions.csv"
FROZEN_CALIBRATION = POOLED_CSV.parent / "frozen_calibration.json"
QWEN_VERIFIER_CONFIG = PROJECT_ROOT / "configs/school_selection_20260826/qwen_verifier.json"
DEPLOYMENT_B0 = PROJECT_ROOT / "configs/school_selection_20260826/deployment_b0.json"
N3_FINAL_CONFIG = PROJECT_ROOT / "configs/n3_yolo_final_20260820.json"
B5_CROPS_DIR = ARCHIVE / "data/b5_20260826_v2"
B5_EVAL_DIR = ARCHIVE / "runs/school_selection_20260826/stage5/evaluation_authoritative_20260827"
CALIBRATION_DIR = Path("F:/AI/fire_project/calibration_20260830")
STRESS_MANIFEST_TASKBOOK = Path("F:/AI/fire_project/stress_sets/stress_sets_manifest.csv")
STRESS_ALLOWLIST_DFS = PROJECT_ROOT / "data/dfs_reliability_20260829/manifests/dfs_negative_stress_allowlist.csv"

EXPECTED = {
    "pooled_oof_predictions.csv": "dcecd4abb0adf8ea61d521d63317dc43d5824665a6a1baa65d5d0c2943bf88d0",
    "official1100_grouped_folds.csv": "30b9510b4b0f81cf6a1bcdbf41cdc71374090a78d6965c4cbc24c0c7e6b3a55d",
    "qwen_verifier.json": "44d48fcb7b25e088fe4fa0a135429abbf4c4d312118e39cd2cbc490b8da19967",
    "b5_evaluation.json": "9047c7576bd438705f8f8c1fab4b1a4834169736100590dd49d0d9ec5a8b27e7",
    "paired_predictions.csv": "98fadfcd82e51f248e7f8b77d74a58b4ca7ed5d2a71a9447c2bed0737d710ad5",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_file(path: Path, expected_sha: str | None = None) -> dict:
    item = {"path": str(path), "exists": path.is_file()}
    if item["exists"]:
        item["sha256"] = sha256_file(path)
        item["bytes"] = path.stat().st_size
        if expected_sha:
            item["expected_sha256"] = expected_sha
            item["sha_match"] = item["sha256"] == expected_sha
    return item


def check_b5_crops() -> dict:
    result: dict = {"root": str(B5_CROPS_DIR)}
    manifest_path = B5_CROPS_DIR / "crop_manifest.csv"
    result["crop_manifest"] = check_file(manifest_path)
    if not result["crop_manifest"]["exists"]:
        result["status"] = "missing"
        return result
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    unique_images = {row["file_name"] for row in rows}
    missing = [
        row["crop_file"]
        for row in rows
        if not (B5_CROPS_DIR / row["crop_file"]).is_file()
    ]
    result.update({
        "crops": len(rows),
        "positive_crops": sum(int(row["label"]) for row in rows),
        "negative_crops": sum(1 - int(row["label"]) for row in rows),
        "unique_images": len(unique_images),
        "crop_files_missing": len(missing),
        "expected": {"crops": 4435, "positive_crops": 3054, "negative_crops": 1381, "unique_images": 1100},
    })
    result["counts_match"] = (
        len(rows) == 4435
        and result["positive_crops"] == 3054
        and result["negative_crops"] == 1381
        and len(unique_images) == 1100
        and not missing
    )
    result["status"] = "ok" if result["counts_match"] else "mismatch"
    return result


def check_calibration_set() -> dict:
    result: dict = {"root": str(CALIBRATION_DIR)}
    result["calibration_report.json"] = check_file(CALIBRATION_DIR / "calibration_report.json")
    result["calibration_scores.csv"] = check_file(CALIBRATION_DIR / "calibration_scores.csv")
    if result["calibration_scores.csv"]["exists"]:
        with (CALIBRATION_DIR / "calibration_scores.csv").open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        threshold = 0.03267567345
        above = [row for row in rows if float(row["ensemble"]) >= threshold]
        from collections import Counter
        by_source = Counter(row["source"] for row in rows)
        above_by_source = Counter(row["source"] for row in above)
        result.update({
            "frames_total": len(rows),
            "frames_by_source": dict(by_source),
            "frames_above_deployment_threshold": len(above),
            "baseline_alarm_rate": len(above) / len(rows),
            "taskbook_note": (
                "Task book N8.2 estimates '约 210 帧' from a 422-frame base; the frozen rule "
                "'score >= 0.03267567345' selects 361 of 723 frames (rate 0.4993 matching the "
                "recorded 49.9% baseline). The rule, not the estimate, governs."
            ),
        })
    for sub in ("frames_raw", "frames_smokefree", "everyday_user"):
        directory = CALIBRATION_DIR / sub
        result[sub] = {"exists": directory.is_dir(), "files": len(list(directory.glob("*.jpg"))) if directory.is_dir() else 0}
    return result


def check_stress_sets() -> dict:
    result: dict = {}
    result["taskbook_path"] = {
        "path": str(STRESS_MANIFEST_TASKBOOK),
        **check_file(STRESS_MANIFEST_TASKBOOK),
    }
    if STRESS_MANIFEST_TASKBOOK.is_file():
        with STRESS_MANIFEST_TASKBOOK.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        result["taskbook_path"].update({
            "rows": len(rows),
            "accepted_yes": sum(1 for row in rows if row.get("accepted") == "yes"),
            "note": "2026-06-29 competition_val risk manifest, NOT the DFS 328-image stress set.",
        })
    result["dfs_stress_allowlist"] = {"path": str(STRESS_ALLOWLIST_DFS), **check_file(STRESS_ALLOWLIST_DFS)}
    if STRESS_ALLOWLIST_DFS.is_file():
        with STRESS_ALLOWLIST_DFS.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        missing = [row["file_name"] for row in rows if not Path(row["image_path"]).is_file()]
        result["dfs_stress_allowlist"].update({
            "rows": len(rows),
            "files_missing": len(missing),
            "expected_rows": 328,
            "count_match": len(rows) == 328 and not missing,
            "note": "Actual DFS 328-image one-shot stress set (N8.3), images under F:/AI/火灾/数据集/DFS/.",
        })
    return result


def check_official_images(pooled_rows: list[dict]) -> dict:
    result: dict = {"path": str(OFFICIAL_IMAGES)}
    images = sorted(p.name for p in OFFICIAL_IMAGES.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    result["image_count"] = len(images)
    result["jpg_count"] = sum(1 for name in images if name.lower().endswith(".jpg"))
    result["png_count"] = sum(1 for name in images if name.lower().endswith(".png"))
    csv_names = sorted(row["file_name"] for row in pooled_rows)
    result["filename_set_equals_csv"] = images == csv_names
    with FOLDS_MANIFEST.open("r", encoding="utf-8-sig", newline="") as handle:
        manifest_rows = list(csv.DictReader(handle))
    manifest_by_name = {row["file_name"]: row for row in manifest_rows}
    mismatched = []
    for name in images:
        row = manifest_by_name.get(name)
        if row is None:
            mismatched.append({"file_name": name, "reason": "absent_from_fold_manifest"})
            continue
        if sha256_file(OFFICIAL_IMAGES / name) != row["sha256"]:
            mismatched.append({"file_name": name, "reason": "sha_mismatch"})
    result["fold_manifest_rows"] = len(manifest_rows)
    result["per_file_sha_mismatches"] = mismatched
    result["taskbook_note"] = (
        "Task book says 'jpg count = 1100'; the actual directory holds 1088 .jpg + 12 .png "
        "(the 12 PNGs are raw_fire_relabel_dp_* and appear in the authoritative CSV). "
        "The binding check is filename-set equality with the CSV plus per-file SHA."
    )
    result["status"] = "ok" if (len(images) == 1100 and result["filename_set_equals_csv"] and not mismatched) else "mismatch"
    return result


def cmd_inventory(args: argparse.Namespace) -> int:
    pooled = check_file(POOLED_CSV, EXPECTED["pooled_oof_predictions.csv"])
    inventory: dict = {
        "date": "2026-08-30",
        "protocol": "N8二阶段否决器任务书 §3 frozen inputs re-verification",
        "inputs": {},
    }
    inventory["inputs"]["1_pooled_oof_predictions.csv"] = pooled
    inventory["inputs"]["1b_frozen_calibration.json"] = check_file(FROZEN_CALIBRATION)
    inventory["inputs"]["2_official1100_grouped_folds.csv"] = check_file(FOLDS_MANIFEST, EXPECTED["official1100_grouped_folds.csv"])
    inventory["inputs"]["4_qwen_verifier.json"] = check_file(QWEN_VERIFIER_CONFIG, EXPECTED["qwen_verifier.json"])
    inventory["inputs"]["4b_deployment_b0.json"] = check_file(DEPLOYMENT_B0)
    inventory["inputs"]["4c_n3_yolo_final_20260820.json"] = check_file(N3_FINAL_CONFIG)

    if pooled["exists"]:
        with POOLED_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
            pooled_rows = list(csv.DictReader(handle))
        inventory["inputs"]["3_official_images"] = check_official_images(pooled_rows)
    else:
        inventory["inputs"]["3_official_images"] = {"status": "skipped_pooled_csv_missing"}

    inventory["inputs"]["5_b5_crops"] = check_b5_crops()
    inventory["inputs"]["6_b5_authoritative_evaluation"] = {
        "b5_evaluation.json": check_file(B5_EVAL_DIR / "b5_evaluation.json", EXPECTED["b5_evaluation.json"]),
        "paired_predictions.csv": check_file(B5_EVAL_DIR / "paired_predictions.csv", EXPECTED["paired_predictions.csv"]),
    }
    inventory["inputs"]["7_everyday_calibration"] = check_calibration_set()
    inventory["inputs"]["8_stress_sets"] = check_stress_sets()
    inventory["inputs"]["9_cloud_model_snapshot"] = {
        "path": "/root/work/models/Qwen2-VL-2B-Instruct-ms",
        "status": "checked_at_cloud_health_check",
    }

    hard_ok = (
        pooled.get("sha_match") is True
        and inventory["inputs"]["2_official1100_grouped_folds.csv"].get("sha_match") is True
        and inventory["inputs"]["4_qwen_verifier.json"].get("sha_match") is True
        and inventory["inputs"]["3_official_images"].get("status") == "ok"
        and inventory["inputs"]["5_b5_crops"].get("status") == "ok"
    )
    inventory["hard_inputs_ok"] = hard_ok
    inventory["notes"] = [
        "Task book §1.3 'sweep max F1 = 0.894130' is a mislabel: the authoritative CSV's true "
        "sweep maximum is 0.889130 at T*=0.03267567345 (equals the frozen calibration "
        "threshold and the B0 deployment threshold). 0.894130 is the standing promotion gate "
        "(0.889130 + 0.005). See n8_0_anchors.json for the reproduction.",
        "B5 crops live at F:/AI/fire_project/c_drive_archive_20260830/data/b5_20260826_v2 "
        "(task book pointed at runs/school_selection_20260826/stage3, which holds only pilot "
        "outputs); counts match the frozen 4435/3054/1381.",
        "The DFS 328-image stress set lives at "
        "data/dfs_reliability_20260829/manifests/dfs_negative_stress_allowlist.csv; "
        "F:/AI/fire_project/stress_sets/stress_sets_manifest.csv is an older 75-row manifest.",
    ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(inventory, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "written": str(out),
        "hard_inputs_ok": hard_ok,
        "official_images_status": inventory["inputs"]["3_official_images"].get("status"),
        "b5_crops_status": inventory["inputs"]["5_b5_crops"].get("status"),
    }, ensure_ascii=False, indent=2))
    return 0 if hard_ok else 4


def copy_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def cmd_bundle(args: argparse.Namespace) -> int:
    staging = Path(args.staging)
    if staging.exists() and any(staging.iterdir()):
        raise FileExistsError(f"refusing non-empty staging dir: {staging}")
    staging.mkdir(parents=True, exist_ok=True)

    copy_file(POOLED_CSV, staging / "reference" / "pooled_oof_predictions.csv")
    copy_file(FROZEN_CALIBRATION, staging / "reference" / "frozen_calibration.json")
    copy_file(FOLDS_MANIFEST, staging / "manifests" / "official1100_grouped_folds.csv")
    copy_file(QWEN_VERIFIER_CONFIG, staging / "configs" / "qwen_verifier.json")
    copy_file(DEPLOYMENT_B0, staging / "configs" / "deployment_b0.json")
    copy_file(N3_FINAL_CONFIG, staging / "configs" / "n3_yolo_final_20260820.json")

    with POOLED_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        pooled_rows = list(csv.DictReader(handle))
    threshold = 0.03267567345
    band = [row for row in pooled_rows if float(row["ensemble_score"]) >= threshold]
    with (staging / "reference" / "n8_band_images.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(band[0].keys()))
        writer.writeheader()
        writer.writerows(band)

    images_target = staging / "images"
    images_target.mkdir(parents=True, exist_ok=True)
    for row in pooled_rows:
        shutil.copy2(OFFICIAL_IMAGES / row["file_name"], images_target / row["file_name"])

    crop_manifest_path = B5_CROPS_DIR / "crop_manifest.csv"
    copy_file(crop_manifest_path, staging / "b5_crops" / "crop_manifest.csv")
    copy_file(B5_CROPS_DIR / "build_summary.json", staging / "b5_crops" / "build_summary.json")
    with crop_manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        crop_rows = list(csv.DictReader(handle))
    crops_target = staging / "b5_crops" / "crops"
    crops_target.mkdir(parents=True, exist_ok=True)
    selection_rows = []
    best_by_image: dict[str, dict] = {}
    for row in crop_rows:
        confidence = float(row["proposal_confidence"])
        current = best_by_image.get(row["file_name"])
        if current is None or confidence > float(current["proposal_confidence"]):
            best_by_image[row["file_name"]] = row
    band_names = {row["file_name"] for row in band}
    for row in crop_rows:
        shutil.copy2(B5_CROPS_DIR / row["crop_file"], crops_target / Path(row["crop_file"]).name)
    for name in sorted(band_names):
        row = best_by_image.get(name)
        if row is None:
            continue
        selection_rows.append({
            "file_name": name,
            "crop_file": Path(row["crop_file"]).name,
            "proposal_confidence": row["proposal_confidence"],
            "selection_rule": "argmax proposal_confidence among the image's B5 crops (label-blind)",
        })
    with (staging / "b5_crops" / "n8_crop_selection.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file_name", "crop_file", "proposal_confidence", "selection_rule"])
        writer.writeheader()
        writer.writerows(selection_rows)

    for name in (
        "vlm_inference_engine.py",
        "n8_run_verifier.py", "n8_evaluate.py",
    ):
        copy_file(PROJECT_ROOT / "scripts" / name, staging / "scripts" / name)
    # vlm_inference_cli.py is intentionally excluded: its argparse help text
    # mentions a lockbox choice and it is not on the N8 execution path
    # (n8_run_verifier.py is self-contained).

    guide = """# N8 基座 Qwen2-VL-2B 零样本否决器 4090 包

冻结协议：docs/coordination/N8二阶段否决器任务书.md（第 2 节已冻结，云端不得改动）。

## 内容
- reference/pooled_oof_predictions.csv —— 权威 B0 池化 OOF 逐图分数（SHA 见 manifest.json）
- reference/frozen_calibration.json —— N3 冻结校准（T*=0.03267567345 与 plateau 记录）
- reference/n8_band_images.csv —— 正例带（ensemble_score >= T*）图像清单
- manifests/official1100_grouped_folds.csv —— 官方 1100 分折 manifest
- images/ —— 官方 1100 张原图
- b5_crops/ —— B5 冻结 crop 产物（4435）+ n8_crop_selection.csv（带内图最高置信 crop 选择，label-blind）
- configs/qwen_verifier.json —— 冻结提示词 v2 与推理参数（不得改写一个字）
- scripts/n8_run_verifier.py —— 云端推理入口；scripts/n8_evaluate.py —— 本地评估

## 云端执行（前台分片，教程 §5）
1. 体检：nvidia-smi；df -h /root（>=20GB）；确认 /root/work/models/Qwen2-VL-2B-Instruct-ms 存在。
2. 解包后 sha256sum 与 manifest.json 逐文件核对。
3. 运行：
   python3 scripts/n8_run_verifier.py \
     --model-path /root/work/models/Qwen2-VL-2B-Instruct-ms \
     --csv reference/pooled_oof_predictions.csv \
     --verifier-config configs/qwen_verifier.json \
     --images-dir images \
     --crops-dir b5_crops/crops \
     --crop-selection b5_crops/n8_crop_selection.csv \
     --output-dir <唯一新运行目录>
4. 解析失败率 >20% 会以退出码 2 终止：只许修解析代码，不许改提示词。
5. 结束后 tar + sha256sum 回收，保留远端运行目录。
"""
    (staging / "README_云端执行说明.md").write_text(guide, encoding="utf-8")

    # per-file manifest
    manifest = {"bundle": staging.name, "files": {}}
    for path in sorted(staging.rglob("*")):
        if path.is_file():
            manifest["files"][str(path.relative_to(staging)).replace("\\", "/")] = {
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
    manifest_path = staging / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # blind-path guard over every staged path
    refused = []
    for path in staging.rglob("*"):
        token = find_forbidden_segment(str(path))
        if token is not None:
            refused.append({"path": str(path.relative_to(staging)), "token": token})
    # grep for forbidden content in text files
    grep_hits = []
    grep = subprocess.run(
        ["grep", "-rIl", "-E", "OpenFire|openfire|blind_val|lockbox", str(staging)],
        capture_output=True, text=True,
    )
    for line in grep.stdout.splitlines():
        rel = str(Path(line).relative_to(staging)).replace("\\", "/")
        if rel != "manifest.json":
            grep_hits.append(rel)
    guard = {"blind_path_refusals": refused, "grep_hits": grep_hits}
    (staging / "guard_check.json").write_text(json.dumps(guard, ensure_ascii=False, indent=2), encoding="utf-8")
    if refused or grep_hits:
        print(json.dumps({"guard": "FAILED", **guard}, ensure_ascii=False))
        return 7

    zip_path = Path(args.zip)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED, allowZip64=True) as archive:
        for path in sorted(staging.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(staging))
    bundle_sha = sha256_file(zip_path)
    summary = {
        "staging": str(staging),
        "zip": str(zip_path),
        "zip_sha256": bundle_sha,
        "zip_bytes": zip_path.stat().st_size,
        "file_count": len(manifest["files"]) + 2,
        "band_images": len(band),
        "crop_selection_rows": len(selection_rows),
        "guard": "ok",
    }
    (staging / "bundle_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    inventory_parser = sub.add_parser("inventory", help="N8.0 frozen-input verification")
    inventory_parser.add_argument("--out", required=True)
    inventory_parser.set_defaults(func=cmd_inventory)

    bundle_parser = sub.add_parser("bundle", help="stage, guard, manifest and zip the 4090 bundle")
    bundle_parser.add_argument("--staging", required=True)
    bundle_parser.add_argument("--zip", required=True)
    bundle_parser.set_defaults(func=cmd_bundle)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
