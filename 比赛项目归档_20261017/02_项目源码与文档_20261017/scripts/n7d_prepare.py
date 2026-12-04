#!/usr/bin/env python3
"""N7.D 本地准备：官方1100 + 628张 Smoke100k 日常负样本 的五折执行包。

协议：docs/coordination/N7D部署专用模型训练计划.md（2026-08-30 用户批准）。
- 训练负样本：Smoke100k-H smoke_free_image 随机 628 张（种子 20260830），
  与标定集 300 张（同种子先抽）索引不相交；空标签。
- 复用 n5 runner 的 H 分支（candidate 别名 N5.H7D → configs/n7d.json，
  折清单 n5_data/fold_manifests/fold{k}_train_h.csv，repeat_count=1）。

用法：python scripts/n7d_prepare.py
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import shutil
import zipfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
BASE_ZIP = Path(r"F:\AI\fire_project\c_drive_archive_20260830\dist\n6f_4090_20260830\n6f_4090_bundle.zip")
SMOKE_ZIP = Path(r"F:\AI\temp_smoke100k\smoke100k-H.zip")
OUT = PROJECT / "dist" / "n7d_4090_20260830"
BUNDLE = OUT / "n7d_4090_bundle"
EVAL_MANIFEST = Path(r"F:\AI\fire_project\calibration_20260830\frames_smokefree")
SEED = 20260830
N_TRAIN_NEG = 628

NOTES = """# N7.D RTX 4090 执行说明

协议：docs/coordination/N7D部署专用模型训练计划.md（2026-08-30 用户批准）。
官方 1100 + 628 张 Smoke100k 日常负样本（空标签），五折 OOF，seed 20260723。
CLI 沿用 runner 别名 N5.H7D（走 H 分支折清单），真实候选名 N7.D。

```bash
python scripts/n7d_cloud_runner.py --bundle-root . --output-root /root/work/n7d_runs --candidate N5.H7D --stage verify
python scripts/n7d_cloud_runner.py --bundle-root . --output-root /root/work/n7d_runs --candidate N5.H7D --stage all
```

云端评估器 screening 无权威性；权威裁决（E1 标定集报警率<=5% 且 T_d<=0.30、
E2 官方 OOF Recall>=0.80、E3 完整性）在回收后由本地 scripts/n7d_evaluate.py 执行。

回收：
```bash
cd /root/work && tar -czf n7d_result.tar.gz n7d_runs && sha256sum n7d_result.tar.gz
```
"""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_config() -> dict:
    return {
        "schema_version": 1,
        "protocol": "n7d_deployment_noise_suppression_oof_20260830",
        "candidate": "N7.D",
        "parent_protocol": "n3_yolo11n_official1100_source_family_oof",
        "architecture": "yolo11n",
        "seed": 20260723,
        "seeds": [20260723],
        "folds": 5,
        "training": {"imgsz": 640, "epochs": 50, "batch": 16, "optimizer": "auto",
                     "lr0": 0.01, "mosaic": 1.0, "close_mosaic": 10, "mixup": 0.0,
                     "patience": 0, "deterministic": True, "workers": 4, "device": 0},
        "inference": {"imgsz": 640, "minimum_saved_confidence": 0.001,
                      "image_score": "maximum fire bounding-box confidence; zero when no box"},
        "calibration": {"primary": "maximum pooled OOF image-level F1",
                        "tie_break_1": "maximum Recall", "weight_search": False},
        "only_change": ("add 628 Smoke100k-H smoke_free_image everyday negatives "
                        "(empty labels, identical set in every fold training side)"),
        "everyday_negatives": {
            "source": "Smoke100k-H/train+test smoke_free_image",
            "n_train": N_TRAIN_NEG,
            "sampling_seed": SEED,
            "disjoint_from_eval_calibration_300": True,
            "license_note": "Smoke100k paper states CC BY 4.0; verify LICENSE inside archive before external use",
        },
        "authoritative_gates_note": ("E1 calibration alarm rate<=5% with T_d<=0.30, "
                                     "E2 official OOF recall>=0.80 at T_d, E3 completeness; "
                                     "adjudicated locally by scripts/n7d_evaluate.py; "
                                     "cloud evaluator screening NON-AUTHORITATIVE"),
        "promotion_gates": {"note": "authoritative gates adjudicated locally"},
    }


def main() -> int:
    assert BASE_ZIP.is_file() and SMOKE_ZIP.is_file(), "base or smoke zip missing"
    if BUNDLE.exists():
        shutil.rmtree(BUNDLE)
    OUT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(BASE_ZIP) as z:
        z.extractall(BUNDLE)

    # 标定评估集 300 张的源索引（与当日抽样算法一致）
    with zipfile.ZipFile(SMOKE_ZIP) as z:
        all_names = sorted(n for n in z.namelist()
                           if n.endswith(".png") and "smoke_free_image" in n)
    rng_eval = random.Random(SEED)
    eval_sample = set(rng_eval.sample(all_names, 300))
    pool = sorted(set(all_names) - eval_sample)
    rng_train = random.Random(SEED)
    train_sample = sorted(rng_train.sample(pool, N_TRAIN_NEG))
    assert not (set(train_sample) & eval_sample), "train/eval index overlap"

    # 提取 628 张为 jpg + 空标签
    neg_csv = [["file_name", "label", "source_family", "repeat_count", "sha256",
                "dataset_source", "component_id", "negative_subtype"]]
    img_dir = BUNDLE / "dataset" / "images" / "all"
    lab_dir = BUNDLE / "dataset" / "labels" / "all"
    with zipfile.ZipFile(SMOKE_ZIP) as z:
        for i, member in enumerate(train_sample, 1):
            data = z.read(member)
            name = f"n7dneg_{i:04d}.jpg"
            (img_dir / name).write_bytes(data)
            (lab_dir / (Path(name).stem + ".txt")).write_text("", encoding="utf-8")
            neg_csv.append([name, "0", "smokefree", "1", hashlib.sha256(data).hexdigest(),
                            "smoke100k_H_smoke_free", "", "everyday_scene"])

    official = list(csv.DictReader(open(BUNDLE / "manifests" / "official1100_grouped_folds.csv",
                                        encoding="utf-8-sig")))
    assert len(official) == 1100
    header = neg_csv[0]
    fold_dir = BUNDLE / "n5_data" / "fold_manifests"
    fold_hashes = {}
    for heldout in range(5):
        train_rows = [r for r in official if int(r["fold"]) != heldout]
        out_csv = fold_dir / f"fold{heldout}_train_h.csv"
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            for r in train_rows:
                w.writerow([r["file_name"], r["label"], r["source_family"], "1", r["sha256"],
                            "official1100", "", ""])
            for row in neg_csv[1:]:
                w.writerow(row)
        fold_hashes[out_csv.name] = sha256_file(out_csv)
        val_names = {r["file_name"] for r in official if int(r["fold"]) == heldout}
        assert not (val_names & {r[0] for r in neg_csv[1:]})

    (BUNDLE / "configs" / "n7d.json").write_text(json.dumps(build_config(), ensure_ascii=False, indent=1),
                                                 encoding="utf-8")
    runner_src = (BUNDLE / "scripts" / "n5_cloud_runner.py").read_text(encoding="utf-8")
    old_map = 'CANDIDATE_FILES = {"N5.0": "n5_0.json", "N5.H": "n5_h.json", "N5.R": "n5_r.json"}'
    new_map = 'CANDIDATE_FILES = {"N5.H7D": "n7d.json"}'
    assert old_map in runner_src
    (BUNDLE / "scripts" / "n7d_cloud_runner.py").write_text(
        runner_src.replace(old_map, new_map), encoding="utf-8")
    (BUNDLE / "N7D_云端执行说明.md").write_text(NOTES, encoding="utf-8")

    # 移除多余候选配置（防误跑）
    for stale in ("n5_0.json", "n5_h.json", "n5_r.json", "n5_protocol_lock.json",
                  "dfs_h25.json", "n5_h_s21.json", "n5_h_s22.json", "n5_r_s21.json", "n5_r_s22.json"):
        (BUNDLE / "configs" / stale).unlink(missing_ok=True)

    records = []
    for path in sorted(p for p in BUNDLE.rglob("*") if p.is_file()
                       and p.name != "bundle_manifest.json"):
        records.append({"path": path.relative_to(BUNDLE).as_posix(),
                        "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    (BUNDLE / "bundle_manifest.json").write_text(json.dumps(
        {"schema_version": 1, "kind": "n7d_deployment_noise_suppression_bundle",
         "file_count": len(records), "files": records}, ensure_ascii=False, indent=1),
        encoding="utf-8")

    (OUT / "n7d_train_negative_provenance.csv").write_text(
        "\n".join([",".join([r[0], r[4], member]) for r, member in
                   zip(neg_csv[1:], train_sample)]), encoding="utf-8")

    zip_path = OUT / "n7d_4090_bundle.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(BUNDLE.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(BUNDLE).as_posix())
    print(f"bundle files={len(records)}")
    print(f"zip bytes={zip_path.stat().st_size} sha256={sha256_file(zip_path)}")
    print(f"train negatives={N_TRAIN_NEG} eval disjoint verified; provenance csv written")
    return 0


if __name__ == "__main__":
    main()
