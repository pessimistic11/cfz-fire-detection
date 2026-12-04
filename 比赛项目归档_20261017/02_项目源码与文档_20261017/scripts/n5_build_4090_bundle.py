"""Build a self-contained, hash-audited RTX 4090 bundle for N5 pilots."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def build(*, project_root: Path, output_root: Path) -> dict[str, object]:
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"refusing non-empty bundle output: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)

    n3_bundle = project_root / "dist" / "n3_nvidia_20260820"
    shutil.copytree(n3_bundle / "dataset", output_root / "dataset")
    copy_file(n3_bundle / "yolo11n.pt", output_root / "yolo11n.pt")
    copy_file(
        project_root / "data" / "n3_20260820" / "official1100_grouped_folds.csv",
        output_root / "manifests" / "official1100_grouped_folds.csv",
    )
    shutil.copytree(
        project_root / "data" / "n5_yolo_refinement" / "fold_manifests",
        output_root / "n5_data" / "fold_manifests",
    )
    copy_file(
        project_root / "data" / "n5_yolo_refinement" / "n5_local_preparation_audit.json",
        output_root / "n5_data" / "n5_local_preparation_audit.json",
    )
    copy_file(
        project_root / "data" / "review" / "N4错误图谱_20260820" / "错误图谱_语义终审_20260827.csv",
        output_root / "reference" / "n4_semantic_review.csv",
    )
    n3_calibration = (
        project_root / "runs" / "n3_20260820" / "recovered" / "extracted"
        / "n3_runs_20260820" / "calibration"
    )
    copy_file(
        n3_calibration / "pooled_oof_predictions.csv",
        output_root / "reference" / "n3_pooled_oof_predictions.csv",
    )
    copy_file(
        n3_calibration / "frozen_calibration.json",
        output_root / "reference" / "n3_frozen_calibration.json",
    )
    config_source = project_root / "configs" / "n5_yolo_refinement"
    copy_file(config_source / "n5_0_基线重放.json", output_root / "configs" / "n5_0.json")
    copy_file(config_source / "n5_h_困难负样本.json", output_root / "configs" / "n5_h.json")
    copy_file(config_source / "n5_r_高分辨率960.json", output_root / "configs" / "n5_r.json")
    copy_file(config_source / "n5_协议锁.json", output_root / "configs" / "n5_protocol_lock.json")
    copy_file(project_root / "scripts" / "n5_cloud_runner.py", output_root / "scripts" / "n5_cloud_runner.py")
    copy_file(
        project_root / "scripts" / "n5_evaluate_candidate.py",
        output_root / "scripts" / "n5_evaluate_candidate.py",
    )

    guide = """# N5 RTX 4090云端执行说明

本包只执行冻结的单seed五折pilot，不会自动补三seed，也不会训练最终1100模型。

## 1. 环境检查

```bash
nvidia-smi
python -c "import torch,ultralytics; print(torch.__version__, torch.cuda.is_available(), ultralytics.__version__)"
```

必须使用已验证能运行YOLO11的NVIDIA环境；本包不自动安装或升级torch、CUDA或Ultralytics。

## 2. 解压与验包

```bash
unzip n5_4090_bundle.zip
cd n5_4090_bundle
python scripts/n5_cloud_runner.py --bundle-root . --output-root /root/work/n5_runs/n5_0 --candidate N5.0 --stage verify
```

## 3. 固定执行顺序

先运行基线重放：

```bash
python scripts/n5_cloud_runner.py --bundle-root . --output-root /root/work/n5_runs/n5_0 --candidate N5.0 --stage all
```

只有`n5_0/evaluation/single_seed_evaluation.json`中的`decision`为`PASS_REPLAY`，才运行困难负样本：

```bash
python scripts/n5_cloud_runner.py --bundle-root . --output-root /root/work/n5_runs/n5_h --candidate N5.H --stage all
```

回收N5.H后再运行960高分辨率：

```bash
python scripts/n5_cloud_runner.py --bundle-root . --output-root /root/work/n5_runs/n5_r --candidate N5.R --stage all
```

## 4. 回收

每个候选单独压缩，避免结果混淆：

```bash
cd /root/work/n5_runs
zip -r n5_0_result.zip n5_0
zip -r n5_h_result.zip n5_h
zip -r n5_r_result.zip n5_r
sha256sum *_result.zip
```

任何阶段中断时保留输出目录；完成的fold会按权重和预测SHA复用。不完整fold不会被覆盖，应先回收检查后另行处理。
"""
    (output_root / "云端执行说明.md").write_text(guide, encoding="utf-8")

    files = []
    for path in sorted(output_root.rglob("*")):
        if path.is_file() and path.name != "bundle_manifest.json":
            files.append(
                {
                    "path": path.relative_to(output_root).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    payload = {
        "schema_version": 1,
        "bundle": "n5_4090_single_seed_pilots_20260827",
        "files": files,
        "file_count": len(files),
        "total_bytes_excluding_manifest": sum(int(row["bytes"]) for row in files),
        "candidate_order": ["N5.0", "N5.H", "N5.R"],
    }
    manifest_path = output_root / "bundle_manifest.json"
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def make_zip(bundle_root: Path, zip_path: Path) -> dict[str, object]:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        raise FileExistsError(f"refusing existing ZIP: {zip_path}")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(bundle_root.rglob("*")):
            if path.is_file():
                arcname = (Path(bundle_root.name) / path.relative_to(bundle_root)).as_posix()
                archive.write(path, arcname)
    return {"path": str(zip_path), "bytes": zip_path.stat().st_size, "sha256": sha256_file(zip_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--zip", type=Path, required=True)
    args = parser.parse_args()
    payload = build(project_root=args.project_root.resolve(), output_root=args.bundle_root.resolve())
    archive = make_zip(args.bundle_root.resolve(), args.zip.resolve())
    print(json.dumps({"bundle": payload, "zip": archive}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
