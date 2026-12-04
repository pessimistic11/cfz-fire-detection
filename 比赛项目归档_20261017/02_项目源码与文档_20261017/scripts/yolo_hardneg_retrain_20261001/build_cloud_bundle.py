"""Build the self-contained cloud bundle for the YOLO hard-negative round
(revision 2).  Reads only verified assets; refuses to touch an existing
output directory.  Produces the bundle directory, its manifest, a tar.gz
and the SHA256 of the tarball.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path

from . import protocol as P

CLOUD_TEMPLATE = Path(__file__).with_name("_cloud_protocol_template.py")
BUNDLE_SCRIPTS = ("__init__.py", "splits.py", "worker.py", "runner.py", "acceptance.py")
GUIDE = """# 云端执行说明（YOLO 难负加权重训 · 修订2）

自包含包：数据集（1100原图+标签+158副本）、manifests、n3_config.json、yolo11n.pt、参数化脚本。
路径经环境变量解析，默认即本包所在目录。禁止修改包内任何文件。

## 0. 环境要求

- 单卡 NVIDIA RTX4090（24GB）级，Ubuntu 22.04，磁盘 ≥30GB，不改系统驱动。
- Python ≥3.11（优先 3.13.x；本机已验证的 3.11.13 补发包可用）。
- 安装后版本横幅必须是 `Ultralytics 8.4.78` + `torch 2.13.0+cu130`（与 N3 一致）。

## 1. 安装

```bash
python3.13 -m venv /root/work/hn_venv
source /root/work/hn_venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cu130 torch==2.13.0+cu130 torchvision==0.28.0+cu130
pip install ultralytics==8.4.78
pip check && pip freeze > /root/work/environment_freeze.txt
python -c "import ultralytics,torch; print(ultralytics.__version__, torch.__version__, torch.cuda.is_available())"
```

## 2. 校验与准备

```bash
cd /root/work/yolo_hn_cloud_20261001
export YOLO_HN_RUN_ROOT=/root/work/hn_runs
python -m scripts.yolo_hardneg_retrain_20261001.runner --stage prepare
```

## 3. 控制门（失败即停）

```bash
python -m scripts.yolo_hardneg_retrain_20261001.runner --stage control
```

通过标准已冻结：486图 Spearman≥0.97、Pearson≥0.97、冻结阈值二值一致率≥98%。失败则停止并回收现场。

## 4. 候选 15 次训练（断点复用）

```bash
nohup python -m scripts.yolo_hardneg_retrain_20261001.runner --stage oof > /root/work/hn_oof.log 2>&1 &
```

## 5. 回收

```bash
cd /root/work && tar -czf hn_recovered.tar.gz hn_runs/predictions hn_runs/control hn_runs/candidate hn_runs/runtime_splits hn_runs/run_manifest.json hn_runs/environment.json hn_runs/seals hn_runs/control_equivalence.json hn_oof.log environment_freeze.txt
sha256sum hn_recovered.tar.gz
```

回收包交回本地后由本地 evaluate/acceptance 出裁决；若 PROMOTE_FINAL，在本包目录继续 `--stage final`（3 seed 全量）后二次回收。
"""

REQUIREMENTS = """# 固定版本（修订2）：与 N3 云端环境一致
# torch/torchvision 从 pytorch 官方 cu130 index 安装
--extra-index-url https://download.pytorch.org/whl/cu130
torch==2.13.0+cu130
torchvision==0.28.0+cu130
ultralytics==8.4.78
"""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tree(root: Path) -> list[dict]:
    rows = []
    for path in sorted((item for item in root.rglob("*") if item.is_file()), key=lambda item: item.as_posix().casefold()):
        rows.append({"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": _sha256(path)})
    return rows


def build(output_dir: Path, tarball: bool) -> dict:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refuse non-empty output directory: {output_dir}")
    dataset_src = P.RUN_ROOT / "dataset"
    for sub in ("images/all", "labels/all", "images/hn", "labels/hn"):
        if not (dataset_src / sub).is_dir():
            raise ValueError(f"missing verified dataset subdirectory: {sub}")
    n_images = len(list((dataset_src / "images" / "all").glob("*")))
    n_hn = len(list((dataset_src / "images" / "hn").glob("*")))
    if n_images != 1100 or n_hn != P.HARD_NEG_EXPECTED:
        raise ValueError(f"dataset counts wrong: images={n_images}, hn={n_hn}")

    (output_dir / "dataset").mkdir(parents=True)
    shutil.copytree(dataset_src, output_dir / "dataset", dirs_exist_ok=True)
    manifest_dir = output_dir / "manifests" / "archived"
    manifest_dir.mkdir(parents=True)
    shutil.copy2(P.FOLDS_CSV, manifest_dir.parent / "official1100_grouped_folds.csv")
    shutil.copy2(P.AUTH_OOF_CSV, manifest_dir.parent / "pooled_oof_predictions.csv")
    shutil.copy2(P.N3_OOF_PREDICTIONS / f"fold{P.CONTROL['fold']}_seed{P.CONTROL['seed']}.csv",
                 manifest_dir / f"fold{P.CONTROL['fold']}_seed{P.CONTROL['seed']}.csv")
    shutil.copy2(P.BUNDLE_CONFIG, output_dir / "n3_config.json")
    shutil.copy2(P.PRETRAINED, output_dir / "yolo11n.pt")
    if _sha256(output_dir / "yolo11n.pt") != P.PRETRAINED_SHA256:
        raise ValueError("pretrained sha mismatch in bundle")

    scripts_dir = output_dir / "scripts"
    scripts_dir.mkdir()
    (scripts_dir / "__init__.py").write_text("", encoding="utf-8")
    shutil.copy2(Path(__file__).resolve().parents[1] / "n3_calibrate_oof.py", scripts_dir / "n3_calibrate_oof.py")
    pkg_dir = scripts_dir / "yolo_hardneg_retrain_20261001"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text(
        (Path(__file__).with_name("__init__.py")).read_text(encoding="utf-8"), encoding="utf-8")
    for name in BUNDLE_SCRIPTS:
        shutil.copy2(Path(__file__).with_name(name), pkg_dir / name)
    shutil.copy2(CLOUD_TEMPLATE, pkg_dir / "protocol.py")

    (output_dir / "requirements_cloud.txt").write_text(REQUIREMENTS, encoding="utf-8")
    (output_dir / "云端执行说明.md").write_text(GUIDE, encoding="utf-8")

    files = _tree(output_dir)
    payload = {
        "schema_version": 1,
        "kind": "yolo_hn_cloud_bundle",
        "revision": 2,
        "members": 1100,
        "hard_negative_copies": n_hn,
        "pretrained_sha256": P.PRETRAINED_SHA256,
        "folds_csv_sha256": _sha256(P.FOLDS_CSV),
        "authoritative_oof_sha256": _sha256(P.AUTH_OOF_CSV),
        "archived_control_prediction_sha256": _sha256(manifest_dir / f"fold{P.CONTROL['fold']}_seed{P.CONTROL['seed']}.csv"),
        "files": files,
    }
    (output_dir / "bundle_manifest.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    tar_path = None
    tar_sha = None
    if tarball:
        tar_path = output_dir.with_suffix(".tar.gz")
        if tar_path.exists():
            raise FileExistsError(f"refuse overwrite: {tar_path}")
        with tarfile.open(tar_path, "w:gz") as handle:
            handle.add(output_dir, arcname=output_dir.name)
        tar_sha = _sha256(tar_path)

    return {
        "output_dir": str(output_dir),
        "files": len(files) + 1,
        "images": n_images,
        "hn_copies": n_hn,
        "tarball": str(tar_path) if tar_path else None,
        "tarball_sha256": tar_sha,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("F:/AI/fire_project/dist/yolo_hn_cloud_20261001"))
    parser.add_argument("--no-tar", action="store_true")
    args = parser.parse_args(argv)
    result = build(args.output_dir, tarball=not args.no_tar)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
