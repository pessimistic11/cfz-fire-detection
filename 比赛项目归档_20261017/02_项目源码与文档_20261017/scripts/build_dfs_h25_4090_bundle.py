"""Build a self-contained RTX 4090 bundle for the frozen DFS.H25 pilot."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = PROJECT_ROOT / "dist" / "n5_4090_20260827" / "n5_4090_bundle"
DEFAULT_H25 = PROJECT_ROOT / "data" / "dfs_reliability_20260829" / "h25"
DEFAULT_DFS_ROOT = PROJECT_ROOT / "data" / "dfs_reliability_20260829"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def tree_manifest(root: Path) -> list[dict[str, object]]:
    return [
        {
            "path": path.relative_to(root).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in sorted(root.rglob("*"), key=lambda item: item.as_posix().casefold())
        if path.is_file() and path.name != "bundle_manifest.json"
    ]


def build(base: Path, h25_root: Path, dfs_root: Path, output: Path) -> dict[str, object]:
    base = base.resolve()
    h25_root = h25_root.resolve()
    dfs_root = dfs_root.resolve()
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing non-empty bundle output: {output}")
    shutil.copytree(base, output)

    official = read_csv(h25_root / "fold_manifests" / "fold0_official_train.csv")
    official += read_csv(h25_root / "fold_manifests" / "fold0_official_val.csv")
    official_names = {row["file_name"] for row in official}
    dfs_rows = read_csv(dfs_root / "manifests" / "dfs_negative_train_allowlist.csv")
    dfs_names = {row["file_name"] for row in dfs_rows}
    if official_names & dfs_names:
        raise RuntimeError("official and DFS image names collide")

    image_dir = output / "dataset" / "images" / "all"
    label_dir = output / "dataset" / "labels" / "all"
    for row in dfs_rows:
        source = Path(row["image_path"])
        if sha256(source) != row["sha256"]:
            raise RuntimeError(f"DFS image changed after allowlist freeze: {source}")
        shutil.copy2(source, image_dir / row["file_name"])
        (label_dir / f"{Path(row['file_name']).stem}.txt").write_text("", encoding="utf-8")

    # The existing resumable N5 runner is used under the explicit CLI alias N5.H.
    # Its fold manifest contract is intentionally kept small and deterministic.
    fold_dir = output / "n5_data" / "fold_manifests"
    h25_dfs_fields = [
        "file_name", "label", "source_family", "repeat_count", "sha256",
        "dataset_source", "component_id", "negative_subtype",
    ]
    for fold in range(5):
        combined = read_csv(h25_root / "fold_manifests" / f"fold{fold}_combined_train.csv")
        rows = [
            {
                "file_name": row["file_name"],
                "label": row["label"],
                "source_family": row["source_family"],
                "repeat_count": 1,
                "sha256": row["sha256"],
                "dataset_source": row["dataset_source"],
                "component_id": row["component_id"],
                "negative_subtype": row["negative_subtype"],
            }
            for row in combined
        ]
        write_csv(fold_dir / f"fold{fold}_train_h.csv", h25_dfs_fields, rows)
        shutil.copy2(
            h25_root / "fold_manifests" / f"fold{fold}_official_val.csv",
            fold_dir / f"fold{fold}_val.csv",
        )

    config = json.loads(
        (PROJECT_ROOT / "configs" / "dfs_reliability_20260829" / "dfs_h25.json")
        .read_text(encoding="utf-8")
    )
    runner_config = {
        **config,
        "seeds": [config["seed"]],
        "candidate": "DFS.H25",
        "protocol": "dfs_h25_source_isolated_single_seed_oof_20260829",
    }
    (output / "configs" / "n5_h.json").write_text(
        json.dumps(runner_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output / "configs" / "dfs_h25.json").write_text(
        json.dumps(runner_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    evidence = output / "reference" / "dfs_h25"
    evidence.mkdir(parents=True, exist_ok=True)
    for source in (
        h25_root / "h25_local_preparation_audit.json",
        dfs_root / "semantic_release_summary.json",
        dfs_root / "manifests" / "dfs_negative_train_allowlist.csv",
        dfs_root / "manifests" / "dfs_negative_stress_allowlist.csv",
        PROJECT_ROOT / "configs" / "dfs_reliability_20260829" / "dfs_h25.json",
    ):
        shutil.copy2(source, evidence / source.name)

    guide = """# DFS.H25 RTX 4090 执行说明

本包执行冻结的 DFS.H25 单 seed（20260723）五折 OOF。命令行沿用 runner 的 `N5.H` 别名，但配置中的真实候选名是 `DFS.H25`。

## 验包与试运行

```bash
python scripts/n5_cloud_runner.py --bundle-root . --output-root /root/work/dfs_h25_runs --candidate N5.H --stage verify
python scripts/n5_cloud_runner.py --bundle-root . --output-root /root/work/dfs_h25_runs --candidate N5.H --stage all
```

runner 会按折断点复用完整结果；发现不完整目录时不要覆盖，另起 retry 目录。只运行这一项，不能自动补 seed 或运行 N5.R。

## 固定门槛

单 seed OOF 必须同时满足 F1≥0.884799、Recall≥0.940000、FP≤197、TP≥840 才有资格继续全量 seed23 与压力测试。压力集 `dfs_negative_stress_allowlist.csv` 未放入本包，不能在训练中读取。

## 回收

```bash
cd /root/work/dfs_h25_runs
zip -r dfs_h25_result.zip .
sha256sum dfs_h25_result.zip
```
"""
    (output / "DFS_H25_云端执行说明.md").write_text(guide, encoding="utf-8")

    files = tree_manifest(output)
    payload = {
        "schema_version": 1,
        "kind": "dfs_h25_4090_self_contained_bundle",
        "official_images": len(official_names),
        "dfs_train_images": len(dfs_rows),
        "total_image_members": len(official_names | dfs_names),
        "files": files,
        "file_count": len(files),
        "total_bytes_excluding_manifest": sum(int(row["bytes"]) for row in files),
        "official_manifest_sha256": sha256(
            output / "manifests" / "official1100_grouped_folds.csv"
        ),
        "dfs_train_allowlist_sha256": sha256(
            evidence / "dfs_negative_train_allowlist.csv"
        ),
        "dfs_stress_allowlist_sha256": sha256(
            evidence / "dfs_negative_stress_allowlist.csv"
        ),
        "pretrained_sha256": sha256(output / "yolo11n.pt"),
    }
    (output / "bundle_manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def make_zip(bundle: Path, target: Path) -> dict[str, object]:
    if target.exists():
        raise FileExistsError(f"refusing existing ZIP: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(bundle.rglob("*"), key=lambda item: item.as_posix().casefold()):
            if path.is_file():
                archive.write(path, (Path(bundle.name) / path.relative_to(bundle)).as_posix())
    return {"path": str(target), "bytes": target.stat().st_size, "sha256": sha256(target)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--h25-root", type=Path, default=DEFAULT_H25)
    parser.add_argument("--dfs-root", type=Path, default=DEFAULT_DFS_ROOT)
    parser.add_argument(
        "--output", type=Path,
        default=PROJECT_ROOT / "dist" / "dfs_h25_4090_20260829" / "dfs_h25_4090_bundle",
    )
    parser.add_argument(
        "--zip", dest="zip_path", type=Path,
        default=PROJECT_ROOT / "dist" / "dfs_h25_4090_20260829" / "dfs_h25_4090_bundle.zip",
    )
    args = parser.parse_args()
    payload = build(args.base, args.h25_root, args.dfs_root, args.output)
    archive = make_zip(args.output.resolve(), args.zip_path.resolve())
    print(json.dumps({"bundle": payload, "zip": archive}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
