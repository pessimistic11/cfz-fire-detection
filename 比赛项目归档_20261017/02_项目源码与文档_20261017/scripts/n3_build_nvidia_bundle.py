"""Build the self-contained N3 NVIDIA upload directory from official data."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_coco_labels(coco_path: Path) -> tuple[dict[str, tuple[int, int]], dict[str, list[list[float]]]]:
    coco = json.loads(coco_path.read_text(encoding="utf-8-sig"))
    image_by_id = {int(row["id"]): (str(row["file_name"]), int(row["width"]), int(row["height"])) for row in coco["images"]}
    sizes = {name: (width, height) for name, width, height in image_by_id.values()}
    boxes: dict[str, list[list[float]]] = defaultdict(list)
    for ann in coco["annotations"]:
        name, width, height = image_by_id[int(ann["image_id"])]
        x, y, box_width, box_height = (float(value) for value in ann["bbox"])
        if box_width <= 0 or box_height <= 0:
            raise ValueError(f"invalid bbox for {name}")
        center_x = (x + box_width / 2) / width
        center_y = (y + box_height / 2) / height
        normalized_width = box_width / width
        normalized_height = box_height / height
        values = [center_x, center_y, normalized_width, normalized_height]
        if any(value < 0 or value > 1 for value in values):
            raise ValueError(f"bbox outside normalized bounds for {name}: {values}")
        boxes[name].append(values)
    return sizes, boxes


def _write_label(path: Path, boxes: list[list[float]]) -> None:
    lines = ["0 " + " ".join(f"{value:.10f}" for value in box) for box in boxes]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _tree_manifest(root: Path) -> list[dict]:
    rows = []
    for path in sorted((item for item in root.rglob("*") if item.is_file()), key=lambda item: item.as_posix().casefold()):
        relative = path.relative_to(root).as_posix()
        rows.append({"path": relative, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    return rows


def build_bundle(
    images_dir: Path, coco_json: Path, fold_manifest: Path, fold_summary: Path,
    config: Path, pretrained: Path, output_dir: Path,
) -> dict:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refuse non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    image_out = output_dir / "dataset" / "images" / "all"
    label_out = output_dir / "dataset" / "labels" / "all"
    manifest_out = output_dir / "manifests"
    script_out = output_dir / "scripts"
    for directory in (image_out, label_out, manifest_out, script_out):
        directory.mkdir(parents=True, exist_ok=True)

    with fold_manifest.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    sizes, boxes = _load_coco_labels(coco_json)
    if {row["file_name"] for row in rows} != set(sizes):
        raise ValueError("fold manifest and COCO members differ")
    copied_bytes = 0
    for row in rows:
        name = row["file_name"]
        source = images_dir / name
        if sha256_file(source) != row["sha256"]:
            raise ValueError(f"source image changed after fold freeze: {name}")
        target = image_out / name
        shutil.copy2(source, target)
        copied_bytes += target.stat().st_size
        _write_label(label_out / f"{Path(name).stem}.txt", boxes.get(name, []))

    shutil.copy2(fold_manifest, manifest_out / fold_manifest.name)
    shutil.copy2(fold_summary, manifest_out / fold_summary.name)
    shutil.copy2(config, output_dir / "n3_config.json")
    shutil.copy2(pretrained, output_dir / "yolo11n.pt")
    for script in ("n3_cloud_runner.py", "n3_calibrate_oof.py", "n3_verify_bundle.py"):
        shutil.copy2(Path(__file__).with_name(script), script_out / script)
    (script_out / "__init__.py").write_text("", encoding="utf-8")
    readme = """# N3 英伟达云端运行包

本目录由本地冻结数据生成，不要修改其中图片、标签、折叠或配置。

在 RTX 4090 云主机解压/上传后，从本目录执行：

```bash
python scripts/n3_verify_bundle.py --bundle-root .
nohup python scripts/n3_cloud_runner.py --bundle-root . --output-root /root/work/n3_runs --stage all > /root/work/n3_runs.log 2>&1 &
```

`--stage all` 会断点复用已完成且哈希有效的运行，依次完成 5折×3seed OOF、冻结阈值、3seed全量1100训练。正式权重为每个全量运行恰好50 epoch后的 `last.pt`。最终全量训练不做训练集自评。
"""
    (output_dir / "明日云端执行说明.md").write_text(readme, encoding="utf-8")

    tree = _tree_manifest(output_dir)
    payload = {
        "schema_version": 1,
        "kind": "n3_nvidia_self_contained_bundle",
        "members": len(rows),
        "image_bytes": copied_bytes,
        "positive_images": sum(int(row["label"]) for row in rows),
        "negative_images": sum(1 - int(row["label"]) for row in rows),
        "fold_manifest_sha256": sha256_file(manifest_out / fold_manifest.name),
        "pretrained_sha256": sha256_file(output_dir / "yolo11n.pt"),
        "files": tree,
    }
    (output_dir / "bundle_manifest.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir", type=Path, default=Path("train/images"))
    parser.add_argument("--coco-json", type=Path, default=Path("train/train_coco.json"))
    parser.add_argument("--fold-manifest", type=Path, default=Path("data/n3_20260820/official1100_grouped_folds.csv"))
    parser.add_argument("--fold-summary", type=Path, default=Path("data/n3_20260820/fold_summary.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/n3_yolo_final_20260820.json"))
    parser.add_argument("--pretrained", type=Path, default=Path(r"C:\Users\34756\Desktop\yolo11n.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("dist/n3_nvidia_20260820"))
    args = parser.parse_args(argv)
    result = build_bundle(args.images_dir, args.coco_json, args.fold_manifest, args.fold_summary, args.config, args.pretrained, args.output_dir)
    print(json.dumps({key: result[key] for key in ("members", "image_bytes", "fold_manifest_sha256", "pretrained_sha256")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
