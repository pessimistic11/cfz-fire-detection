"""Build the N4 OOF error atlas and a non-destructive official label split."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image, ImageDraw, ImageFont, ImageOps


SEEDS = (20260721, 20260722, 20260723)
ERROR_FIELDS = (
    "row_id",
    "error_type",
    "file_name",
    "true_label",
    "pred",
    "fold",
    "source_family",
    "seed20260721",
    "seed20260722",
    "seed20260723",
    "seed_vote_count",
    "seed_disagreement",
    "ensemble_score",
    "threshold",
    "signed_margin",
    "absolute_margin",
    "width",
    "height",
    "bbox_count",
    "min_bbox_area_ratio",
    "max_bbox_area_ratio",
    "sha256",
    "source_path",
    "review_image",
    "semantic_category",
    "review_status",
    "reviewer",
    "notes",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: Sequence[dict[str, object]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def require_empty_output(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {path}")


def load_inputs(
    *,
    images_dir: Path,
    labels_path: Path,
    coco_path: Path,
    fold_manifest_path: Path,
    predictions_path: Path,
    calibration_path: Path,
    expected_members: int,
) -> tuple[
    dict[str, int],
    dict[str, object],
    dict[str, dict[str, str]],
    list[dict[str, str]],
    float,
]:
    labels_raw = json.loads(labels_path.read_text(encoding="utf-8-sig"))
    labels = {str(name): int(value) for name, value in labels_raw.items()}
    coco = json.loads(coco_path.read_text(encoding="utf-8-sig"))
    folds = read_csv(fold_manifest_path)
    predictions = read_csv(predictions_path)
    calibration = json.loads(calibration_path.read_text(encoding="utf-8-sig"))
    threshold = float(calibration["threshold"])

    fold_by_name = {row["file_name"]: row for row in folds}
    prediction_names = [row["file_name"] for row in predictions]
    if (
        len(labels) != expected_members
        or len(folds) != expected_members
        or len(predictions) != expected_members
    ):
        raise ValueError(
            f"expected {expected_members} labels/folds/predictions, got "
            f"{len(labels)}/{len(folds)}/{len(predictions)}"
        )
    if len(fold_by_name) != len(folds) or len(set(prediction_names)) != len(predictions):
        raise ValueError("duplicate file_name in fold manifest or predictions")
    expected = set(labels)
    if set(fold_by_name) != expected or set(prediction_names) != expected:
        raise ValueError("labels, fold manifest, and predictions do not have identical members")

    coco_names = [str(row["file_name"]) for row in coco["images"]]
    if len(coco_names) != expected_members or set(coco_names) != expected:
        raise ValueError("COCO image members do not match the official 1100 labels")

    disk_names = {path.name for path in images_dir.iterdir() if path.is_file()}
    if disk_names != expected:
        missing = sorted(expected - disk_names)
        extra = sorted(disk_names - expected)
        raise ValueError(f"image directory member mismatch; missing={missing[:5]} extra={extra[:5]}")

    for row in folds:
        name = row["file_name"]
        if int(row["label"]) != labels[name]:
            raise ValueError(f"label disagreement for {name}")
        actual_sha = sha256_file(images_dir / name)
        if actual_sha != row["sha256"]:
            raise ValueError(f"SHA-256 disagreement for {name}")

    for row in predictions:
        name = row["file_name"]
        if int(row["true_label"]) != labels[name]:
            raise ValueError(f"prediction true_label disagreement for {name}")
        expected_pred = int(float(row["ensemble_score"]) >= threshold)
        if int(row["pred"]) != expected_pred:
            raise ValueError(f"prediction threshold disagreement for {name}")
        if int(row["fold"]) != int(fold_by_name[name]["fold"]):
            raise ValueError(f"prediction fold disagreement for {name}")

    return labels, coco, fold_by_name, predictions, threshold


def coco_indexes(
    coco: dict[str, object],
) -> tuple[dict[str, dict[str, object]], dict[int, list[dict[str, object]]]]:
    images_by_name = {str(row["file_name"]): row for row in coco["images"]}  # type: ignore[index]
    annotations_by_image: dict[int, list[dict[str, object]]] = defaultdict(list)
    for annotation in coco["annotations"]:  # type: ignore[index]
        annotations_by_image[int(annotation["image_id"])].append(annotation)
    return images_by_name, annotations_by_image


def bbox_stats(
    image_row: dict[str, object], annotations: Sequence[dict[str, object]]
) -> tuple[int, str, str]:
    image_area = float(image_row["width"]) * float(image_row["height"])
    ratios = []
    for annotation in annotations:
        bbox = annotation["bbox"]
        ratios.append(float(bbox[2]) * float(bbox[3]) / image_area)
    if not ratios:
        return 0, "", ""
    return len(ratios), f"{min(ratios):.12g}", f"{max(ratios):.12g}"


def build_error_rows(
    *,
    predictions: Sequence[dict[str, str]],
    threshold: float,
    images_dir: Path,
    images_by_name: dict[str, dict[str, object]],
    annotations_by_image: dict[int, list[dict[str, object]]],
    error_output: Path,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    counters = Counter()
    for prediction in predictions:
        truth = int(prediction["true_label"])
        pred = int(prediction["pred"])
        if truth == pred:
            continue
        error_type = "FP" if truth == 0 else "FN"
        counters[error_type] += 1
        name = prediction["file_name"]
        image_row = images_by_name[name]
        image_id = int(image_row["id"])
        annotations = annotations_by_image.get(image_id, [])
        bbox_count, min_area, max_area = bbox_stats(image_row, annotations)
        score = float(prediction["ensemble_score"])
        votes = sum(float(prediction[f"seed{seed}"]) >= threshold for seed in SEEDS)
        target_dir = error_output / "错误图片" / ("FP_误报" if error_type == "FP" else "FN_漏报")
        target_dir.mkdir(parents=True, exist_ok=True)
        source = images_dir / name
        target = target_dir / name
        shutil.copy2(source, target)
        rows.append(
            {
                "row_id": f"{error_type}-{counters[error_type]:03d}",
                "error_type": error_type,
                "file_name": name,
                "true_label": truth,
                "pred": pred,
                "fold": int(prediction["fold"]),
                "source_family": prediction["source_family"],
                **{f"seed{seed}": prediction[f"seed{seed}"] for seed in SEEDS},
                "seed_vote_count": votes,
                "seed_disagreement": int(votes not in {0, 3}),
                "ensemble_score": f"{score:.12g}",
                "threshold": f"{threshold:.12g}",
                "signed_margin": f"{score - threshold:.12g}",
                "absolute_margin": f"{abs(score - threshold):.12g}",
                "width": int(image_row["width"]),
                "height": int(image_row["height"]),
                "bbox_count": bbox_count,
                "min_bbox_area_ratio": min_area,
                "max_bbox_area_ratio": max_area,
                "sha256": sha256_file(source),
                "source_path": source.as_posix(),
                "review_image": target.relative_to(error_output).as_posix(),
                "semantic_category": "",
                "review_status": "待人工审核",
                "reviewer": "",
                "notes": "",
            }
        )
    return sorted(rows, key=lambda row: (str(row["error_type"]), int(row["fold"]), str(row["file_name"])))


def _draw_ground_truth(
    image: Image.Image,
    annotations: Sequence[dict[str, object]],
) -> None:
    draw = ImageDraw.Draw(image)
    width = max(2, image.width // 240)
    for annotation in annotations:
        x, y, w, h = (float(value) for value in annotation["bbox"])
        draw.rectangle((x, y, x + w, y + h), outline="#ff2020", width=width)


def render_contact_sheets(
    *,
    rows: Sequence[dict[str, object]],
    images_dir: Path,
    images_by_name: dict[str, dict[str, object]],
    annotations_by_image: dict[int, list[dict[str, object]]],
    output_dir: Path,
    columns: int = 4,
    rows_per_page: int = 5,
    thumb_size: int = 300,
) -> list[dict[str, object]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    caption_height = 58
    page_size = columns * rows_per_page
    index: list[dict[str, object]] = []
    by_type: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_type[str(row["error_type"])].append(row)

    for error_type in ("FP", "FN"):
        candidates = by_type[error_type]
        for page_number in range(math.ceil(len(candidates) / page_size)):
            batch = candidates[page_number * page_size : (page_number + 1) * page_size]
            canvas = Image.new(
                "RGB",
                (columns * thumb_size, rows_per_page * (thumb_size + caption_height)),
                "#d8d8d8",
            )
            draw = ImageDraw.Draw(canvas)
            for position, row in enumerate(batch):
                name = str(row["file_name"])
                with Image.open(images_dir / name) as opened:
                    source = opened.convert("RGB")
                image_row = images_by_name[name]
                _draw_ground_truth(
                    source, annotations_by_image.get(int(image_row["id"]), [])
                )
                thumb = ImageOps.contain(
                    source, (thumb_size, thumb_size), Image.Resampling.LANCZOS
                )
                x = (position % columns) * thumb_size
                y = (position // columns) * (thumb_size + caption_height)
                canvas.paste(
                    thumb,
                    (x + (thumb_size - thumb.width) // 2, y + (thumb_size - thumb.height) // 2),
                )
                caption = (
                    f"{row['row_id']} fold={row['fold']} votes={row['seed_vote_count']}/3\n"
                    f"score={float(row['ensemble_score']):.4f} margin={float(row['signed_margin']):+.4f}\n"
                    f"{name[:47]}"
                )
                draw.rectangle(
                    (x, y + thumb_size, x + thumb_size - 1, y + thumb_size + caption_height - 1),
                    fill="white",
                )
                draw.text((x + 4, y + thumb_size + 3), caption, fill="black", font=font)
                index.append(
                    {
                        "row_id": row["row_id"],
                        "error_type": error_type,
                        "file_name": name,
                        "sheet": f"{error_type}_{page_number + 1:03d}.jpg",
                        "cell": position + 1,
                    }
                )
            canvas.save(output_dir / f"{error_type}_{page_number + 1:03d}.jpg", quality=92)
    return index


def subset_coco(
    coco: dict[str, object], names: set[str]
) -> dict[str, object]:
    images = [row for row in coco["images"] if str(row["file_name"]) in names]  # type: ignore[index]
    image_ids = {int(row["id"]) for row in images}
    annotations = [
        row for row in coco["annotations"] if int(row["image_id"]) in image_ids  # type: ignore[index]
    ]
    result = {key: value for key, value in coco.items() if key not in {"images", "annotations"}}
    result["images"] = images
    result["annotations"] = annotations
    return result


def build_label_split(
    *,
    labels: dict[str, int],
    coco: dict[str, object],
    fold_by_name: dict[str, dict[str, str]],
    images_dir: Path,
    split_output: Path,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for name in sorted(labels):
        label = labels[name]
        class_name = "有火" if label == 1 else "无火"
        target_dir = split_output / class_name / "images"
        target_dir.mkdir(parents=True, exist_ok=True)
        source = images_dir / name
        target = target_dir / name
        shutil.copy2(source, target)
        rows.append(
            {
                "file_name": name,
                "label": label,
                "class_name": class_name,
                "fold": int(fold_by_name[name]["fold"]),
                "source_family": fold_by_name[name]["source_family"],
                "width": int(fold_by_name[name]["width"]),
                "height": int(fold_by_name[name]["height"]),
                "bytes": int(fold_by_name[name]["bytes"]),
                "sha256": fold_by_name[name]["sha256"],
                "source_path": source.as_posix(),
                "derived_path": target.relative_to(split_output).as_posix(),
            }
        )

    for label, class_name in ((1, "有火"), (0, "无火")):
        names = {name for name, value in labels.items() if value == label}
        subset = subset_coco(coco, names)
        (split_output / class_name / "coco_annotations.json").write_text(
            json.dumps(subset, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return rows


def count_by(rows: Iterable[dict[str, object]], field: str) -> dict[str, int]:
    return dict(sorted(Counter(str(row[field]) for row in rows).items()))


def build_outputs(args: argparse.Namespace) -> dict[str, object]:
    require_empty_output(args.error_output)
    require_empty_output(args.split_output)
    labels, coco, fold_by_name, predictions, threshold = load_inputs(
        images_dir=args.images_dir,
        labels_path=args.labels,
        coco_path=args.coco,
        fold_manifest_path=args.fold_manifest,
        predictions_path=args.predictions,
        calibration_path=args.calibration,
        expected_members=args.expected_members,
    )
    images_by_name, annotations_by_image = coco_indexes(coco)

    args.error_output.mkdir(parents=True, exist_ok=True)
    args.split_output.mkdir(parents=True, exist_ok=True)
    error_rows = build_error_rows(
        predictions=predictions,
        threshold=threshold,
        images_dir=args.images_dir,
        images_by_name=images_by_name,
        annotations_by_image=annotations_by_image,
        error_output=args.error_output,
    )
    error_counts = Counter(str(row["error_type"]) for row in error_rows)
    if error_counts != Counter({"FP": args.expected_fp, "FN": args.expected_fn}):
        raise ValueError(
            f"error counts disagree: got {dict(error_counts)}, "
            f"expected FP={args.expected_fp} FN={args.expected_fn}"
        )
    objective_error_stats: dict[str, object] = {}
    for error_type in ("FP", "FN"):
        members = [row for row in error_rows if row["error_type"] == error_type]
        margins = [float(row["absolute_margin"]) for row in members]
        stats: dict[str, object] = {
            "members": len(members),
            "by_fold": count_by(members, "fold"),
            "seed_disagreement": sum(int(row["seed_disagreement"]) for row in members),
            "within_threshold_0.001": sum(value <= 0.001 for value in margins),
            "within_threshold_0.005": sum(value <= 0.005 for value in margins),
            "within_threshold_0.01": sum(value <= 0.01 for value in margins),
        }
        if error_type == "FN":
            areas = [
                float(row["max_bbox_area_ratio"])
                for row in members
                if row["max_bbox_area_ratio"] != ""
            ]
            stats.update(
                {
                    "max_bbox_area_median": statistics.median(areas),
                    "max_bbox_area_le_0.001": sum(value <= 0.001 for value in areas),
                    "max_bbox_area_le_0.0025": sum(value <= 0.0025 for value in areas),
                    "multiple_ground_truth_boxes": sum(
                        int(row["bbox_count"]) > 1 for row in members
                    ),
                }
            )
        objective_error_stats[error_type] = stats

    write_csv(args.error_output / "错误图谱.csv", error_rows, ERROR_FIELDS)
    review_index = render_contact_sheets(
        rows=error_rows,
        images_dir=args.images_dir,
        images_by_name=images_by_name,
        annotations_by_image=annotations_by_image,
        output_dir=args.error_output / "联系表",
    )
    write_csv(
        args.error_output / "联系表" / "联系表索引.csv",
        review_index,
        ("row_id", "error_type", "file_name", "sheet", "cell"),
    )

    error_summary = {
        "schema_version": 1,
        "kind": "n4_oof_error_atlas",
        "threshold": threshold,
        "members": len(error_rows),
        "fp": error_counts["FP"],
        "fn": error_counts["FN"],
        "by_fold": count_by(error_rows, "fold"),
        "by_source_family": count_by(error_rows, "source_family"),
        "seed_disagreement": sum(int(row["seed_disagreement"]) for row in error_rows),
        "review_status": count_by(error_rows, "review_status"),
        "objective_error_stats": objective_error_stats,
        "contact_sheet_members": count_by(review_index, "error_type"),
        "contact_sheet_pages": {
            error_type: len(
                {str(row["sheet"]) for row in review_index if row["error_type"] == error_type}
            )
            for error_type in ("FP", "FN")
        },
        "source_files": {
            "predictions": args.predictions.as_posix(),
            "predictions_sha256": sha256_file(args.predictions),
            "fold_manifest": args.fold_manifest.as_posix(),
            "fold_manifest_sha256": sha256_file(args.fold_manifest),
            "calibration": args.calibration.as_posix(),
            "calibration_sha256": sha256_file(args.calibration),
        },
    }
    (args.error_output / "错误图谱摘要.json").write_text(
        json.dumps(error_summary, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (args.error_output / "审核说明.md").write_text(
        "# N4 OOF错误图谱审核说明\n\n"
        "- `FP_误报`：真实无火、模型报火。\n"
        "- `FN_漏报`：真实有火、模型报无火。\n"
        "- 联系表中的红框为官方COCO火焰真值框；FP按定义没有真值框。\n"
        "- `错误图谱.csv`已按错误类型、fold和文件名排序。\n"
        "- 审核时填写`semantic_category`、`review_status`、`reviewer`和`notes`，不要改动预测字段。\n"
        "- 建议FP类别：灯光/车灯、夕阳/强光、红色物体、烟雾/蒸汽、反射、焊接/火花、压缩/曝光、其他。\n"
        "- 建议FN类别：极小火焰、遮挡、远景、低照度、过曝、非典型颜色、标注疑问、其他。\n",
        encoding="utf-8",
    )

    split_rows = build_label_split(
        labels=labels,
        coco=coco,
        fold_by_name=fold_by_name,
        images_dir=args.images_dir,
        split_output=args.split_output,
    )
    split_fields = (
        "file_name", "label", "class_name", "fold", "source_family", "width", "height",
        "bytes", "sha256", "source_path", "derived_path",
    )
    write_csv(args.split_output / "官方1100分类清单.csv", split_rows, split_fields)
    split_counts = Counter(str(row["class_name"]) for row in split_rows)
    if split_counts != Counter({"有火": args.expected_fire, "无火": args.expected_no_fire}):
        raise ValueError(f"label split counts disagree: {dict(split_counts)}")
    split_summary = {
        "schema_version": 1,
        "kind": "official1100_image_label_split",
        "members": len(split_rows),
        "fire": split_counts["有火"],
        "no_fire": split_counts["无火"],
        "materialization": "independent_copy",
        "source_images": args.images_dir.as_posix(),
        "source_labels": args.labels.as_posix(),
        "source_labels_sha256": sha256_file(args.labels),
        "source_coco": args.coco.as_posix(),
        "source_coco_sha256": sha256_file(args.coco),
        "manifest": "官方1100分类清单.csv",
    }
    (args.split_output / "分类摘要.json").write_text(
        json.dumps(split_summary, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (args.split_output / "说明.md").write_text(
        "# 官方1100张按图像级标签分组\n\n"
        "- `有火/images`：864张，图像级标签为1。\n"
        "- `无火/images`：236张，图像级标签为0。\n"
        "- 两个目录均为官方原图的独立副本，原始`train/images`未改动。\n"
        "- 每组的`coco_annotations.json`保留该组图片和对应官方bbox标注。\n"
        "- `官方1100分类清单.csv`记录来源族、fold、尺寸、字节数和SHA-256。\n"
        "- 本目录用于审核和分析，不改变N3冻结训练成员或官方标签。\n",
        encoding="utf-8",
    )
    return {"error_atlas": error_summary, "label_split": split_summary}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir", type=Path, default=Path("train/images"))
    parser.add_argument("--labels", type=Path, default=Path("train/train_image.json"))
    parser.add_argument("--coco", type=Path, default=Path("train/train_coco.json"))
    parser.add_argument(
        "--fold-manifest",
        type=Path,
        default=Path("data/n3_20260820/official1100_grouped_folds.csv"),
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path(
            "runs/n3_20260820/recovered/extracted/n3_runs_20260820/"
            "calibration/pooled_oof_predictions.csv"
        ),
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path(
            "runs/n3_20260820/recovered/extracted/n3_runs_20260820/"
            "calibration/frozen_calibration.json"
        ),
    )
    parser.add_argument(
        "--error-output", type=Path, default=Path("data/review/N4错误图谱_20260820")
    )
    parser.add_argument(
        "--split-output", type=Path, default=Path("data/derived/官方1100按标签分组_20260820")
    )
    parser.add_argument("--expected-fp", type=int, default=158)
    parser.add_argument("--expected-fn", type=int, default=46)
    parser.add_argument("--expected-members", type=int, default=1100)
    parser.add_argument("--expected-fire", type=int, default=864)
    parser.add_argument("--expected-no-fire", type=int, default=236)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    result = build_outputs(parse_args(argv))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
