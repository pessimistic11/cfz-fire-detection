"""Build leakage-audited B5 fire/interference crops from label-blind N3 OOF proposals."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from PIL import Image

from scripts.school_selection.core import Box, iou, nms
from scripts.school_selection.generate_b5_oof_proposals import PROJECT_ROOT, config_sha256, load_fold_rows


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "school_selection_20260826" / "b5_candidate_reviewer.json"


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def yolo_gt_boxes(path: Path, width: int, height: int) -> list[Box]:
    boxes: list[Box] = []
    if not path.is_file():
        return boxes
    for line in path.read_text(encoding="utf-8").splitlines():
        values = line.split()
        if len(values) < 5:
            raise ValueError(f"invalid YOLO label line in {path}: {line}")
        _, cx, cy, bw, bh = map(float, values[:5])
        boxes.append(Box(
            (cx - bw / 2) * width,
            (cy - bh / 2) * height,
            (cx + bw / 2) * width,
            (cy + bh / 2) * height,
            1.0,
            "ground_truth",
        ))
    return boxes


def proposal_boxes(record: dict, confidence_min: float, nms_iou: float, max_count: int) -> list[Box]:
    boxes = []
    for seed_boxes in record["global_boxes"]:
        for item in seed_boxes:
            if float(item["confidence"]) >= confidence_min:
                box = Box(*map(float, item["xyxy"]), float(item["confidence"]), item["source"])
                # Very low-confidence detector output can be clipped to a
                # zero-width/height border box. It carries no visual crop and
                # must not enter NMS or the reviewer dataset.
                if box.area > 0:
                    boxes.append(box)
    return nms(boxes, nms_iou)[:max_count]


def expand_box(box: Box, width: int, height: int, fraction: float) -> tuple[int, int, int, int]:
    extra_x = box.x2 - box.x1
    extra_y = box.y2 - box.y1
    x1 = max(0, int(box.x1 - extra_x * fraction / 2))
    y1 = max(0, int(box.y1 - extra_y * fraction / 2))
    x2 = min(width, int(box.x2 + extra_x * fraction / 2 + 0.999999))
    y2 = min(height, int(box.y2 + extra_y * fraction / 2 + 0.999999))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"degenerate crop box: {(x1, y1, x2, y2)}")
    return x1, y1, x2, y2


def select_examples(record: dict, gt: list[Box], policy: dict) -> list[tuple[int, str, Box, float | None]]:
    proposals = proposal_boxes(
        record,
        float(policy["proposal_confidence_min"]),
        float(policy["proposal_nms_iou"]),
        int(policy["max_proposals_per_image"]),
    )
    if not gt:
        return [(0, "oof_proposal_on_negative_image", box, None) for box in proposals]
    selected = [(1, "ground_truth", box, 1.0) for box in gt]
    threshold = float(policy["positive_match_iou_min"])
    for proposal in proposals:
        best_iou = max(iou(proposal, target) for target in gt)
        if best_iou >= threshold:
            selected.append((1, "matched_oof_proposal", proposal, best_iou))
    return selected


def audit_inputs(config: dict, rows: list[dict], records: list[dict]) -> dict[str, dict]:
    expected = int(config["expected_images"])
    if len(records) != expected:
        raise ValueError(f"formal B5 crop build requires {expected} proposal records, got {len(records)}")
    by_name = {record["file_name"]: record for record in records}
    if len(by_name) != expected:
        raise ValueError("proposal JSONL contains duplicate file_name values")
    digest = config_sha256(config)
    for row in rows:
        record = by_name.get(row["file_name"])
        if record is None:
            raise ValueError(f"proposal missing for {row['file_name']}")
        if int(record["fold"]) != int(row["fold"]):
            raise ValueError(f"fold mismatch for {row['file_name']}")
        if record.get("proposal_authority") != "N3_OOF_fold_models":
            raise ValueError(f"non-OOF proposal authority for {row['file_name']}")
        if not record.get("eligible_for_formal_oof", False):
            raise ValueError("smoke/partial proposals cannot enter formal B5 crop build")
        if record.get("b5_config_sha256") != digest:
            raise ValueError("B5 config changed after proposal generation")
        if record.get("original_sha256") != row["sha256"]:
            raise ValueError(f"image SHA mismatch for {row['file_name']}")
    return by_name


def build(config: dict, proposals_path: Path, output_dir: Path) -> tuple[list[dict], dict]:
    rows = load_fold_rows(PROJECT_ROOT / config["fold_manifest"], int(config["expected_images"]))
    records = read_jsonl(proposals_path)
    by_name = audit_inputs(config, rows, records)
    if json.loads((PROJECT_ROOT / config["near_duplicate_audit"]).read_text(encoding="utf-8")):
        raise ValueError("unresolved cross-family near duplicates must be grouped before B5")
    images_dir = PROJECT_ROOT / config["images_dir"]
    labels_dir = PROJECT_ROOT / config["labels_dir"]
    policy = config["crop_policy"]
    crop_dir = output_dir / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    for row in rows:
        image_path = images_dir / row["file_name"]
        if hashlib.sha256(image_path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"on-disk image SHA mismatch for {row['file_name']}")
        with Image.open(image_path) as opened:
            image = opened.convert("RGB")
            width, height = image.size
            gt = yolo_gt_boxes(labels_dir / f"{image_path.stem}.txt", width, height)
            if bool(gt) != bool(int(row["label"])):
                raise ValueError(f"image label/GT presence mismatch for {row['file_name']}")
            examples = select_examples(by_name[row["file_name"]], gt, policy)
            for index, (label, kind, box, match_iou) in enumerate(examples):
                crop_xyxy = expand_box(box, width, height, float(policy["context_expansion_fraction"]))
                crop_name = f"fold{row['fold']}_{image_path.stem}_{index:02d}_{label}.jpg"
                crop_path = crop_dir / crop_name
                image.crop(crop_xyxy).resize(
                    (int(policy["input_size"]), int(policy["input_size"])), Image.Resampling.BILINEAR
                ).save(crop_path, quality=int(policy["jpeg_quality"]))
                manifest.append({
                    "crop_file": str(crop_path.relative_to(output_dir)).replace("\\", "/"),
                    "file_name": row["file_name"],
                    "original_sha256": row["sha256"],
                    "source_family": row["source_family"],
                    "fold": int(row["fold"]),
                    "label": label,
                    "example_kind": kind,
                    "proposal_source": box.source,
                    "proposal_confidence": box.confidence,
                    "match_iou": match_iou,
                    "box_xyxy": [box.x1, box.y1, box.x2, box.y2],
                    "crop_xyxy": list(crop_xyxy),
                })
    manifest_path = output_dir / "crop_manifest.csv"
    fields = list(manifest[0]) if manifest else []
    with manifest_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest)
    summary = {
        "schema_version": 1,
        "protocol": config["protocol"],
        "config_sha256": config_sha256(config),
        "images": len(rows),
        "crops": len(manifest),
        "positive_crops": sum(item["label"] for item in manifest),
        "negative_crops": sum(1 - item["label"] for item in manifest),
        "fold_crop_counts": {str(fold): sum(item["fold"] == fold for item in manifest) for fold in range(5)},
        "manifest": str(manifest_path),
    }
    (output_dir / "build_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--proposals-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    _, summary = build(config, args.proposals_jsonl, args.output_dir)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
