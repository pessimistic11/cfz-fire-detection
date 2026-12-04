"""YOLO proposal generation and gated VLM-verifier aggregation.

The heavy stages are deliberately separated:

1. ``propose`` runs a low-threshold YOLO detector and writes contextual crops.
2. ``qwen2vl_verify_crops.py`` scores those crops on a GPU machine.
3. ``aggregate`` combines image-level YOLO scores and crop-level VLM votes.

This separation keeps every intermediate artifact inspectable and allows VLM
verification to run locally or on the cloud without rerunning YOLO.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from PIL import Image
import yaml


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def expand_box(
    box: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
    scale: float,
    min_side: int = 96,
) -> tuple[int, int, int, int]:
    """Expand a detection to a square context crop and clamp it to the image."""
    x1, y1, x2, y2 = box
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1, float(min_side)) * scale
    left = max(0, int(round(center_x - side / 2)))
    top = max(0, int(round(center_y - side / 2)))
    right = min(image_width, int(round(center_x + side / 2)))
    bottom = min(image_height, int(round(center_y + side / 2)))
    if right <= left:
        right = min(image_width, left + 1)
    if bottom <= top:
        bottom = min(image_height, top + 1)
    return left, top, right, bottom


def read_input_images(
    images_dir: Path | None,
    input_csv: Path | None,
    categories: set[str] | None = None,
    limit: int = 0,
) -> list[dict[str, str]]:
    categories = categories or set()
    records: list[dict[str, str]] = []
    if input_csv:
        with input_csv.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                category = row.get("category", "")
                if categories and category not in categories:
                    continue
                raw_path = row.get("source_path") or row.get("image_path")
                if not raw_path:
                    continue
                path = Path(raw_path)
                records.append({
                    "file_name": row.get("file_name") or path.name,
                    "source_path": str(path),
                    "category": category,
                })
    elif images_dir:
        records = [
            {"file_name": path.name, "source_path": str(path), "category": ""}
            for path in sorted(images_dir.iterdir())
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ]
    else:
        raise ValueError("Exactly one of images_dir or input_csv is required")
    return records[:limit] if limit else records


def _crop_id(source_path: Path, proposal_rank: int, scale: float) -> str:
    path_tag = hashlib.sha1(str(source_path).encode("utf-8")).hexdigest()[:8]
    scale_tag = str(scale).replace(".", "p")
    return f"{source_path.stem}__{path_tag}__p{proposal_rank:02d}__s{scale_tag}.jpg"


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_proposals(
    model_path: Path,
    inputs: list[dict[str, str]],
    output_dir: Path,
    proposal_threshold: float,
    context_scales: list[float],
    max_proposals: int,
    imgsz: int,
    device: str,
    min_crop_side: int,
) -> dict[str, Any]:
    from ultralytics import YOLO

    started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = output_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(model_path))
    image_rows: list[dict[str, Any]] = []
    crop_rows: list[dict[str, Any]] = []

    for index, record in enumerate(inputs, start=1):
        image_path = Path(record["source_path"])
        if not image_path.exists():
            raise FileNotFoundError(image_path)
        result = model.predict(
            source=str(image_path), imgsz=imgsz, conf=proposal_threshold,
            device=device, classes=[0], verbose=False,
        )[0]
        detections: list[tuple[float, tuple[float, float, float, float]]] = []
        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes.xyxy.detach().cpu().tolist()
            confidences = result.boxes.conf.detach().cpu().tolist()
            detections = sorted(
                ((float(conf), tuple(float(value) for value in box))
                 for conf, box in zip(confidences, boxes)),
                key=lambda item: item[0],
                reverse=True,
            )[:max_proposals]
        base_score = detections[0][0] if detections else 0.0
        image_rows.append({
            "file_name": record["file_name"],
            "source_path": str(image_path),
            "category": record.get("category", ""),
            "base_score": round(base_score, 8),
            "proposal_count": len(detections),
        })

        if not detections:
            continue
        with Image.open(image_path) as source:
            source = source.convert("RGB")
            width, height = source.size
            seen_crops = set()
            for proposal_rank, (confidence, box) in enumerate(detections, start=1):
                for scale in context_scales:
                    crop_box = expand_box(box, width, height, scale, min_crop_side)
                    if crop_box in seen_crops:
                        continue
                    seen_crops.add(crop_box)
                    crop_name = _crop_id(image_path, proposal_rank, scale)
                    crop_path = crops_dir / crop_name
                    source.crop(crop_box).save(crop_path, quality=92)
                    crop_rows.append({
                        "crop_name": crop_name,
                        "crop_path": str(crop_path.resolve()),
                        "file_name": record["file_name"],
                        "source_path": str(image_path),
                        "category": record.get("category", ""),
                        "base_score": round(base_score, 8),
                        "proposal_rank": proposal_rank,
                        "proposal_conf": round(confidence, 8),
                        "context_scale": scale,
                        "det_x1": round(box[0], 2),
                        "det_y1": round(box[1], 2),
                        "det_x2": round(box[2], 2),
                        "det_y2": round(box[3], 2),
                        "crop_x1": crop_box[0],
                        "crop_y1": crop_box[1],
                        "crop_x2": crop_box[2],
                        "crop_y2": crop_box[3],
                    })
        if index % 25 == 0:
            print(f"proposed {index}/{len(inputs)} images")

    image_fields = ["file_name", "source_path", "category", "base_score", "proposal_count"]
    crop_fields = [
        "crop_name", "crop_path", "file_name", "source_path", "category",
        "base_score", "proposal_rank", "proposal_conf", "context_scale",
        "det_x1", "det_y1", "det_x2", "det_y2",
        "crop_x1", "crop_y1", "crop_x2", "crop_y2",
    ]
    _write_csv(output_dir / "image_scores.csv", image_rows, image_fields)
    _write_csv(output_dir / "crop_manifest.csv", crop_rows, crop_fields)
    summary = {
        "images": len(image_rows),
        "images_with_proposals": sum(row["proposal_count"] > 0 for row in image_rows),
        "crops": len(crop_rows),
        "proposal_threshold": proposal_threshold,
        "context_scales": context_scales,
        "max_proposals": max_proposals,
        "model": str(model_path),
        "elapsed_seconds": time.perf_counter() - started,
    }
    summary["images_per_second"] = (
        len(image_rows) / summary["elapsed_seconds"]
        if summary["elapsed_seconds"] else None
    )
    (output_dir / "proposal_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def gated_decision(
    base_score: float,
    crop_votes: list[int],
    proposal_threshold: float,
    direct_accept_threshold: float,
) -> tuple[int, str]:
    if base_score >= direct_accept_threshold:
        return 1, "yolo_direct_accept"
    if base_score < proposal_threshold:
        return 0, "yolo_reject"
    if any(crop_votes):
        return 1, "vlm_crop_accept"
    return 0, "vlm_crop_reject"


def compute_metrics(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    for row in rows:
        truth, pred = int(row["true_label"]), int(row["final_pred"])
        if truth == 1 and pred == 1:
            tp += 1
        elif truth == 0 and pred == 1:
            fp += 1
        elif truth == 1 and pred == 0:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": round(precision, 6), "recall": round(recall, 6),
        "f1": round(f1, 6), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def load_label_map(path: Path | None) -> dict[str, int]:
    if not path:
        return {}
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            return {
                str(row["file_name"]): int(row["label"])
                for row in csv.DictReader(handle)
                if row.get("file_name") and row.get("label") not in (None, "")
            }
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return {str(row["file_name"]): int(row["label"]) for row in raw}
    return {str(name): int(label) for name, label in raw.items()}


def run_aggregation(
    image_scores_path: Path,
    crop_manifest_path: Path,
    crop_predictions_path: Path,
    output_dir: Path,
    proposal_threshold: float,
    direct_accept_threshold: float,
    labels_json: Path | None = None,
) -> dict[str, Any]:
    with image_scores_path.open(encoding="utf-8-sig", newline="") as handle:
        image_rows = list(csv.DictReader(handle))
    with crop_manifest_path.open(encoding="utf-8-sig", newline="") as handle:
        crop_rows = list(csv.DictReader(handle))
    with crop_predictions_path.open(encoding="utf-8-sig", newline="") as handle:
        prediction_rows = list(csv.DictReader(handle))

    predictions = {row["crop_name"]: int(row["pred"]) for row in prediction_rows}
    crops_by_image: defaultdict[str, list[str]] = defaultdict(list)
    for row in crop_rows:
        crops_by_image[row["file_name"]].append(row["crop_name"])
    labels = load_label_map(labels_json)

    decisions = []
    submission = {}
    for row in image_rows:
        file_name = row["file_name"]
        base_score = float(row["base_score"])
        crop_names = crops_by_image.get(file_name, [])
        required = proposal_threshold <= base_score < direct_accept_threshold
        missing = [name for name in crop_names if name not in predictions]
        if required and (not crop_names or missing):
            raise ValueError(
                f"Incomplete VLM verification for {file_name}: "
                f"crops={len(crop_names)} missing={len(missing)}"
            )
        votes = [predictions[name] for name in crop_names if name in predictions]
        final, reason = gated_decision(
            base_score, votes, proposal_threshold, direct_accept_threshold
        )
        decision = {
            "file_name": file_name,
            "category": row.get("category", ""),
            "base_score": round(base_score, 8),
            "crop_count": len(crop_names),
            "verified_crops": len(votes),
            "positive_crops": sum(votes),
            "final_pred": final,
            "decision_reason": reason,
        }
        if file_name in labels:
            decision["true_label"] = labels[file_name]
        decisions.append(decision)
        submission[file_name] = final

    output_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        "file_name", "category", "base_score", "crop_count", "verified_crops",
        "positive_crops", "final_pred", "decision_reason",
    ]
    if labels:
        fields.append("true_label")
    _write_csv(output_dir / "decisions.csv", decisions, fields)
    (output_dir / "submission.json").write_text(
        json.dumps(submission, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary: dict[str, Any] = {
        "images": len(decisions),
        "positive_predictions": sum(submission.values()),
        "proposal_threshold": proposal_threshold,
        "direct_accept_threshold": direct_accept_threshold,
        "decision_reasons": dict(sorted(
            (reason, sum(row["decision_reason"] == reason for row in decisions))
            for reason in {row["decision_reason"] for row in decisions}
        )),
    }
    if labels and all("true_label" in row for row in decisions):
        summary["metrics"] = compute_metrics(decisions)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    propose = subparsers.add_parser("propose")
    propose.add_argument("--model", required=True, type=Path)
    source = propose.add_mutually_exclusive_group(required=True)
    source.add_argument("--images-dir", type=Path)
    source.add_argument("--input-csv", type=Path)
    propose.add_argument("--categories", nargs="*", default=[])
    propose.add_argument("--output-dir", required=True, type=Path)
    propose.add_argument("--proposal-threshold", type=float, default=0.03)
    propose.add_argument("--context-scales", nargs="+", type=float, default=[1.5, 2.25])
    propose.add_argument("--max-proposals", type=int, default=3)
    propose.add_argument("--min-crop-side", type=int, default=96)
    propose.add_argument("--imgsz", type=int, default=640)
    propose.add_argument("--device", default="0")
    propose.add_argument("--limit", type=int, default=0)

    aggregate = subparsers.add_parser("aggregate")
    aggregate.add_argument("--image-scores", required=True, type=Path)
    aggregate.add_argument("--crop-manifest", required=True, type=Path)
    aggregate.add_argument("--crop-predictions", required=True, type=Path)
    aggregate.add_argument("--output-dir", required=True, type=Path)
    aggregate.add_argument("--proposal-threshold", type=float, default=0.03)
    aggregate.add_argument("--direct-accept-threshold", type=float, default=0.60)
    aggregate.add_argument("--labels-json", type=Path)
    aggregate.add_argument("--labels-csv", type=Path)

    args = parser.parse_args()
    if args.command == "propose":
        inputs = read_input_images(
            args.images_dir, args.input_csv, set(args.categories), args.limit
        )
        summary = run_proposals(
            args.model, inputs, args.output_dir, args.proposal_threshold,
            args.context_scales, args.max_proposals, args.imgsz, args.device,
            args.min_crop_side,
        )
    else:
        summary = run_aggregation(
            args.image_scores, args.crop_manifest, args.crop_predictions,
            args.output_dir, args.proposal_threshold,
            args.direct_accept_threshold, args.labels_json or args.labels_csv,
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
