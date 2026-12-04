"""Unified N3 three-seed B0 inference for images and directories."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Callable

from scripts.school_selection.core import route_uncertain, routing_features
from scripts.school_selection.official_json import validate_submission, write_submission


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def resolve_images(value: Path) -> list[Path]:
    if value.is_file() and value.suffix.lower() in IMAGE_SUFFIXES:
        return [value.resolve()]
    if value.is_dir():
        images = sorted(
            (path.resolve() for path in value.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
            key=lambda path: path.name,
        )
        if images:
            names = [path.name for path in images]
            if len(names) != len(set(names)):
                raise ValueError("input directory contains duplicate image filenames")
            return images
    raise ValueError(f"input is not a supported image or non-empty image directory: {value}")


def build_b0_record(
    *,
    file_name: str,
    seed_scores: list[float],
    seed_boxes: list[list[dict]],
    threshold: float,
    routing_config: dict,
    width: int,
    height: int,
    latency_ms: dict,
    seed_ids: list[int],
) -> dict:
    if len(seed_scores) != 3 or len(seed_boxes) != 3 or len(seed_ids) != 3:
        raise ValueError("B0 requires exactly three seeds")
    all_boxes = [box for boxes in seed_boxes for box in boxes]
    max_area_ratio = max((float(box["area_ratio"]) for box in all_boxes), default=None)
    features = routing_features(seed_scores, threshold, max_area_ratio)
    route_config = dict(routing_config)
    route_config["image_threshold"] = threshold
    uncertain, reasons = route_uncertain(features, route_config)
    final_label = int(features["global_ensemble_score"] >= threshold)
    return {
        "schema_version": 1,
        "file_name": file_name,
        "fold": None,
        "decision_authority": "B0_N3_three_seed",
        "global_seed_ids": seed_ids,
        **features,
        "global_boxes": seed_boxes,
        "uncertainty_reason": reasons,
        "research_route_recommended": uncertain,
        "tile_triggered": False,
        "tile_max_score": None,
        "qwen_triggered": False,
        "qwen_visible_flame": None,
        "qwen_evidence_type": None,
        "final_label": final_label,
        "width": width,
        "height": height,
        "latency_ms": latency_ms,
    }


def _extract_result(result, seed_id: int) -> tuple[float, list[dict], int, int]:
    height, width = (int(result.orig_shape[0]), int(result.orig_shape[1]))
    boxes: list[dict] = []
    if result.boxes is not None and len(result.boxes) > 0:
        xyxy = result.boxes.xyxy.detach().cpu().tolist()
        confidence = result.boxes.conf.detach().cpu().tolist()
        for coords, score in zip(xyxy, confidence):
            x1, y1, x2, y2 = (float(value) for value in coords)
            boxes.append({
                "xyxy": [x1, y1, x2, y2],
                "confidence": float(score),
                "source": f"global_seed{seed_id}",
                "area_ratio": max(0.0, x2 - x1) * max(0.0, y2 - y1) / float(width * height),
            })
    score = max((box["confidence"] for box in boxes), default=0.0)
    return score, boxes, width, height


def run_b0(
    image_paths: list[Path],
    config: dict,
    device: str,
    model_factory: Callable[[str], object] | None = None,
) -> list[dict]:
    if model_factory is None:
        # The desktop sandbox may not allow Ultralytics to read its default
        # user-level settings directory. Keep runtime state inside the project.
        local_settings = (Path.cwd() / ".ultralytics").resolve()
        local_settings.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(local_settings))
        from ultralytics import YOLO
        model_factory = YOLO
    model_paths = [Path(path) for path in config["model_paths"]]
    if any(not path.is_file() for path in model_paths):
        missing = [str(path) for path in model_paths if not path.is_file()]
        raise FileNotFoundError(f"missing model weights: {missing}")
    seeds = [int(seed) for seed in config["seeds"]]
    if len(model_paths) != 3 or len(seeds) != 3:
        raise ValueError("deployment config must contain three model paths and seeds")

    per_image: list[dict] = [
        {"scores": [], "boxes": [], "width": None, "height": None, "model_latency": {}}
        for _ in image_paths
    ]
    batch_sources = [str(path) for path in image_paths]
    total_started = time.perf_counter()
    for model_path, seed in zip(model_paths, seeds):
        model = model_factory(str(model_path))
        started = time.perf_counter()
        results = list(model.predict(
            source=batch_sources,
            imgsz=int(config["imgsz"]),
            conf=float(config["minimum_saved_confidence"]),
            device=device,
            verbose=False,
            stream=False,
        ))
        elapsed = (time.perf_counter() - started) * 1000.0
        if len(results) != len(image_paths):
            raise RuntimeError(f"seed {seed} returned {len(results)} results for {len(image_paths)} inputs")
        for index, result in enumerate(results):
            score, boxes, width, height = _extract_result(result, seed)
            item = per_image[index]
            if item["width"] is not None and (item["width"], item["height"]) != (width, height):
                raise RuntimeError(f"image shape changed between seeds: {image_paths[index]}")
            item["scores"].append(score)
            item["boxes"].append(boxes)
            item["width"], item["height"] = width, height
            item["model_latency"][str(seed)] = elapsed / len(image_paths)
    total_elapsed = (time.perf_counter() - total_started) * 1000.0

    return [
        build_b0_record(
            file_name=path.name,
            seed_scores=item["scores"],
            seed_boxes=item["boxes"],
            threshold=float(config["image_threshold"]),
            routing_config=config["routing"],
            width=int(item["width"]),
            height=int(item["height"]),
            latency_ms={
                "global_seed_batch_share": item["model_latency"],
                "total_batch_share": total_elapsed / len(image_paths),
            },
            seed_ids=seeds,
        )
        for path, item in zip(image_paths, per_image)
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/school_selection_20260826/deployment_b0.json"))
    parser.add_argument("--output-jsonl", required=True, type=Path)
    parser.add_argument("--official-json", type=Path)
    parser.add_argument("--device", default="0")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    image_paths = resolve_images(args.input)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    records = run_b0(image_paths, config, args.device)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = {
        "ok": True,
        "members": len(records),
        "positive": sum(record["final_label"] for record in records),
        "research_route_recommended": sum(record["research_route_recommended"] for record in records),
        "output_jsonl": str(args.output_jsonl),
    }
    if args.official_json:
        submission = {record["file_name"]: record["final_label"] for record in records}
        validated = validate_submission(submission, [path.name for path in image_paths])
        write_submission(args.official_json, validated)
        summary["official_json"] = str(args.official_json)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
