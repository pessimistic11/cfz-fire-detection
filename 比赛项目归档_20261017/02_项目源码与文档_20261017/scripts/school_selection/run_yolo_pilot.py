"""Run global and frozen four-tile YOLO inference for the label-blind pilot."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

from PIL import Image

from scripts.school_selection.core import Box, four_tiles, nms, remap_box, route_uncertain, routing_features


SEEDS = (20260721, 20260722, 20260723)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def boxes_from_result(result, source: str) -> list[Box]:
    if result.boxes is None:
        return []
    coords = result.boxes.xyxy.detach().cpu().tolist()
    confs = result.boxes.conf.detach().cpu().tolist()
    return [Box(*map(float, coords[index]), float(confs[index]), source) for index in range(len(coords))]


def box_dict(box: Box, width: int, height: int) -> dict:
    return {
        "xyxy": [box.x1, box.y1, box.x2, box.y2],
        "confidence": box.confidence,
        "source": box.source,
        "area_ratio": box.area / (width * height),
    }


def run(
    pilot: list[dict], image_dir: Path, oof_root: Path, config: dict, output: Path,
    device: str, fold_manifest: list[dict] | None = None, replay_tolerance: float = 1e-6,
) -> dict:
    from ultralytics import YOLO

    if output.exists():
        raise FileExistsError(f"refuse existing output: {output}")
    threshold = float(config["image_threshold"])
    routing_config = {"image_threshold": threshold, **config["routing"]}
    tiling = config["tiling"]
    records: dict[str, dict] = {
        row["file_name"]: {
            "file_name": row["file_name"], "fold": int(row["fold"]),
            "registered_global_seed_scores": [float(row[f"seed{seed}"]) for seed in SEEDS],
            "fresh_global": {}, "tiles": {}, "latency_ms": {"global": 0.0, "tiles": 0.0},
        }
        for row in pilot
    }
    weights = []
    for fold in sorted({int(row["fold"]) for row in pilot}):
        fold_rows = [row for row in pilot if int(row["fold"]) == fold]
        for seed in SEEDS:
            weight = oof_root / f"fold{fold}_seed{seed}" / "weights" / "last.pt"
            if not weight.is_file():
                raise FileNotFoundError(weight)
            weights.append({"fold": fold, "seed": seed, "path": str(weight), "sha256": sha256(weight)})
            model = YOLO(str(weight))
            global_by_name = {}
            global_ms_per_image = 0.0
            if fold_manifest is not None:
                replay_rows = [row for row in fold_manifest if int(row["fold"]) == fold]
                sources = [str((image_dir / row["file_name"]).resolve()) for row in replay_rows]
                started = time.perf_counter()
                replay_results = model.predict(
                    source=sources, imgsz=int(tiling["imgsz"]),
                    conf=float(tiling["minimum_saved_confidence"]),
                    device=device, verbose=False, stream=False,
                )
                elapsed = (time.perf_counter() - started) * 1000
                if len(replay_results) != len(replay_rows):
                    raise ValueError(f"global replay count differs for fold {fold}, seed {seed}")
                global_ms_per_image = elapsed / len(replay_rows)
                for replay_row, result in zip(replay_rows, replay_results):
                    if replay_row["file_name"] in records:
                        global_by_name[replay_row["file_name"]] = result
            for member in fold_rows:
                name = member["file_name"]
                path = image_dir / name
                with Image.open(path) as opened:
                    image = opened.convert("RGB")
                    width, height = image.size
                    if fold_manifest is None:
                        started = time.perf_counter()
                        global_result = model.predict(str(path), imgsz=int(tiling["imgsz"]), conf=float(tiling["minimum_saved_confidence"]), device=device, verbose=False)[0]
                        global_elapsed = (time.perf_counter() - started) * 1000
                    else:
                        global_result = global_by_name[name]
                        global_elapsed = global_ms_per_image
                    global_boxes = boxes_from_result(global_result, f"global_seed{seed}")
                    records[name]["fresh_global"][str(seed)] = {
                        "score": max((box.confidence for box in global_boxes), default=0.0),
                        "boxes": [box_dict(box, width, height) for box in global_boxes],
                    }
                    records[name]["latency_ms"]["global"] += global_elapsed

                    tile_boxes: list[Box] = []
                    tile_scores = []
                    started = time.perf_counter()
                    for tile_index, tile in enumerate(four_tiles(width, height, float(tiling["overlap_fraction_of_full_axis"]))):
                        crop = image.crop(tile)
                        result = model.predict(crop, imgsz=int(tiling["imgsz"]), conf=float(tiling["minimum_saved_confidence"]), device=device, verbose=False)[0]
                        local = boxes_from_result(result, f"tile{tile_index}_seed{seed}")
                        tile_scores.append(max((box.confidence for box in local), default=0.0))
                        tile_boxes.extend(remap_box(box, tile, width, height) for box in local)
                    tile_elapsed = (time.perf_counter() - started) * 1000
                    merged = nms(tile_boxes, float(tiling["nms_iou"]))
                    records[name]["tiles"][str(seed)] = {
                        "score": max(tile_scores, default=0.0),
                        "boxes": [box_dict(box, width, height) for box in merged],
                    }
                    records[name]["latency_ms"]["tiles"] += tile_elapsed
                    records[name]["width"] = width
                    records[name]["height"] = height
            del model

    final_rows = []
    replay_deltas = []
    for name in sorted(records, key=str.casefold):
        row = records[name]
        registered = row["registered_global_seed_scores"]
        all_global_boxes = [box for member in row["fresh_global"].values() for box in member["boxes"]]
        max_area = max((box["area_ratio"] for box in all_global_boxes), default=None)
        features = routing_features(registered, threshold, max_area)
        fresh_scores = [row["fresh_global"][str(seed)]["score"] for seed in SEEDS]
        replay_deltas.extend(abs(left - right) for left, right in zip(registered, fresh_scores))
        triggered, reasons = route_uncertain(features, routing_config)
        tile_seed_scores = [row["tiles"][str(seed)]["score"] for seed in SEEDS]
        tile_ensemble = sum(tile_seed_scores) / 3.0
        combined = max(features["global_ensemble_score"], tile_ensemble * float(tiling["tile_score_discount"]))
        row.update(features)
        row.update({
            "uncertainty_reason": reasons,
            "tile_triggered": triggered,
            "tile_seed_scores": tile_seed_scores,
            "tile_max_score": tile_ensemble,
            "combined_score": combined,
            "b0_label": int(features["global_ensemble_score"] >= threshold),
            "b1_label": int(combined >= threshold),
            "b2_label": int((combined if triggered else features["global_ensemble_score"]) >= threshold),
            "latency_ms": {**row["latency_ms"], "total_yolo": row["latency_ms"]["global"] + row["latency_ms"]["tiles"]},
        })
        final_rows.append(row)
    max_replay_delta = max(replay_deltas, default=0.0)
    if fold_manifest is not None and max_replay_delta > replay_tolerance:
        raise ValueError(
            f"fresh N3 replay exceeded tolerance: max_abs_delta={max_replay_delta} > {replay_tolerance}"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in final_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "schema_version": 1,
        "members": len(final_rows),
        "routed": sum(row["tile_triggered"] for row in final_rows),
        "b0_to_b2_changes": sum(row["b0_label"] != row["b2_label"] for row in final_rows),
        "global_replay": {
            "mode": "complete_fold_batch" if fold_manifest is not None else "single_image_diagnostic_only",
            "tolerance": replay_tolerance,
            "max_seed_score_abs_delta": max_replay_delta,
            "within_tolerance": fold_manifest is not None and max_replay_delta <= replay_tolerance,
        },
        "weights": weights,
        "output_sha256": sha256(output),
    }
    output.with_suffix(".summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--oof-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--fold-manifest", type=Path)
    parser.add_argument("--replay-tolerance", type=float, default=1e-6)
    args = parser.parse_args()
    with args.pilot.open(newline="", encoding="utf-8-sig") as handle:
        pilot = list(csv.DictReader(handle))
    config = json.loads(args.config.read_text(encoding="utf-8"))
    fold_manifest = None
    if args.fold_manifest:
        with args.fold_manifest.open(newline="", encoding="utf-8-sig") as handle:
            fold_manifest = list(csv.DictReader(handle))
    print(json.dumps(run(
        pilot, args.image_dir, args.oof_root, config, args.output, args.device,
        fold_manifest=fold_manifest, replay_tolerance=args.replay_tolerance,
    ), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
