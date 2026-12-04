"""CPU geometry audit for the frozen C warm-colour crops.

Outputs
1. per-image candidate crops for the official 1,100 training images (for COCO
   coverage against annotated fire boxes) and for the 1,200 leaderboard
   research images (label-free; labels are never read here).
2. aggregate audit JSON: small-fire box coverage split by source family,
   no-fire candidate rates, crop downscale factors.

Usage:
  python -I c_geometry_audit.py
"""
import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import c_warm_crop

OFFICIAL = Path("F:/AI/比赛项目归档_20261017/01_最终模型与复现_20261017/data/official1100")
RESEARCH = Path("F:/AI/离线火情规则研究_1200张_20261123")
OUT = Path("F:/AI/决赛准备_20261118/免训练优化_20261123/C_颜色裁剪")
SMALL_FIRE_AREA_FRACTION = 0.0025  # largest fire box < 0.25% of the image
MIN_COVERAGE = 0.80
COVERAGE_TARGETS = (1, 2)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def intersection(box, rect):
    x0 = max(box[0], rect[0])
    y0 = max(box[1], rect[1])
    x1 = min(box[2], rect[2])
    y1 = min(box[3], rect[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float((x1 - x0) * (y1 - y0))


def coverage(coco_box, crops, count):
    """Annotated COCO box (x, y, w, h) area fraction covered by the first `count` crops."""
    if count == 0:
        return 0.0
    rects = [crop["box"] for crop in crops[:count]]
    if not rects:
        return 0.0
    x, y, w, h = coco_box
    box = (x, y, x + w, y + h)
    area = w * h
    if area <= 0:
        return 0.0
    covered = intersection(box, rects[0])
    if len(rects) > 1:
        covered += intersection(box, rects[1])
        covered -= intersection(box, (max(rects[0][0], rects[1][0]),
                                     max(rects[0][1], rects[1][1]),
                                     min(rects[0][2], rects[1][2]),
                                     min(rects[0][3], rects[1][3])))
    return covered / area


def coverage_selftest():
    """Hand-computed xywh case: box 10,10,20,20 fully inside crop 0,0,100,100."""
    crops = [{"box": [0, 0, 100, 100]}]
    assert coverage([10, 10, 20, 20], crops, 1) == 1.0
    half = [{"box": [0, 0, 20, 100]}]
    assert coverage([10, 10, 20, 20], half, 1) == 0.5
    two = [{"box": [0, 0, 20, 100]}, {"box": [20, 0, 100, 100]}]
    assert coverage([10, 10, 20, 20], two, 2) == 1.0
    # Union must not double count the overlap of the two crops.
    overlap = [{"box": [0, 0, 20, 20]}, {"box": [10, 10, 30, 30]}]
    assert abs(coverage([0, 0, 30, 30], overlap, 2) - (400 + 400 - 100) / 900) < 1e-12
    assert coverage([200, 200, 10, 10], crops, 1) == 0.0
    return 5


def audit_official():
    rows = list(csv.DictReader(open(OFFICIAL / "official1100_grouped_folds.csv",
                                    encoding="utf-8")))
    coco = json.load(open(OFFICIAL / "train_coco.json", encoding="utf-8"))
    image_by_name = {record["file_name"]: record for record in coco["images"]}
    boxes_by_id = defaultdict(list)
    for annotation in coco["annotations"]:
        boxes_by_id[annotation["image_id"]].append(annotation["bbox"])
    labels = json.load(open(OFFICIAL / "train_image.json", encoding="utf-8"))

    out_jsonl = OUT / "C_候选裁剪_官方1100_20261123.jsonl"
    started = time.perf_counter()
    summary = {
        "module_sha256": c_warm_crop.module_sha256(),
        "geometry": c_warm_crop.GEOMETRY,
        "small_fire_area_fraction_below": SMALL_FIRE_AREA_FRACTION,
        "min_coverage": MIN_COVERAGE,
        "candidate_rule": "max 2 crops per image, frozen constants",
        "images": len(rows),
        "exif_transposed": 0,
        "sha_mismatch": 0,
        "size_mismatch_coco": [],
    }
    per_image = []
    with open(out_jsonl, "w", encoding="utf-8", newline="\n") as handle:
        for index, row in enumerate(rows):
            path = OFFICIAL / "images" / row["file_name"]
            record = c_warm_crop.analyze(path)
            if record["width"] != int(row["width"]) or record["height"] != int(row["height"]):
                summary["exif_transposed"] += 1
            if sha256_file(path) != row["sha256"]:
                summary["sha_mismatch"] += 1
            coco_image = image_by_name[row["file_name"]]
            if (record["width"], record["height"]) != (coco_image["width"], coco_image["height"]):
                summary["size_mismatch_coco"].append(
                    {"file_name": row["file_name"],
                     "transposed": [record["width"], record["height"]],
                     "coco": [coco_image["width"], coco_image["height"]]})
            record.update({
                "file_name": row["file_name"],
                "label": int(row["label"]),
                "source_family": row["source_family"],
                "fold": int(row["fold"]),
                "candidates": record["candidates"],
            })
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            element = {
                "file_name": row["file_name"],
                "label": int(row["label"]),
                "source_family": row["source_family"],
                "candidate_count": record["candidate_count"],
                "candidates": record["candidates"],
                "box_metrics": [],
            }
            image_boxes = boxes_by_id.get(coco_image["id"], [])
            areas = [(b[2] * b[3]) for b in image_boxes]
            image_area = record["width"] * record["height"]
            if areas:
                largest = max(areas)
                element["max_box_area_fraction"] = largest / image_area
                for box in image_boxes:
                    element["box_metrics"].append({
                        "box": [round(value, 4) for value in box],
                        "area_fraction": (box[2] * box[3]) / image_area,
                        "coverage_top1": coverage(box, record["candidates"], 1),
                        "coverage_top2": coverage(box, record["candidates"], 2),
                    })
            per_image.append(element)

    # Small-fire coverage, split by source family.
    small_groups = defaultdict(list)
    for element in per_image:
        for metric in element["box_metrics"]:
            if metric["area_fraction"] < SMALL_FIRE_AREA_FRACTION:
                small_groups[element["source_family"]].append((element, metric))
    small_summary = {}
    for source, entries in sorted(small_groups.items()):
        counts = Counter()
        for element, metric in entries:
            for target in COVERAGE_TARGETS:
                if metric[f"coverage_top{target}"] >= MIN_COVERAGE:
                    counts[f"top{target}_covered_images"] += 1
        small_summary[source] = {
            "small_boxes": len(entries),
            "images": len({e["file_name"] for e, _ in entries}),
            **{f"top{target}_ge_{int(MIN_COVERAGE * 100)}pct": counts[f"top{target}_covered_images"]
               for target in COVERAGE_TARGETS},
            "no_candidate_images": len({e["file_name"] for e, _ in entries
                                        if e["candidate_count"] == 0}),
            "median_coverage_top1": median([m["coverage_top1"] for _, m in entries]),
            "median_coverage_top2": median([m["coverage_top2"] for _, m in entries]),
        }
    summary["small_fire_coverage_by_source"] = small_summary

    # No-fire images: are candidates offered at all?
    no_fire = [element for element in per_image if element["label"] == 0]
    fire = [element for element in per_image if element["label"] == 1]
    summary["no_fire_candidates"] = {
        "images": len(no_fire),
        "with_candidates": sum(1 for e in no_fire if e["candidate_count"] > 0),
        "with_two_candidates": sum(1 for e in no_fire if e["candidate_count"] == 2),
        "candidate_count_histogram": dict(sorted(Counter(
            e["candidate_count"] for e in no_fire).items())),
    }
    summary["fire_candidates"] = {
        "images": len(fire),
        "with_candidates": sum(1 for e in fire if e["candidate_count"] > 0),
        "with_two_candidates": sum(1 for e in fire if e["candidate_count"] == 2),
        "candidate_count_histogram": dict(sorted(Counter(
            e["candidate_count"] for e in fire).items())),
    }
    summary["all_image_candidate_counts"] = dict(sorted(Counter(
        e["candidate_count"] for e in per_image).items()))
    summary["downscale"] = downscale_stats(per_image)
    summary["seconds"] = round(time.perf_counter() - started, 1)
    summary["jsonl"] = str(out_jsonl)
    (OUT / "C_几何审计_官方1100_20261123.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return summary


def median(values):
    ordered = sorted(values)
    if not ordered:
        return None
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def downscale_stats(per_image):
    sides = []
    ratios = []
    for element in per_image:
        for crop in element["candidates"]:
            sides.append(crop["side"])
            ratios.append(crop["original_pixels_per_model_pixel"])
    return {
        "crops": len(sides),
        "median_crop_side_px": median(sides),
        "median_original_pixels_per_model_pixel": median(ratios),
        "crop_side_px_min": min(sides) if sides else None,
        "crop_side_px_max": max(sides) if sides else None,
    }


def audit_research():
    manifest = json.load(open(RESEARCH / "打榜策略对照_20261123"
                              / "打榜研究合并标签_1200张_20261123.json",
                              encoding="utf-8"))
    out_jsonl = OUT / "C_候选裁剪_打榜1200_20261123.jsonl"
    started = time.perf_counter()
    summary = {
        "module_sha256": c_warm_crop.module_sha256(),
        "images": len(manifest["images"]),
        "sha_mismatch": [],
        "label_fields_read": [],
        "note": "geometry is label-free; fire_label is copied only for traceability, "
                "no selection uses it",
    }
    counts = Counter()
    with open(out_jsonl, "w", encoding="utf-8", newline="\n") as handle:
        for item in manifest["images"]:
            path = RESEARCH / item["path"]
            record = c_warm_crop.analyze(path)
            digest = sha256_file(path)
            if digest != item["sha256"]:
                summary["sha_mismatch"].append({"id": item["id"], "path": item["path"]})
            record.update({
                "id": item["id"],
                "split": item["split"],
                "path": item["path"],
                "sha256": digest,
                "candidate_count": record["candidate_count"],
            })
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            counts[(item["split"], record["candidate_count"])] += 1
    summary["candidate_counts_by_split"] = {
        f"{split}|{count}": value for (split, count), value in sorted(counts.items())}
    summary["downscale"] = downscale_stats(
        [json.loads(line) for line in open(out_jsonl, encoding="utf-8")])
    summary["seconds"] = round(time.perf_counter() - started, 1)
    summary["jsonl"] = str(out_jsonl)
    (OUT / "C_几何审计_打榜1200_20261123.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["research", "official", "all"], default="all")
    parsed = parser.parse_args()
    print(json.dumps({"coverage_selftest_cases": coverage_selftest()}, ensure_ascii=False))
    if parsed.only in ("research", "all"):
        print(json.dumps({"research": audit_research()}, ensure_ascii=False, indent=1))
    if parsed.only in ("official", "all"):
        print(json.dumps({"official": audit_official()}, ensure_ascii=False, indent=1))
