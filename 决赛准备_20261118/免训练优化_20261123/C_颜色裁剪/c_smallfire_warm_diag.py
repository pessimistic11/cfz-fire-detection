"""Why do the frozen crops miss small fire boxes: no warm pixels, or wrong crop?

For each official image whose largest COCO fire box is below 0.25% of the image,
classify the miss reason on the CPU:
  warm_absent : the box contains zero warm pixels under the frozen HSV mask
  captured    : the box contains warm pixels and the first two crops cover >=80%
  crop_missed : the box contains warm pixels but the crops do not cover it

Diagnostic only; the crop constants are sealed and are not changed here.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import c_warm_crop
from c_coverage_report import OFFICIAL, SMALL, TARGET, coverage, load


def main():
    rows, image_by_name, boxes_by_id, folds = load()
    row_by_name = {row["file_name"]: row for row in rows}
    groups = defaultdict(Counter)
    details = []
    for file_name, row in row_by_name.items():
        coco_image = image_by_name[file_name]
        boxes = boxes_by_id.get(coco_image["id"], [])
        if not boxes:
            continue
        area = row["width"] * row["height"]
        fractions = [(box[2] * box[3]) / area for box in boxes]
        largest = max(range(len(boxes)), key=lambda index: fractions[index])
        if fractions[largest] >= SMALL:
            continue
        box = boxes[largest]
        image = c_warm_crop.load_rgb(OFFICIAL / "images" / file_name)
        mask = c_warm_crop.warm_mask(image)
        x, y, width, height = box
        x0 = max(0, int(np.floor(x)))
        y0 = max(0, int(np.floor(y)))
        x1 = min(image.width, int(np.ceil(x + width)))
        y1 = min(image.height, int(np.ceil(y + height)))
        warm_in_box = int(mask[y0:y1, x0:x1].sum())
        cov1 = coverage(box, row["candidates"], 1)
        cov2 = coverage(box, row["candidates"], 2)
        if warm_in_box == 0:
            reason = "warm_absent"
        elif cov2 >= TARGET:
            reason = "captured"
        else:
            reason = "crop_missed"
        groups[row["source_family"]][reason] += 1
        groups[row["source_family"]]["total"] += 1
        details.append({
            "file_name": file_name, "source": row["source_family"],
            "box_area_fraction": fractions[largest], "warm_pixels_in_box": warm_in_box,
            "coverage_top1": cov1, "coverage_top2": cov2, "reason": reason,
        })
    overall = Counter()
    for counter in groups.values():
        overall.update(counter)
    for source in groups:
        total = groups[source]["total"]
        groups[source]["captured_rate"] = groups[source]["captured"] / total if total else None
        groups[source]["warm_in_box_rate"] = (
            (groups[source]["captured"] + groups[source]["crop_missed"]) / total
            if total else None)
    summary = {
        "unit": "image; largest annotated box per image",
        "small_fire_images": overall["total"],
        "totals": dict(overall),
        "by_source": {source: dict(counter) for source, counter in groups.items()},
        "note": "warm_absent means the box itself has no warm pixel under the frozen "
                "HSV mask; crop_missed means warm pixels exist in the box but the "
                "sealed top-2 crops do not cover 80% of it",
    }
    (Path("F:/AI/决赛准备_20261118/免训练优化_20261123/C_颜色裁剪")
     / "C_小火暖色诊断_官方1100_20261123.json").write_text(
        json.dumps({"summary": summary, "details": details}, ensure_ascii=False, indent=1)
        + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
