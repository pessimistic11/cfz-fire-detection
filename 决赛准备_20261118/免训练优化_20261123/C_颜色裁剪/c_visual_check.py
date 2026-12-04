"""Visual sanity check: draw frozen candidate crop boxes (and COCO boxes) on samples."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PIL import Image, ImageDraw

import c_warm_crop

OUT = Path("F:/AI/决赛准备_20261118/免训练优化_20261123/C_颜色裁剪/几何抽查_20261123")
OFFICIAL_IMAGES = Path("F:/AI/比赛项目归档_20261017/01_最终模型与复现_20261017"
                       "/data/official1100/images")
RESEARCH = Path("F:/AI/离线火情规则研究_1200张_20261123")


def draw(image_path, crops, coco_boxes, destination):
    image = c_warm_crop.load_rgb(image_path).copy()
    draw_handle = ImageDraw.Draw(image)
    for box in coco_boxes:
        draw_handle.rectangle([box[0], box[1], box[0] + box[2], box[1] + box[3]],
                              outline=(0, 255, 0), width=max(2, image.width // 400))
    for index, crop in enumerate(crops):
        x0, y0, x1, y1 = crop["box"]
        colour = (255, 0, 0) if index == 0 else (0, 128, 255)
        draw_handle.rectangle([x0, y0, x1, y1], outline=colour,
                              width=max(3, image.width // 250))
        draw_handle.text((x0 + 6, y0 + 6), f"C{index + 1} p={crop['region_pixels']}",
                         fill=colour)
    destination.parent.mkdir(parents=True, exist_ok=True)
    scale = min(1.0, 1280 / max(image.size))
    if scale < 1.0:
        image = image.resize((round(image.width * scale), round(image.height * scale)),
                             Image.Resampling.LANCZOS)
    image.save(destination, quality=88)
    return str(destination)


def main():
    official_rows = [json.loads(line) for line in open(
        Path("F:/AI/决赛准备_20261118/免训练优化_20261123/C_颜色裁剪"
             "/C_候选裁剪_官方1100_20261123.jsonl"), encoding="utf-8")]
    coco = json.load(open(OFFICIAL_IMAGES.parent / "train_coco.json", encoding="utf-8"))
    image_by_name = {record["file_name"]: record for record in coco["images"]}
    boxes_by_id = {}
    for annotation in coco["annotations"]:
        boxes_by_id.setdefault(annotation["image_id"], []).append(annotation["bbox"])

    picks = []
    for row in official_rows:
        if row["label"] != 1 or not row["candidates"]:
            continue
        coco_image = image_by_name[row["file_name"]]
        image_boxes = boxes_by_id.get(coco_image["id"], [])
        if not image_boxes:
            continue
        area_fraction = max(box[2] * box[3] for box in image_boxes) / (
            row["width"] * row["height"])
        if area_fraction >= 0.0025:
            continue
        best = 0.0
        for box in image_boxes:
            x0 = max(row["candidates"][0]["box"][0], box[0])
            y0 = max(row["candidates"][0]["box"][1], box[1])
            x1 = min(row["candidates"][0]["box"][2], box[0] + box[2])
            y1 = min(row["candidates"][0]["box"][3], box[1] + box[3])
            if x1 > x0 and y1 > y0:
                best = max(best, (x1 - x0) * (y1 - y0) / (box[2] * box[3]))
        picks.append((best, row, image_boxes))
    picks.sort(key=lambda item: -item[0])
    written = []
    for index, (best, row, image_boxes) in enumerate(picks[:4]):
        destination = OUT / f"official_small_fire_{index + 1}_cov{best:.2f}.png"
        written.append(draw(OFFICIAL_IMAGES / row["file_name"], row["candidates"],
                            image_boxes, destination))
    print(json.dumps({"written": written}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
