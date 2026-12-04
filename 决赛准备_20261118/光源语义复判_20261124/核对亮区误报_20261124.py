"""Measure fixed brightness proxies on human-reviewed D examples and create audit sheets."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import statistics

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
IMAGES = Path("F:/AI/离线火情规则研究_1200张_20261123")
LABELS = ROOT / "免训练优化_20261123/A_证据恢复/out/A_共享输入_D组标签_20261123.json"
VIEWS = ROOT / "多尺度视图复核_20261124/A_视图分数/out/A_21视图分数_20261124.jsonl"
LOCK = {
    LABELS: "837a6be7e7816b8bfaac825b1a7f20af306ffce8d1f81200ebf8a36e022025b8",
}


def load():
    source = LABELS.read_bytes()
    if hashlib.sha256(source).hexdigest() != LOCK[LABELS]:
        raise ValueError("D 人工清单哈希变动")
    labels = json.loads(source)["records"]
    if len(labels) != 800 or len({row["id"] for row in labels}) != 800:
        raise ValueError("D 成员不正确")
    needed = {r["id"]: r for r in labels if r["label_source"] == "human" and type(r["fire_label"]) is int}
    with VIEWS.open(encoding="utf-8") as stream:
        views = {}
        for line in stream:
            row = json.loads(line)
            if row["id"] in needed:
                if row["id"] in views:
                    raise ValueError("重复视图记录")
                views[row["id"]] = row
    if set(views) != set(needed):
        raise ValueError("缺少 21 视图")
    return needed, views


def zoom(rgb, box, max_size):
    image = Image.fromarray(rgb if box is None else rgb[box[1]:box[3], box[0]:box[2]])
    return ImageOps.contain(image, max_size, Image.Resampling.LANCZOS)


def annotate(row, view):
    raw = (IMAGES / row["path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["sha256"] or row["sha256"] != view["sha256"]:
        raise ValueError(f"Image identity mismatch: {row['id']}")
    with Image.open(io.BytesIO(raw)) as source:
        rgb = np.asarray(ImageOps.exif_transpose(source).convert("RGB"))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    red = ((h <= 10) | (h >= 170)) & (s >= 80) & (v >= 80)
    rgb_min = rgb.min(axis=-1)
    rgb_max = rgb.max(axis=-1)
    i = max(range(21), key=view["logits"].__getitem__)
    left, top, right, bottom = view["boxes"][i]
    if i != view["argmax_index"] or (rgb.shape[1], rgb.shape[0]) != (view["width"], view["height"]):
        raise ValueError("View cache geometry mismatch")
    white = rgb_min >= 250
    return {
        "id": row["id"], "truth": row["fire_label"], "small": row["small_fire_label"],
        "weight_ratio": row["human_sampling_weight_ratio"], "score": view["score"],
        "red_pixels": int(red.sum()), "near_gray_fraction": float(((rgb_max-rgb_min) <= 8).mean()),
        "white_fraction": float(white.mean()), "view_white_fraction": float(white[top:bottom, left:right].mean()),
        "view": i, "box": [left, top, right, bottom],
    }, zoom(rgb, None, (296, 190)), zoom(rgb, (left, top, right, bottom), (230, 190))


def sheet(rows, name):
    width, height = 542, 235
    page = Image.new("RGB", (width * 2, height * ((len(rows)+1)//2)), (22, 24, 27))
    font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 16)
    draw = ImageDraw.Draw(page)
    for i, (row, whole, crop) in enumerate(rows):
        x, y = (i % 2)*width, (i//2)*height
        page.paste(whole, (x+6, y+38))
        page.paste(crop, (x+308, y+38))
        draw.text((x+6, y+6), f"{row['id']}  p={row['score']:.4f}  red={row['red_pixels']}  "
                  f"gray={row['near_gray_fraction']:.2f}  clip={row['view_white_fraction']:.3f}",
                  fill="white", font=font)
    page.save(OUT / name)


def group(rows):
    return {
        "count": len(rows), "median_score": statistics.median(r["score"] for r in rows),
        "score_ge_090": sum(r["score"] >= .90 for r in rows),
        "score_ge_097": sum(r["score"] >= .97 for r in rows),
        "score_ge_099": sum(r["score"] >= .99 for r in rows),
        "near_gray_ge_098": sum(r["near_gray_fraction"] >= .98 for r in rows),
        "view_clip_ge_0001": sum(r["view_white_fraction"] >= .001 for r in rows),
        "view_clip_ge_001": sum(r["view_white_fraction"] >= .01 for r in rows),
        "near_gray_and_view_clip_ge_001": sum(r["near_gray_fraction"] >= .98 and r["view_white_fraction"] >= .01 for r in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    out = parser.parse_args().out.resolve()
    result = out / "亮区分布与逐图诊断_20261124.json"
    if result.exists():
        raise FileExistsError(result)
    out.mkdir(parents=True, exist_ok=True)
    labels, views = load()
    records = {key: annotate(labels[key], views[key]) for key in sorted(labels) if views[key]["score"] >= .55}
    blocks = {
        "blocked_fp": [item for item in records.values() if item[0]["truth"] == 0 and not item[0]["red_pixels"]],
        "remaining_fp": [item for item in records.values() if item[0]["truth"] == 0 and item[0]["red_pixels"]],
        "true_fire": [item for item in records.values() if item[0]["truth"] == 1],
    }
    if Counter({key: len(rows) for key, rows in blocks.items()}) != {"blocked_fp": 22, "remaining_fp": 21, "true_fire": 52}:
        raise ValueError("未重现已登记的 .55 基线")
    for key, rows in blocks.items():
        if key == "true_fire":
            rows = sorted(rows, key=lambda item: (-item[0]["view_white_fraction"], item[0]["id"]))[:8]
        for i in range(0, len(rows), 8):
            sheet(rows[i:i+8], out / f"{key}_{i//8+1}_20261124.jpg")
    report = {key: group([item[0] for item in rows]) for key, rows in blocks.items()}
    source_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (LABELS, VIEWS)}
    with result.open("x", encoding="utf-8") as dest:
        json.dump({"scope": "human binary D, fixed score >=0.55, no R images or labels",
                   "source_sha256": source_hashes, "summary": report,
                   "rows": [item[0] for item in records.values()]}, dest, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
