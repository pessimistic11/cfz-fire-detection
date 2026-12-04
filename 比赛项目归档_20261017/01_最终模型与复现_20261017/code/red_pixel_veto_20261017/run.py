"""Apply a single predeclared red-pixel veto and export an audit gallery."""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageOps

DATE = "20261017"
RULE = {
    "decode": "PIL.ImageOps.exif_transpose(image).convert('RGB')",
    "resolution": "full_original_oriented_no_resize_no_crop",
    "color_conversion": "cv2.COLOR_RGB2HSV",
    "hue_scale": "OpenCV_uint8_0_to_179",
    "red": "((H <= 10) OR (H >= 170)) AND (S >= 80) AND (V >= 80)",
    "keep_if": "red_pixel_count >= 1",
    "apply_to": "baseline_label == 1",
    "original_zero": "unchanged",
    "roi_or_ratio_or_component_or_score_exception": False,
}
FIELDS = ["file_name", "image_sha256", "red_pixels", "removed",
          "baseline_label", "candidate_label", "old_visual_score", "width", "height"]


def now():
    return datetime.now(timezone.utc).isoformat()


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def load_json(path, expected=None):
    raw = Path(path).read_bytes()
    if expected is not None and sha_bytes(raw) != expected:
        raise ValueError(f"Input SHA mismatch: {path}")
    return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique_pairs,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def validate_baseline(baseline, manifest):
    if type(baseline) is not dict or type(manifest) is not dict:
        raise ValueError("Baseline and manifest must be objects")
    records = manifest.get("records")
    if type(records) is not list or manifest.get("count") != len(records):
        raise ValueError("Manifest count mismatch")
    names = []
    for rec in records:
        name = rec.get("file_name")
        if not isinstance(name, str) or not name or Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError("Unsafe manifest member")
        if len(rec.get("sha256", "")) != 64 or type(rec.get("bytes")) is not int:
            raise ValueError("Invalid manifest hash/size")
        names.append(name)
    if len(set(names)) != len(names) or len({n.casefold() for n in names}) != len(names):
        raise ValueError("Duplicate manifest filename")
    if set(baseline) != set(names):
        raise ValueError("Baseline has missing or extra members")
    if any(type(value) is not int or value not in (0, 1) for value in baseline.values()):
        raise ValueError("Labels must be exact integer 0 or 1; bool/float rejected")
    return {rec["file_name"]: rec for rec in records}


def red_pixels_rgb(rgb):
    array = np.asarray(rgb, dtype=np.uint8)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("Expected RGB uint8 image")
    hsv = cv2.cvtColor(array, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return int(np.count_nonzero(((h <= 10) | (h >= 170)) & (s >= 80) & (v >= 80)))


def load_verified_rgb(root, rec):
    path = root / rec["file_name"]
    # Only the explicit member is accessed. No image-directory enumeration.
    raw = path.read_bytes()
    if len(raw) != rec["bytes"] or sha_bytes(raw) != rec["sha256"]:
        raise ValueError(f"Image bytes/hash mismatch: {rec['file_name']}")
    with Image.open(io.BytesIO(raw)) as image:
        image.load()
        if "width" in rec and image.size != (rec["width"], rec["height"]):
            raise ValueError(f"Image dimensions mismatch: {rec['file_name']}")
        return ImageOps.exif_transpose(image).convert("RGB")


def read_scores(spec, names):
    if not spec:
        return {}
    path = Path(spec["path"])
    raw = path.read_bytes()
    if sha_bytes(raw) != spec["sha256"]:
        raise ValueError("Display score CSV SHA mismatch")
    result = {}
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        name = row["file_name"]
        if name in result:
            raise ValueError("Duplicate display score member")
        score = float(row[spec["column"]])
        if not math.isfinite(score):
            raise ValueError("Non-finite display score")
        result[name] = score
    if set(result) != set(names):
        raise ValueError("Display score CSV members mismatch")
    return result


def write_csv(path, rows):
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def source_binding():
    folder = Path(__file__).parent
    return {name: sha_file(folder / name) for name in
            ("__init__.py", "__main__.py", "run.py", "test_rule.py")}


def export_gallery(run_root, root, records, removed):
    gallery = run_root / "gallery"
    thumbs = gallery / "thumbs"
    sheets = gallery / "sheets"
    thumbs.mkdir(parents=True)
    sheets.mkdir()
    tiles, entries = [], []
    tile_width, tile_height = 480, 330
    for number, row in enumerate(removed, 1):
        rgb = load_verified_rgb(root, records[row["file_name"]])
        thumb = ImageOps.contain(rgb, (460, 275), Image.Resampling.LANCZOS)
        thumb_name = f"{number:04d}_{Path(row['file_name']).stem}_20261017.jpg"
        thumb.save(thumbs / thumb_name, quality=88)
        tile = Image.new("RGB", (tile_width, tile_height), "#efefef")
        tile.paste(thumb, ((tile_width - thumb.width) // 2, 48 + (275 - thumb.height) // 2))
        draw = ImageDraw.Draw(tile)
        draw.text((10, 7), f"#{number:03d} RULE REMOVED: no red pixel", fill="black")
        draw.text((10, 25), row["file_name"], fill="black")
        tiles.append(tile)
        original_url = (root / row["file_name"]).resolve().as_uri()
        entries.append(f'<article><a href="{html.escape(original_url, quote=True)}">'
                       f'<img src="thumbs/{thumb_name}" loading="lazy" alt="#{number:03d}"></a>'
                       f'<p>#{number:03d} · {html.escape(row["file_name"])}<br>'
                       '规则剔除：没有符合固定HSV定义的红色像素</p></article>')
    sheet_paths = []
    for start in range(0, len(tiles), 12):
        sheet = Image.new("RGB", (tile_width * 3, tile_height * 4), "white")
        for offset, tile in enumerate(tiles[start:start + 12]):
            sheet.paste(tile, ((offset % 3) * tile_width, (offset // 3) * tile_height))
        path = sheets / f"removed_sheet_{start // 12 + 1:02d}_{DATE}.png"
        sheet.save(path)
        sheet_paths.append(path.relative_to(run_root).as_posix())
    content = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
               '<meta name="viewport" content="width=device-width,initial-scale=1">'
               '<title>红色像素硬过滤：剔除图片审计</title><style>'
               'body{font-family:system-ui,sans-serif;margin:24px;background:#f7f7f7}'
               'main{display:grid;grid-template-columns:repeat(auto-fit,minmax(350px,1fr));gap:16px}'
               'article{background:white;padding:12px;border:1px solid #ddd}'
               'img{display:block;max-width:100%;height:275px;object-fit:contain;margin:auto}'
               'p{overflow-wrap:anywhere}h1{font-size:24px}</style>'
               f'<h1>固定规则剔除 {len(removed)} 张图片</h1>'
               '<p>基线：V_official T055，官方显示F1 0.6455。规则：OpenCV HSV H≤10或H≥170，S≥80、V≥80；'
               '整图没有任何符合条件的像素才剔除。这里没有人工真值判断，原图及原提交未修改。'
               '点击缩略图打开原图；展示缩略图不参与过滤。</p><main>' + ''.join(entries) + '</main></html>')
    path = gallery / f"removed_gallery_{DATE}.html"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(content)
    return {"html": path.relative_to(run_root).as_posix(), "sheets": sheet_paths,
            "thumbnails": len(tiles), "images_per_sheet": 12, "columns": 3, "rows": 4}


def execute(protocol, protocol_path, run_root):
    if protocol.get("rule") != RULE:
        raise ValueError("Protocol and implemented rule differ")
    run_root.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    started = now()
    try:
        frozen_source = source_binding()
        write_json(run_root / f"run_started_{DATE}.json", {
            "status": "RUNNING", "started_at_utc": started, "rule": RULE,
            "protocol_sha256": sha_file(protocol_path) if protocol_path else None,
            "source": frozen_source, "formal_pixels_read": False})
        baseline = load_json(protocol["baseline"]["path"], protocol["baseline"]["sha256"])
        manifest = load_json(protocol["manifest"]["path"], protocol["manifest"]["sha256"])
        records = validate_baseline(baseline, manifest)
        if len(baseline) != protocol["baseline"]["total_count"]:
            raise ValueError("Pinned total count differs")
        if sum(baseline.values()) != protocol["baseline"]["positive_count"]:
            raise ValueError("Pinned positive count differs")
        scores = read_scores(protocol.get("display_scores"), baseline)
        root = Path(protocol["images_root"])
        candidate = dict(baseline)
        rows = []
        cv2.setNumThreads(1)
        # The predeclared algorithm is applied once to all baseline positives.
        for number, name in enumerate(sorted(n for n, label in baseline.items() if label == 1), 1):
            rgb = load_verified_rgb(root, records[name])
            count = red_pixels_rgb(rgb)
            label = int(count >= 1)
            candidate[name] = label
            rows.append({"file_name": name, "image_sha256": records[name]["sha256"],
                         "red_pixels": count, "removed": int(label == 0), "baseline_label": 1,
                         "candidate_label": label, "old_visual_score": scores.get(name, ""),
                         "width": rgb.width, "height": rgb.height})
            if number % 100 == 0:
                print(f"processed {number}/{sum(baseline.values())}", flush=True)
        removed = [row for row in rows if row["removed"]]
        # Validate actual serialized candidate again; original zero members never change.
        validate_baseline(candidate, manifest)
        if any(candidate[name] != 0 for name, label in baseline.items() if label == 0):
            raise ValueError("Original zero label changed")
        out = run_root / "candidate"
        out.mkdir()
        candidate_path = out / protocol["candidate_file"]
        write_json(candidate_path, dict(sorted(candidate.items())))
        serialized = load_json(candidate_path)
        validate_baseline(serialized, manifest)
        if serialized != candidate:
            raise ValueError("Serialized result differs")
        write_csv(run_root / f"positive_pixels_{DATE}.csv", rows)
        write_csv(run_root / f"removed_images_{DATE}.csv", removed)
        write_json(run_root / f"removed_images_{DATE}.json", {
            "schema_version": 1, "count": len(removed), "records": removed,
            "not_ground_truth": True})
        gallery = export_gallery(run_root, root, records, removed)
        if source_binding() != frozen_source:
            raise ValueError("Source changed during run")
        artifacts = {path.relative_to(run_root).as_posix(): {
            "bytes": path.stat().st_size, "sha256": sha_file(path)}
            for path in sorted(run_root.rglob("*")) if path.is_file()}
        receipt = {
            "schema_version": 1, "scope": "red_pixel_veto_20261017", "status": "PENDING_R",
            "engineering_pass": True, "started_at_utc": started, "finished_at_utc": now(),
            "elapsed_seconds": time.monotonic() - start,
            "protocol": {"path": str(protocol_path) if protocol_path else None,
                         "sha256": sha_file(protocol_path) if protocol_path else None},
            "source": frozen_source,
            "inputs": {"baseline": protocol["baseline"], "manifest": protocol["manifest"],
                       "images_root": str(root), "display_scores": protocol.get("display_scores")},
            "environment": {"python": platform.python_version(), "platform": platform.platform(),
                            "Pillow": PIL.__version__, "opencv": cv2.__version__, "numpy": np.__version__},
            "rule": RULE, "processed_positive_images": len(rows), "count": len(candidate),
            "baseline_positive": sum(baseline.values()), "removed_count": len(removed),
            "candidate_positive": sum(candidate.values()),
            "candidate_negative": len(candidate) - sum(candidate.values()),
            "original_zero_unchanged": True, "gallery": gallery, "artifacts": artifacts,
            "gpu_used": False, "training_started": False, "platform_uploaded": False,
            "candidate_official_score_unknown": True,
            "no_manual_per_image_label_correction": True,
        }
        write_json(run_root / f"execution_receipt_{DATE}.json", receipt)
        print(json.dumps({key: receipt[key] for key in
              ("status", "processed_positive_images", "removed_count", "candidate_positive", "candidate_negative")}, ensure_ascii=False), flush=True)
        return receipt
    except Exception as exc:
        write_json(run_root / f"failure_{DATE}.json", {"status": "FAILED_PRESERVED", "at_utc": now(),
                   "error_type": type(exc).__name__, "error": str(exc)})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Run the pinned 20261017 protocol in a new directory")
    run.add_argument("--protocol", type=Path, required=True)
    run.add_argument("--run-root", type=Path, required=True)
    apply = sub.add_parser("apply", help="Same fixed rule for any integer result JSON + explicit image manifest")
    apply.add_argument("--baseline", type=Path, required=True)
    apply.add_argument("--manifest", type=Path, required=True)
    apply.add_argument("--images-root", type=Path, required=True)
    apply.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        protocol = load_json(args.protocol)
        execute(protocol, args.protocol, args.run_root)
    else:
        # This interface performs no prediction or threshold selection.
        baseline = load_json(args.baseline)
        manifest = load_json(args.manifest)
        validate_baseline(baseline, manifest)
        protocol = {"rule": RULE, "baseline": {"path": str(args.baseline),
                    "sha256": sha_file(args.baseline), "positive_count": sum(baseline.values()),
                    "total_count": len(baseline)},
                    "manifest": {"path": str(args.manifest), "sha256": sha_file(args.manifest)},
                    "images_root": str(args.images_root), "candidate_file": f"red_veto_result_{DATE}.json"}
        execute(protocol, None, args.run_root)
    return 0
