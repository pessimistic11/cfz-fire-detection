"""B: 历史 D 组 95 张固定前向。成员取自 C 的无标签清单，B 不接触火情真值。

输入：
  - C/historical_D/manifest_blind.jsonl（284 成员、路径、SHA、尺寸、来源组）
  - A_21视图分数_20261124.jsonl（p、最高分视图序号、21 个视图框，已冻结 SHA）
输出：
  - 每图每输入视图一行 JSONL；未触发写 status=not_triggered，284 张全覆盖
  - 回执：输入/输出哈希、行数、耗时、显存、失败
"""
import argparse
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import b_detector_20261124 as bd  # noqa: E402

FIRE_P_MIN = 0.55
EXPECTED_MEMBERS = 284
EXPECTED_TRIGGERED = 95
FROZEN_VIEW_CACHE_SHA256 = "3a7a6492acd3fae982cdefe74f1c51b797f3e76b6fa7db1ff45c444092111cec"


def load_manifest(path):
    """C 的无标签清单：只含身份、路径、尺寸与来源组。"""
    members = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            members.append({
                "image_id": record["image_id"],
                "image_sha256": record["image_sha256"],
                "relative_path": record["path"],
                "source_group": record.get("source_group"),
                "width": record.get("width"),
                "height": record.get("height"),
            })
    return members


def load_view_cache(path):
    rows = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            rows[record["id"]] = record
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--manifest", required=True, help="C 的无标签清单")
    parser.add_argument("--view-cache", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--overlays", action="store_true")
    args = parser.parse_args()

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    image_root = pathlib.Path(args.image_root)
    members = load_manifest(args.manifest)
    cache = load_view_cache(args.view_cache)

    cache_sha = bd.sha256_file(args.view_cache)
    if cache_sha != FROZEN_VIEW_CACHE_SHA256:
        raise SystemExit(f"视图缓存 SHA 不符: {cache_sha}")
    if len(members) != EXPECTED_MEMBERS:
        raise SystemExit(f"成员数 {len(members)} != {EXPECTED_MEMBERS}")
    ids = [item["image_id"] for item in members]
    if len(set(ids)) != len(ids):
        raise SystemExit("清单存在重复 image_id")
    missing = [item["image_id"] for item in members if item["image_id"] not in cache]
    if missing:
        raise SystemExit(f"视图缓存缺成员: {missing[:5]}")

    # 预检：图片 SHA、EXIF 校正尺寸必须同时对上清单与视图缓存
    for item in members:
        path = image_root / item["relative_path"]
        digest = bd.sha256_file(path)
        if digest != item["image_sha256"]:
            raise SystemExit(f"图片 SHA 不符 {item['image_id']}: {digest}")
        image = bd.load_rgb(path)
        actual = list(image.size)
        cached = cache[item["image_id"]]
        if actual != [cached["width"], cached["height"]]:
            raise SystemExit(f"尺寸不符视图缓存 {item['image_id']}: {actual} != "
                             f"[{cached['width']}, {cached['height']}]")
        if [item["width"], item["height"]] != [None, None] and actual != [item["width"], item["height"]]:
            raise SystemExit(f"尺寸不符清单 {item['image_id']}: {actual} != "
                             f"[{item['width']}, {item['height']}]")

    triggered, not_triggered = [], []
    for item in members:
        cached = cache[item["image_id"]]
        item["p"] = cached["score"]
        item["highest_view_index"] = bd.highest_view_index(cached["logits"])
        (triggered if cached["score"] >= FIRE_P_MIN else not_triggered).append(item)
    if len(triggered) != EXPECTED_TRIGGERED:
        raise SystemExit(f"触发数 {len(triggered)} != {EXPECTED_TRIGGERED}")

    detector = bd.Detector(args.model_dir)
    detector.reset_peak()
    journal_path = out_dir / "B_D组95检测框_20261124.jsonl"
    started_all = time.perf_counter()
    rows_written = 0
    failures = 0
    with journal_path.open("w", encoding="utf-8", newline="\n") as journal:
        for item in not_triggered:
            cached = cache[item["image_id"]]
            row = {
                "image_id": item["image_id"],
                "image_sha256": item["image_sha256"],
                "path": item["relative_path"],
                "source_group": item["source_group"],
                "width": cached["width"],
                "height": cached["height"],
                "p": item["p"],
                "highest_view_index": item["highest_view_index"],
                "whole_crop": [0, 0, cached["width"], cached["height"]],
                "context_crop": None,
                "view": None,
                "crop": None,
                "status": "not_triggered",
                "detections": [],
            }
            journal.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows_written += 1
        journal.flush()

        for order, item in enumerate(triggered, start=1):
            cached = cache[item["image_id"]]
            image = bd.load_rgb(image_root / item["relative_path"])
            width, height = image.size
            plans, highest_box, context = bd.plan_views(
                cached["boxes"], width, height, item["highest_view_index"])
            context_crop = None if len(plans) == 1 else [int(v) for v in context]
            view_rows = bd.run_image(detector, image, plans)
            for view_row in view_rows:
                if view_row["status"] != "ok":
                    failures += 1
                row = {
                    "image_id": item["image_id"],
                    "image_sha256": item["image_sha256"],
                    "path": item["relative_path"],
                    "source_group": item["source_group"],
                    "width": width,
                    "height": height,
                    "p": item["p"],
                    "highest_view_index": item["highest_view_index"],
                    "whole_crop": [0, 0, width, height],
                    "context_crop": context_crop,
                    "highest_view_box": [int(value) for value in highest_box],
                    "context_deduplicated": len(plans) == 1,
                }
                row.update(view_row)
                journal.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows_written += 1
            journal.flush()

            if args.overlays:
                import numpy as np
                cv2 = bd.ensure_opencv()
                canvas = np.array(image)[:, :, ::-1].copy()
                colors = {"light": (0, 200, 0), "flame": (0, 0, 255), "other": (128, 128, 128)}
                cv2.rectangle(canvas, (highest_box[0], highest_box[1]),
                              (highest_box[2] - 1, highest_box[3] - 1), (0, 255, 255), 1)
                if context_crop:
                    cv2.rectangle(canvas, (context_crop[0], context_crop[1]),
                                  (context_crop[2] - 1, context_crop[3] - 1), (255, 0, 0), 2)
                for view_row in view_rows:
                    for detection in view_row["detections"]:
                        box = detection["box"]
                        color = colors[detection["role"]]
                        cv2.rectangle(canvas, (int(box[0]), int(box[1])),
                                      (int(box[2]), int(box[3])), color, 1)
                        cv2.putText(canvas, f"{detection['text_label_norm']} "
                                            f"{detection['score']:.2f}",
                                    (int(box[0]) + 3, max(12, int(box[1]) - 4)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
                ok, buffer = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if not ok:
                    raise RuntimeError(f"叠图编码失败 {item['image_id']}")
                target = out_dir / "叠图" / f"{item['image_id']}_B光源叠图_20261124.jpg"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(buffer.tobytes())

            if order % 10 == 0 or order == len(triggered):
                print(f"[{order}/{len(triggered)}] {item['image_id']} p={item['p']:.4f} "
                      f"view={item['highest_view_index']} "
                      f"views={[v['view'] for v in view_rows]} "
                      f"light={sum(1 for v in view_rows for d in v['detections'] if d['role'] == 'light')} "
                      f"flame={sum(1 for v in view_rows for d in v['detections'] if d['role'] == 'flame')}",
                      flush=True)

    elapsed = time.perf_counter() - started_all
    receipt = {
        "script": pathlib.Path(__file__).name,
        "protocol": "A/protocol_20261124.json",
        "scope": "历史 D 组人工二元 284 张中的 95 张触发成员；B 不接触火情真值",
        "inputs": {
            "manifest": str(pathlib.Path(args.manifest)),
            "manifest_sha256": bd.sha256_file(args.manifest),
            "view_cache": str(pathlib.Path(args.view_cache)),
            "view_cache_sha256": cache_sha,
            "image_root": str(image_root),
        },
        "members": len(members),
        "triggered": len(triggered),
        "not_triggered": len(not_triggered),
        "precheck_failures": 0,
        "detect_failures": failures,
        "jsonl": str(journal_path),
        "jsonl_sha256": bd.sha256_file(journal_path),
        "jsonl_bytes": journal_path.stat().st_size,
        "jsonl_rows": rows_written,
        "seconds_total": round(elapsed, 3),
        "seconds_per_triggered_image": round(elapsed / len(triggered), 4),
        "peak_reserved_mib": round(detector.peak_reserved_mib(), 1),
        "detector_binding": bd.binding(args.model_dir),
        "code": {
            "b_detector_20261124.py": bd.sha256_file(HERE / "b_detector_20261124.py"),
            "b_run_d_group_20261124.py": bd.sha256_file(pathlib.Path(__file__)),
        },
        "overlays": bool(args.overlays),
    }
    receipt_path = out_dir / "B_D组95回执_20261124.json"
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    print(json.dumps({key: receipt[key] for key in
                      ("members", "triggered", "not_triggered", "jsonl_rows",
                       "detect_failures", "seconds_total", "peak_reserved_mib")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
