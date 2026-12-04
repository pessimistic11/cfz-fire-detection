"""B: 按无标签清单做固定前向。清单可来自 C，也可来自其他有权素材。

与 D 组路径一致，但 21 视图分数现算（无缓存），因此同时验证生产入口：
EXIF 校正 → 21 视图 → 最高分视图 → 整图 + 上下文 → 检测器。
"""
import argparse
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import b_detector_20261124 as bd  # noqa: E402
from b_smoke_20261124 import score_views  # noqa: E402

FIRE_P_MIN = 0.55
DEFAULT_PACKAGE = pathlib.Path(
    "F:/AI/决赛准备_20261118/打榜最高版候选_20261124/提交材料_20261118")


def load_manifest(path):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", default=str(DEFAULT_PACKAGE))
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--overlays", action="store_true")
    args = parser.parse_args()

    package = pathlib.Path(args.package)
    sys.path.insert(0, str(package / "01-代码"))
    from visual_inference_20261118 import VisualInference

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    image_root = pathlib.Path(args.image_root)
    members = load_manifest(args.manifest)
    ids = [item["image_id"] for item in members]
    if len(set(ids)) != len(ids):
        raise SystemExit("清单存在重复 image_id")

    started = time.perf_counter()
    visual = VisualInference(package / "02-权重")
    visual_init = time.perf_counter() - started
    detector = bd.Detector(args.model_dir)
    detector.reset_peak()

    journal_path = out_dir / "B_清单前向检测框_20261124.jsonl"
    started_all = time.perf_counter()
    rows_written = 0
    failures = 0
    triggered = 0
    with journal_path.open("w", encoding="utf-8", newline="\n") as journal:
        for order, item in enumerate(members, start=1):
            path = image_root / item["relative_path"]
            digest = bd.sha256_file(path)
            if digest != item["image_sha256"]:
                raise SystemExit(f"图片 SHA 不符 {item['image_id']}: {digest}")
            image = bd.load_rgb(path)
            width, height = image.size
            if item["width"] is not None and [item["width"], item["height"]] != [width, height]:
                raise SystemExit(f"尺寸不符清单 {item['image_id']}: "
                                 f"{[width, height]} != {[item['width'], item['height']]}")

            boxes, logits = score_views(visual, image)
            maximum = max(logits)
            import math
            score = (1 / (1 + math.exp(-maximum)) if maximum >= 0
                     else math.exp(maximum) / (1 + math.exp(maximum)))
            index = logits.index(maximum)
            base = {
                "image_id": item["image_id"],
                "image_sha256": item["image_sha256"],
                "path": item["relative_path"],
                "source_group": item["source_group"],
                "width": width,
                "height": height,
                "p": score,
                "logits": logits,
                "highest_view_index": index,
            }
            if score < FIRE_P_MIN:
                base.update({"whole_crop": [0, 0, width, height], "context_crop": None,
                             "view": None, "crop": None, "status": "not_triggered",
                             "detections": []})
                journal.write(json.dumps(base, ensure_ascii=False) + "\n")
                rows_written += 1
                journal.flush()
                continue

            triggered += 1
            plans, highest_box, context = bd.plan_views(boxes, width, height, index)
            context_crop = None if len(plans) == 1 else [int(v) for v in context]
            view_rows = bd.run_image(detector, image, plans)
            for view_row in view_rows:
                if view_row["status"] != "ok":
                    failures += 1
                row = dict(base)
                row.update({
                    "whole_crop": [0, 0, width, height],
                    "context_crop": context_crop,
                    "highest_view_box": [int(value) for value in highest_box],
                    "context_deduplicated": len(plans) == 1,
                })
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

            if order % 10 == 0 or order == len(members):
                print(f"[{order}/{len(members)}] {item['image_id']} p={score:.4f} "
                      f"view={index} views={[v['view'] for v in view_rows]}", flush=True)

    elapsed = time.perf_counter() - started_all
    receipt = {
        "script": pathlib.Path(__file__).name,
        "purpose": "按 C 无标签清单做固定前向；21 视图现算，无缓存",
        "inputs": {
            "manifest": str(pathlib.Path(args.manifest)),
            "manifest_sha256": bd.sha256_file(args.manifest),
            "image_root": str(image_root),
            "package": str(package),
        },
        "members": len(members),
        "triggered": triggered,
        "not_triggered": len(members) - triggered,
        "detect_failures": failures,
        "jsonl": str(journal_path),
        "jsonl_sha256": bd.sha256_file(journal_path),
        "jsonl_rows": rows_written,
        "visual_init_seconds": round(visual_init, 3),
        "seconds_total": round(elapsed, 3),
        "seconds_per_member": round(elapsed / len(members), 4),
        "peak_reserved_mib": round(detector.peak_reserved_mib(), 1),
        "detector_binding": bd.binding(args.model_dir),
        "code": {
            "b_detector_20261124.py": bd.sha256_file(HERE / "b_detector_20261124.py"),
            "b_smoke_20261124.py": bd.sha256_file(HERE / "b_smoke_20261124.py"),
            "b_run_manifest_20261124.py": bd.sha256_file(pathlib.Path(__file__)),
            "visual_inference_20261118.py": bd.sha256_file(
                package / "01-代码" / "visual_inference_20261118.py"),
        },
        "overlays": bool(args.overlays),
    }
    (out_dir / "B_清单前向回执_20261124.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: receipt[key] for key in
                      ("members", "triggered", "jsonl_rows", "detect_failures",
                       "seconds_total", "peak_reserved_mib")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
