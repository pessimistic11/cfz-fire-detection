"""B: 工程冒烟。官方训练图（任务书允许用于工程烟测），不看标签。

每张图走生产路径：V_official 21 视图定最高分视图 → 整图 + 上下文裁剪 → 检测器。
输出逐图 JSONL、叠图、耗时与显存回执。
"""
import argparse
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import b_detector_20261124 as bd  # noqa: E402

DEFAULT_PACKAGE = pathlib.Path(
    "F:/AI/决赛准备_20261118/打榜最高版候选_20261124/提交材料_20261118")


def score_views(model, image):
    """复刻冻结前向，返回 21 个原始 logit 与视图框。"""
    import numpy as np
    from visual_inference_20261118 import preprocess, view_boxes

    width, height = image.size
    boxes = view_boxes(width, height)
    torch = model.torch
    logits = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(boxes), 8):
            pixels = torch.from_numpy(
                np.stack([preprocess(image, box) for box in boxes[start:start + 8]])).cuda()
            logits.extend(model.model(pixels).float().cpu().tolist())
    if len(logits) != 21 or not all(isinstance(value, float) and value == value and abs(value) != float("inf")
                                    for value in logits):
        raise ValueError("视图分数无效")
    return boxes, logits


def draw_overlay(image, whole_row, context_row, highest_box, out_path):
    """整图真彩上画：最高分视图框、上下文框、两视图的光源与火焰框。"""
    import numpy as np
    cv2 = bd.ensure_opencv()

    canvas = np.array(image)[:, :, ::-1].copy()  # RGB -> BGR

    def put(text, x, y, color):
        cv2.putText(canvas, text, (int(x) + 3, max(12, int(y) - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, text, (int(x) + 3, max(12, int(y) - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    colors_whole = {"light": (0, 200, 0), "flame": (0, 0, 255), "other": (128, 128, 128)}
    colors_context = {"light": (255, 255, 0), "flame": (255, 0, 255), "other": (160, 160, 160)}

    cv2.rectangle(canvas, (highest_box[0], highest_box[1]),
                  (highest_box[2] - 1, highest_box[3] - 1), (0, 255, 255), 1)
    put(f"highest view {highest_box}", highest_box[0], highest_box[1], (0, 255, 255))

    if context_row is not None:
        crop = context_row["crop"]
        cv2.rectangle(canvas, (crop[0], crop[1]), (crop[2] - 1, crop[3] - 1), (255, 0, 0), 2)
        put("context crop", crop[0], crop[3], (255, 0, 0))

    for row, colors, thickness in ((whole_row, colors_whole, 2),
                                   (context_row, colors_context, 1)):
        if not row:
            continue
        for detection in row["detections"]:
            box = detection["box"]
            color = colors[detection["role"]]
            cv2.rectangle(canvas, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])),
                          color, thickness)
            put(f"{detection['text_label_norm']} {detection['score']:.2f}", box[0], box[1], color)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # cv2.imwrite 在 Windows 无法写非 ASCII 路径，改用 imencode。
    ok, buffer = cv2.imencode(".png", canvas, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    if not ok:
        raise RuntimeError(f"PNG 编码失败: {out_path}")
    out_path.write_bytes(buffer.tobytes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", default=str(DEFAULT_PACKAGE))
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--images", required=True, help="冒烟图片所在目录")
    parser.add_argument("--list", required=True, help="图片文件名清单，每行一个")
    parser.add_argument("--out", required=True, help="输出目录")
    args = parser.parse_args()

    package = pathlib.Path(args.package)
    code_dir = package / "01-代码"
    weights = package / "02-权重"
    sys.path.insert(0, str(code_dir))
    from visual_inference_20261118 import VisualInference

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    image_root = pathlib.Path(args.images)
    names = [line.strip() for line in pathlib.Path(args.list).read_text(encoding="utf-8").splitlines()
             if line.strip()]

    import torch
    started = time.perf_counter()
    visual = VisualInference(weights)
    visual_init = time.perf_counter() - started
    started = time.perf_counter()
    detector = bd.Detector(args.model_dir)
    detector_init = time.perf_counter() - started

    detector.reset_peak()
    rows = []
    journal_path = out_dir / "B_冒烟逐图_20261124.jsonl"
    order = 0
    with journal_path.open("w", encoding="utf-8", newline="\n") as journal:
        for name in names:
            order += 1
            path = image_root / name
            image_sha = bd.sha256_file(path)
            image = bd.load_rgb(path)
            width, height = image.size

            started = time.perf_counter()
            boxes, logits = score_views(visual, image)
            visual_seconds = time.perf_counter() - started
            maximum = max(logits)
            score = 1 / (1 + torch.exp(-torch.tensor(maximum, dtype=torch.float64))).item()
            index = logits.index(maximum)

            plans, highest_box, context = bd.plan_views(boxes, width, height, index)
            row = {
                "order": order,
                "image_name": name,
                "image_path": str(path),
                "image_sha256": image_sha,
                "width": width,
                "height": height,
                "visual_init_seconds": round(visual_init, 3),
                "detector_init_seconds": round(detector_init, 3),
                "visual_seconds": round(visual_seconds, 4),
                "logits": logits,
                "max_logit": maximum,
                "p": score,
                "highest_view_index": index,
                "highest_view_box": [int(value) for value in highest_box],
                "context_crop": [int(value) for value in context],
                "context_deduplicated": len(plans) == 1,
                "views": [],
            }

            started = time.perf_counter()
            for view_name, crop in plans:
                view_rows = bd.run_image(detector, image, [(view_name, crop)])
                row["views"].extend(view_rows)
            row["detect_seconds_total"] = round(time.perf_counter() - started, 4)
            row["detect_seconds_by_view"] = {item["view"]: item["seconds"] for item in row["views"]}
            row["peak_reserved_mib_to_date"] = round(detector.peak_reserved_mib(), 1)

            whole = next((item for item in row["views"] if item["view"] == bd.VIEW_WHOLE), None)
            context_row = next((item for item in row["views"] if item["view"] == bd.VIEW_CONTEXT), None)
            draw_overlay(image, whole, context_row, highest_box,
                         out_dir / "叠图" / f"{path.stem}_B光源叠图_20261124.png")

            journal.write(json.dumps(row, ensure_ascii=False) + "\n")
            journal.flush()
            rows.append(row)
            print(f"[{order}/{len(names)}] {name} size={width}x{height} p={score:.6g} "
                  f"view={index} views={[v['view'] for v in row['views']]} "
                  f"detect={row['detect_seconds_total']:.2f}s "
                  f"light={sum(1 for v in row['views'] for d in v['detections'] if d['role'] == 'light')} "
                  f"flame={sum(1 for v in row['views'] for d in v['detections'] if d['role'] == 'flame')}",
                  flush=True)

    receipt = {
        "script": pathlib.Path(__file__).name,
        "purpose": "R0 工程冒烟：官方训练图上的真实光源定位、坐标回映、耗时与显存",
        "data_scope": "官方训练图（工程烟测，非 D/R/自测200，不参与指标）",
        "package": str(package),
        "code_sha256": {
            "visual_inference_20261118.py": bd.sha256_file(code_dir / "visual_inference_20261118.py"),
            "b_detector_20261124.py": bd.sha256_file(HERE / "b_detector_20261124.py"),
            "b_smoke_20261124.py": bd.sha256_file(pathlib.Path(__file__)),
        },
        "weights_sha256": {
            "pack_config.json": bd.sha256_file(weights / "pack_config.json"),
            "models/FINAL_VISUAL/last.pt": bd.sha256_file(weights / "models/FINAL_VISUAL/last.pt"),
            "vision_weights/model.safetensors": bd.sha256_file(weights / "vision_weights/model.safetensors"),
            "vision_weights/config.json": bd.sha256_file(weights / "vision_weights/config.json"),
        },
        "detector_binding": bd.binding(args.model_dir),
        "images": len(rows),
        "journal": str(journal_path),
        "journal_sha256": bd.sha256_file(journal_path),
        "visual_init_seconds": round(visual_init, 3),
        "detector_init_seconds": round(detector_init, 3),
        "visual_seconds_sum": round(sum(row["visual_seconds"] for row in rows), 3),
        "visual_seconds_mean": round(sum(row["visual_seconds"] for row in rows) / len(rows), 4),
        "detect_seconds_sum": round(sum(row["detect_seconds_total"] for row in rows), 3),
        "detect_seconds_mean": round(sum(row["detect_seconds_total"] for row in rows) / len(rows), 4),
        "detect_seconds_by_view": {},
        "peak_reserved_mib": round(detector.peak_reserved_mib(), 1),
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "gpu": torch.cuda.get_device_name(0),
        },
        "failures": sum(1 for row in rows for view in row["views"] if view["status"] != "ok"),
    }
    for view_name in (bd.VIEW_WHOLE, bd.VIEW_CONTEXT):
        values = [view["seconds"] for row in rows for view in row["views"] if view["view"] == view_name]
        if values:
            receipt["detect_seconds_by_view"][view_name] = {
                "count": len(values),
                "sum": round(sum(values), 3),
                "mean": round(sum(values) / len(values), 4),
            }
    receipt_path = out_dir / "B_冒烟回执_20261124.json"
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: receipt[key] for key in
                      ("images", "visual_seconds_mean", "detect_seconds_mean",
                       "detect_seconds_by_view", "peak_reserved_mib", "failures")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
