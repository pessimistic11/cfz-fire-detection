"""B: 局部复查运行器。只读身份、基准撤回与几何证据，不读火情标签。

流程：起点图 → 已匹配亮斑合并外接矩形 → 工作区四向裁剪 → 冻结 V_official 21 视图评分
→ 任一 >=0.55 恢复原告警。无有效裁剪时保留原告警并单列 local_insufficient。
"""
import argparse
import json
import math
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
B_ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import b_local_rules_20261124 as rules  # noqa: E402

PACKAGE = pathlib.Path("F:/AI/决赛准备_20261118/打榜最高版候选_20261124/提交材料_20261118")
IMAGE_ROOT = {
    "historical_D": pathlib.Path("F:/AI/离线火情规则研究_1200张_20261123"),
    "independent_49": pathlib.Path("F:/AI/决赛准备_20261118/光源定位复判实施_20261124/C/independent_01"),
}
BASELINE = {
    "historical_D": B_ROOT / "02_基准重现" / "B_基准重现_historical_D_20261124.jsonl",
    "independent_49": B_ROOT / "02_基准重现" / "B_基准重现_independent_49_20261124.jsonl",
}


def sha256_file(path):
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_baseline(path):
    rows = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            rows[record["image_id"]] = record
    return rows


def score_crop(model, image):
    """对一张裁剪做完整 21 视图评分，返回 (p, logits, boxes)。"""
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
    if len(logits) != 21 or not all(math.isfinite(value) for value in logits):
        raise ValueError("局部视图分数无效")
    highest = logits.index(max(logits))
    return rules.probability(logits[highest]), logits, boxes, highest


def draw_overlay(image, rect, workspace, crops, scores, out_path):
    import numpy as np
    cv2 = _ensure_cv2()
    canvas = np.array(image)[:, :, ::-1].copy()
    cv2.rectangle(canvas, (workspace[0], workspace[1]), (workspace[2] - 1, workspace[3] - 1),
                  (255, 0, 0), 2)
    cv2.rectangle(canvas, (rect[0], rect[1]), (rect[2] - 1, rect[3] - 1), (0, 255, 255), 2)
    palette = {"left": (0, 200, 0), "right": (0, 128, 255), "top": (255, 0, 255),
               "bottom": (128, 255, 0)}
    score_by_side = {item["side"]: item["p_local"] for item in scores}
    for crop in crops:
        box = crop["box"]
        color = palette.get(crop["side"], (200, 200, 200))
        p_value = score_by_side.get(crop["side"])
        thickness = 3 if p_value is not None and p_value >= rules.FIRE_P_MIN else 1
        cv2.rectangle(canvas, (box[0], box[1]), (box[2] - 1, box[3] - 1), color, thickness)
        label = f"{crop['side']}" + (f" p={p_value:.3f}" if p_value is not None else "")
        cv2.putText(canvas, label, (box[0] + 4, max(14, box[1] + 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    ok, buffer = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise RuntimeError(f"叠图编码失败 {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(buffer.tobytes())


def _ensure_cv2():
    import sys as _sys
    shadow = pathlib.Path("F:/AI/决赛准备_20261118/打榜最高版候选_20261124/验收环境_opencv_20261124")
    if str(shadow) not in _sys.path:
        _sys.path.insert(0, str(shadow))
    import cv2
    return cv2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", required=True, choices=sorted(IMAGE_ROOT))
    parser.add_argument("--out", required=True)
    parser.add_argument("--ids", help="只跑指定 image_id，逗号分隔（R0 小样）")
    parser.add_argument("--overlays", action="store_true")
    args = parser.parse_args()

    group = args.group
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    baseline = load_baseline(BASELINE[group])
    start_set = [record for record in baseline.values()
                 if record["baseline_visual"] == 1 and record["light_only_reproduced"] == 0]
    start_set.sort(key=lambda item: item["image_id"])
    if args.ids:
        wanted = {value.strip() for value in args.ids.split(",") if value.strip()}
        missing = wanted - {item["image_id"] for item in start_set}
        if missing:
            raise SystemExit(f"不在起点集合: {sorted(missing)}")
        start_set = [item for item in start_set if item["image_id"] in wanted]

    sys.path.insert(0, str(PACKAGE / "01-代码"))
    from visual_inference_20261118 import VisualInference
    from PIL import ImageOps

    started = time.perf_counter()
    model = VisualInference(PACKAGE / "02-权重")
    init_seconds = time.perf_counter() - started

    import numpy as np
    from PIL import Image

    journal = out_dir / "B_局部配对结果_20261124.jsonl"
    started_all = time.perf_counter()
    rows = []
    with journal.open("w", encoding="utf-8", newline="\n") as handle:
        for order, record in enumerate(start_set, start=1):
            image_id = record["image_id"]
            path = IMAGE_ROOT[group] / record["path"]
            digest = sha256_file(path)
            if digest != record["image_sha256"]:
                raise SystemExit(f"{image_id} SHA 不符")
            with Image.open(path, formats=["JPEG", "PNG"]) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            width, height = image.size

            rect = rules.merge_boxes(record["matched_component_boxes"])
            workspace = rules.workspace_of(record["highest_view_box"], record["context_crop"],
                                           width, height)
            crops, dropped = rules.peripheral_crops(rect, workspace, width, height)
            scores = []
            for crop in crops:
                left, top, right, bottom = crop["box"]
                sub = image.crop((left, top, right, bottom))
                p_local, logits, _boxes, highest = score_crop(model, sub)
                scores.append({
                    "side": crop["side"],
                    "box": crop["box"],
                    "p_local": p_local,
                    "logit_max": max(logits),
                    "highest_view_index": highest,
                })

            candidate, stage_status, reason = rules.decide(scores)
            row = {
                "image_id": image_id,
                "image_sha256": digest,
                "source_group": record["source_group"],
                "p_original": record["p"],
                "stage_status": stage_status,
                "baseline_prediction": 0,
                "candidate_prediction": candidate,
                "reason": reason,
                "matched_component_boxes": record["matched_component_boxes"],
                "matched_component_rect": rect,
                "highest_view_index": record["highest_view_index"],
                "highest_view_box": record["highest_view_box"],
                "context_crop": record["context_crop"],
                "workspace": workspace,
                "rect_workspace_area_ratio": round(
                    (rect[2] - rect[0]) * (rect[3] - rect[1])
                    / max(1, (workspace[2] - workspace[0]) * (workspace[3] - workspace[1])), 6),
                "crops_kept": scores,
                "crops_dropped": dropped,
                "max_local_p": max((item["p_local"] for item in scores), default=None),
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            rows.append(row)
            if args.overlays:
                draw_overlay(image, rect, workspace, crops, scores,
                             out_dir / "叠图" / f"{image_id}_B局部复查_20261124.jpg")
            print(f"[{order}/{len(start_set)}] {image_id} rect={rect} ws={workspace} "
                  f"crops={[c['side'] for c in crops]} "
                  f"scores={[round(s['p_local'], 4) for s in scores]} -> {stage_status}",
                  flush=True)

    elapsed = time.perf_counter() - started_all
    receipt = {
        "script": pathlib.Path(__file__).name,
        "group": group,
        "protocol": rules.protocol_record(),
        "inputs": {
            "baseline": str(BASELINE[group]),
            "baseline_sha256": sha256_file(BASELINE[group]),
            "package": str(PACKAGE),
            "visual_inference_sha256": sha256_file(PACKAGE / "01-代码" / "visual_inference_20261118.py"),
            "vision_weights_sha256": sha256_file(PACKAGE / "02-权重" / "vision_weights" / "model.safetensors"),
            "head_weights_sha256": sha256_file(PACKAGE / "02-权重" / "models" / "FINAL_VISUAL" / "last.pt"),
        },
        "code": {
            "b_local_rules_20261124.py": sha256_file(HERE / "b_local_rules_20261124.py"),
            "b_local_run_20261124.py": sha256_file(pathlib.Path(__file__)),
        },
        "members": len(rows),
        "init_seconds": round(init_seconds, 3),
        "peak_reserved_mib": round(model.peak_reserved_mib(), 1),
        "seconds_total": round(elapsed, 3),
        "seconds_per_image": round(elapsed / max(1, len(rows)), 4),
        "counts_by_stage": {status: sum(1 for row in rows if row["stage_status"] == status)
                            for status in ("rescued_by_local", "kept_retracted", "local_insufficient")},
        "crops_total": sum(len(row["crops_kept"]) for row in rows),
        "crops_dropped_total": sum(len(row["crops_dropped"]) for row in rows),
        "journal": str(journal),
        "journal_sha256": sha256_file(journal),
        "labels_read": False,
    }
    (out_dir / "B_局部运行回执_20261124.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: receipt[key] for key in
                      ("members", "counts_by_stage", "crops_total",
                       "seconds_total", "seconds_per_image")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
