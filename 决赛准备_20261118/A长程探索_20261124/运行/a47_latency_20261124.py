"""A47: latency and recoverability check.

32 members: 12 triggered historical false positives, 12 low-score images, 4 extreme
aspect ratios, 4 grey thermal fires. For each: single-image 21-view forward timing.
For triggered members also the compression + rescore cost. Plus:
  * order reversal on 8 members (p must be bit-identical)
  * same-image rerun (p must be bit-identical)
  * peak reserved memory
"""
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path("F:/AI/决赛准备_20261118")
LONG = ROOT / "A长程探索_20261124"
REPORT = LONG / "报告"
PACKAGE = ROOT / "打榜最高版候选_20261124/提交材料_20261118"
RULE = ROOT / "三路免训练实验_20261124/A_高光压缩/scripts/a20_highlight_rule_20261124.py"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    matrix = load_module("a41", LONG / "运行" / "a41_scheme_matrix_20261124.py")
    rule = matrix.load_rule()
    members, root, _ = matrix.load_group("study1200")
    cache = {row["id"]: row for row in matrix.read_jsonl(
        ROOT / "多尺度视图复核_20261124/A_视图分数/out/A_21视图分数_20261124.jsonl")}
    by_id = {member["id"]: member for member in members}

    triggered = [image_id for image_id in
                 ("D063", "D373", "D375", "D424", "D562", "D680", "D685", "D701",
                  "R036", "R077", "R131", "D057")]
    low_score = [image_id for image_id, row in cache.items()
                 if row["score"] < 0.01][:12]
    aspect = sorted(cache, key=lambda i: abs(math.log10(
        cache[i]["width"] / cache[i]["height"])), reverse=True)[:4]
    flame = matrix.load_group("batch12")
    flame_members = {member["id"]: member for member in flame[0]}

    sys.path.insert(0, str(PACKAGE / "01-代码"))
    from visual_inference_20261118 import VisualInference, preprocess, view_boxes
    import torch
    engine = VisualInference(PACKAGE / "02-权重")

    def score(image):
        boxes = view_boxes(*image.size)
        logits = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, len(boxes), 8):
                pixels = torch.from_numpy(np.stack(
                    [preprocess(image, box) for box in boxes[start:start + 8]])).cuda()
                logits.extend(engine.model(pixels).float().cpu().tolist())
        maximum = max(logits)
        return (1 / (1 + math.exp(-maximum)) if maximum >= 0
                else math.exp(maximum) / (1 + math.exp(maximum)))

    times, rows = [], []
    for image_id in triggered + low_score + aspect:
        member = by_id[image_id]
        with Image.open(root / member["path"], formats=["JPEG", "PNG"]) as handle:
            image = ImageOps.exif_transpose(handle).convert("RGB")
        started = time.perf_counter()
        p = score(image)
        elapsed = time.perf_counter() - started
        times.append(elapsed)
        rows.append({"member": image_id, "class": ("triggered" if image_id in triggered
                                                   else "low_score" if image_id in low_score
                                                   else "extreme_aspect"),
                     "width": image.size[0], "height": image.size[1],
                     "p": p, "seconds": round(elapsed, 3)})
    for image_id in ("M05", "M06", "M07", "M08"):
        member = flame_members[image_id]
        with Image.open(flame[1] / member["path"], formats=["JPEG", "PNG"]) as handle:
            image = ImageOps.exif_transpose(handle).convert("RGB")
        started = time.perf_counter()
        p = score(image)
        elapsed = time.perf_counter() - started
        times.append(elapsed)
        rows.append({"member": image_id, "class": "grey_fire", "width": image.size[0],
                     "height": image.size[1], "p": p, "seconds": round(elapsed, 3)})

    # trigger extra cost on one member
    image_id = "D063"
    member = by_id[image_id]
    with Image.open(root / member["path"], formats=["JPEG", "PNG"]) as handle:
        image = ImageOps.exif_transpose(handle).convert("RGB")
    started = time.perf_counter()
    compressed, _ = rule.tonemap(image)
    p_original = score(image)
    p_compressed = score(compressed)
    trigger_extra = time.perf_counter() - started

    # order reversal and rerun on 8 members
    order_check = []
    subset = triggered[:4] + low_score[:4]
    first = {}
    for image_id in subset:
        member = by_id[image_id]
        with Image.open(root / member["path"], formats=["JPEG", "PNG"]) as handle:
            image = ImageOps.exif_transpose(handle).convert("RGB")
        first[image_id] = score(image)
    for image_id in reversed(subset):
        member = by_id[image_id]
        with Image.open(root / member["path"], formats=["JPEG", "PNG"]) as handle:
            image = ImageOps.exif_transpose(handle).convert("RGB")
        again = score(image)
        order_check.append({"member": image_id, "same": again == first[image_id]})
    rerun = []
    for image_id in subset[:3]:
        member = by_id[image_id]
        with Image.open(root / member["path"], formats=["JPEG", "PNG"]) as handle:
            image = ImageOps.exif_transpose(handle).convert("RGB")
        a = score(image); b = score(image)
        rerun.append({"member": image_id, "same": a == b})

    ordered = sorted(times)
    receipt = {
        "script": "a47_latency_20261124.py",
        "members": len(rows),
        "classes": {name: sum(1 for row in rows if row["class"] == name)
                    for name in {row["class"] for row in rows}},
        "single_forward_seconds": {
            "p50": round(ordered[len(ordered) // 2], 3),
            "p95": round(ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))], 3),
            "min": round(ordered[0], 3), "max": round(ordered[-1], 3),
            "directory_total": round(sum(times), 3)},
        "trigger_extra_seconds": round(trigger_extra, 3),
        "trigger_extra_note": "one tonemap + two forwards (original and compressed) on D063",
        "peak_cuda_reserved_mib": round(engine.peak_reserved_mib(), 1),
        "order_reversal_identical": all(item["same"] for item in order_check),
        "rerun_identical": all(item["same"] for item in rerun),
        "order_checks": order_check, "rerun_checks": rerun,
        "rows": rows,
    }
    (REPORT / "A_延迟与可恢复性_20261124.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: receipt[key] for key in
                      ("members", "classes", "single_forward_seconds",
                       "trigger_extra_seconds", "peak_cuda_reserved_mib",
                       "order_reversal_identical", "rerun_identical")}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
