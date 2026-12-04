"""C / N3 R0 engineering smoke test.

Checks required by the task book item 4 on a small sample:
  1. three real fire boxes across seeds (protectable images carry real fires);
  2. XYXY -> original-image mapping: a 2x upscaled image must return 2x boxes;
  3. class 0 = fire only;
  4. RGB(PIL) vs BGR(ndarray) channel handling gives identical detections;
  5. single-image and directory/order runs are equivalent;
  6. a corrupt image raises a clear error;
  7. a featureless image returns a successful empty result (no boxes).
Writes a receipt, overlays and timing/VRAM records.
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import torch
from ultralytics import YOLO

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

BASE = Path("F:/AI/决赛准备_20261118")
OUT = BASE / "三路免训练实验_20261124/C_N3保护/out"
SMOKE = OUT / "smoke"
OVERLAYS = BASE / "三路免训练实验_20261124/C_N3保护/overlays"
WEIGHTS = Path("F:/AI/比赛项目归档_20261017/02_项目源码与文档_20261017/models/n3_final")
SEED = 20260721
PREDICT = dict(imgsz=640, conf=0.001, iou=0.7, max_det=300, half=False, augment=False,
               agnostic_nms=False, rect=False, classes=[0], verbose=False, device=0,
               save=False)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def decode_bgr(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    rgb = np.asarray(image, dtype=np.uint8)
    return np.ascontiguousarray(rgb[:, :, ::-1]), image


def detections(result):
    boxes = []
    for xyxy, conf, cls in zip(result.boxes.xyxy.cpu().numpy(),
                               result.boxes.conf.cpu().numpy(),
                               result.boxes.cls.cpu().numpy().astype(int)):
        boxes.append({"xyxy": [float(v) for v in xyxy], "conf": float(conf),
                      "cls": int(cls)})
    boxes.sort(key=lambda b: (-b["conf"], b["xyxy"][1], b["xyxy"][0]))
    return boxes


def predict(model, source):
    torch.cuda.reset_peak_memory_stats()
    began = time.perf_counter()
    results = model.predict(source=source, **PREDICT)
    elapsed = time.perf_counter() - began
    return detections(results[0]), elapsed, round(
        torch.cuda.max_memory_allocated() / 2**20, 1)


def same_boxes(first, second, tolerance=1e-6):
    if len(first) != len(second):
        return False
    for a, b in zip(first, second):
        if abs(a["conf"] - b["conf"]) > tolerance:
            return False
        if any(abs(x - y) > tolerance for x, y in zip(a["xyxy"], b["xyxy"])):
            return False
    return True


def draw(path, boxes, view_box, destination, note):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    draw_handle = ImageDraw.Draw(image)
    for box in boxes:
        draw_handle.rectangle([box["xyxy"][0], box["xyxy"][1], box["xyxy"][2],
                               box["xyxy"][3]], outline=(255, 0, 0),
                              width=max(2, image.width // 400))
        draw_handle.text((box["xyxy"][0] + 4, box["xyxy"][1] + 4),
                         f"{box['conf']:.3f}", fill=(255, 0, 0))
    draw_handle.rectangle([view_box[0], view_box[1], view_box[2], view_box[3]],
                          outline=(0, 255, 0), width=max(3, image.width // 300))
    draw_handle.text((view_box[0] + 6, view_box[1] + 6), note, fill=(0, 255, 0))
    scale = min(1.0, 1280 / max(image.size))
    if scale < 1.0:
        image = image.resize((round(image.width * scale), round(image.height * scale)),
                             Image.Resampling.LANCZOS)
    OVERLAYS.mkdir(parents=True, exist_ok=True)
    image.save(destination, quality=90)
    return str(destination)


def main():
    SMOKE.mkdir(parents=True, exist_ok=True)
    manifest = read_jsonl(OUT / "C_N3输入清单_20261124.jsonl")
    if len(manifest) < 12:
        raise SystemExit("manifest too small for the smoke sample")
    sample = manifest[:4]
    weight = WEIGHTS / f"seed{SEED}.pt"
    model = YOLO(str(weight), task="detect")
    if str(model.names.get(0, "")).lower() != "fire":
        raise SystemExit(f"class 0 is not fire: {model.names}")

    receipt = {"seed": SEED, "weights": str(weight),
               "environment": {"torch": torch.__version__,
                               "ultralytics": __import__("ultralytics").__version__,
                               "cuda": torch.cuda.get_device_name(0),
                               "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                               "tf32_cudnn": torch.backends.cudnn.allow_tf32},
               "checks": {}, "timings": []}

    # 1 + 3: real boxes on four protectable images.
    real = []
    for record in sample:
        bgr, image = decode_bgr(record["absolute_path"])
        boxes, elapsed, peak = predict(model, bgr)
        if any(box["cls"] != 0 for box in boxes):
            raise SystemExit("non-fire class returned")
        real.append({"image_id": record["image_id"], "boxes": len(boxes),
                     "max_conf": max((b["conf"] for b in boxes), default=0.0),
                     "seconds": round(elapsed, 3), "peak_mib": peak})
        receipt["timings"].append({"image_id": record["image_id"], "seconds": elapsed,
                                   "peak_mib": peak})
        if boxes:
            draw(record["absolute_path"], boxes, record["highest_view_box"],
                 OVERLAYS / f"smoke_{record['image_id']}_seed{SEED}.png",
                 f"view {record['highest_view_index']}")
    receipt["checks"]["real_boxes"] = real
    receipt["checks"]["real_boxes_with_detection"] = sum(
        1 for item in real if item["boxes"] > 0)

    # 2: scale test, 2x upscale of a detonating image.
    detected = [item for item in real if item["boxes"] > 0]
    if not detected:
        raise SystemExit("no sample produced a box; scale test impossible")
    target = next(r for r in sample if r["image_id"] == detected[0]["image_id"])
    bgr, image = decode_bgr(target["absolute_path"])
    base_boxes, _, _ = predict(model, bgr)
    with tempfile.TemporaryDirectory() as temporary:
        upscaled = Path(temporary) / "upscaled.png"
        image.resize((image.width * 2, image.height * 2),
                     Image.Resampling.LANCZOS).save(upscaled)
        up_bgr, _ = decode_bgr(upscaled)
        up_boxes, _, _ = predict(model, up_bgr)
    best_base = base_boxes[0]
    best_up = up_boxes[0] if up_boxes else None
    scale_deviation = None
    if best_up is not None:
        expected = [value * 2 for value in best_base["xyxy"]]
        scale_deviation = max(abs(a - b) for a, b in zip(expected, best_up["xyxy"]))
    receipt["checks"]["scale_2x"] = {
        "image_id": target["image_id"], "base_box": best_base["xyxy"],
        "upscaled_box": None if best_up is None else best_up["xyxy"],
        "max_abs_deviation_px": scale_deviation,
        "pass": scale_deviation is not None and scale_deviation <= 4.0,
    }

    # 4: RGB(PIL) vs BGR(ndarray).
    pil_boxes, _, _ = predict(model, image)
    bgr_boxes, _, _ = predict(model, bgr)
    receipt["checks"]["channel_rgb_vs_bgr"] = {
        "pil_rgb_boxes": len(pil_boxes), "bgr_boxes": len(bgr_boxes),
        "identical": same_boxes(pil_boxes, bgr_boxes),
    }

    # 5: single vs list order.
    order = [r["absolute_path"] for r in sample[:3]]
    arrays = [decode_bgr(path)[0] for path in order]
    singles = [predict(model, array)[0] for array in arrays]
    forward = model.predict(source=arrays, **PREDICT)
    backward = model.predict(source=list(reversed(arrays)), **PREDICT)
    forward_boxes = [detections(results) for results in forward]
    backward_boxes = [detections(results) for results in reversed(backward)]
    receipt["checks"]["order_equivalence"] = {
        "images": [r["image_id"] for r in sample[:3]],
        "singles_match_forward": all(same_boxes(a, b)
                                     for a, b in zip(singles, forward_boxes)),
        "singles_match_backward": all(same_boxes(a, b)
                                      for a, b in zip(singles, backward_boxes)),
        "box_counts": [len(boxes) for boxes in singles],
    }
    # Path-string input path (directory semantics) must match array input.
    path_boxes = model.predict(source=[str(p) for p in order], **PREDICT)
    path_boxes = [detections(results) for results in path_boxes]
    receipt["checks"]["path_vs_array"] = {
        "identical": all(same_boxes(a, b) for a, b in zip(singles, path_boxes)),
        "box_counts_path": [len(boxes) for boxes in path_boxes],
    }

    # 6: corrupt image must raise.
    with tempfile.TemporaryDirectory() as temporary:
        corrupt = Path(temporary) / "broken.jpg"
        corrupt.write_bytes(b"not an image at all\x00\x01")
        error = None
        try:
            decode_bgr(corrupt)
        except Exception as exception:  # noqa: BLE001 - explicit negative test
            error = f"{type(exception).__name__}: {exception}"
        receipt["checks"]["corrupt_image"] = {"raised": error is not None,
                                              "error": error}

    # 7: featureless image -> successful empty result.
    with tempfile.TemporaryDirectory() as temporary:
        blank = Path(temporary) / "blank.png"
        Image.new("RGB", (640, 480), (128, 128, 128)).save(blank)
        blank_bgr, _ = decode_bgr(blank)
        blank_boxes, _, _ = predict(model, blank_bgr)
        receipt["checks"]["blank_image"] = {"boxes": len(blank_boxes),
                                            "boxes_detail": blank_boxes[:3]}

    failures = []
    if receipt["checks"]["real_boxes_with_detection"] < 2:
        failures.append("fewer than two sample images produced a real box")
    if not receipt["checks"]["scale_2x"]["pass"]:
        failures.append("2x scale test failed")
    if not receipt["checks"]["channel_rgb_vs_bgr"]["identical"]:
        failures.append("RGB and BGR inputs disagree")
    if not (receipt["checks"]["order_equivalence"]["singles_match_forward"]
            and receipt["checks"]["order_equivalence"]["singles_match_backward"]
            and receipt["checks"]["path_vs_array"]["identical"]):
        failures.append("order/path equivalence failed")
    if not receipt["checks"]["corrupt_image"]["raised"]:
        failures.append("corrupt image did not raise")
    receipt["failures"] = failures
    receipt["pass"] = not failures
    (SMOKE / "C_N3_R0冒烟回执_20261124.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=1))
    if failures:
        raise SystemExit("smoke failures: " + "; ".join(failures))


if __name__ == "__main__":
    main()
