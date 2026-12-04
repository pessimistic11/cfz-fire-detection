"""Per-seed R0 geometry smoke: real box, class, and 2x scale mapping for every seed."""
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import torch
from ultralytics import YOLO

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

BASE = Path("F:/AI/决赛准备_20261118")
OUT = BASE / "三路免训练实验_20261124/C_N3保护/out"
WEIGHTS = Path("F:/AI/比赛项目归档_20261017/02_项目源码与文档_20261017/models/n3_final")
SEEDS = [20260721, 20260722, 20260723]
PREDICT = dict(imgsz=640, conf=0.001, iou=0.7, max_det=300, half=False, augment=False,
               agnostic_nms=False, rect=False, classes=[0], verbose=False, device=0,
               save=False)


def decode_bgr(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    rgb = np.asarray(image, dtype=np.uint8)
    return np.ascontiguousarray(rgb[:, :, ::-1]), image


def boxes_of(result):
    return [{"xyxy": [float(v) for v in xyxy], "conf": float(conf), "cls": int(cls)}
            for xyxy, conf, cls in zip(result.boxes.xyxy.cpu().numpy(),
                                       result.boxes.conf.cpu().numpy(),
                                       result.boxes.cls.cpu().numpy().astype(int))]


def main():
    record = json.loads((OUT / "C_N3输入清单_20261124.jsonl").read_text(
        encoding="utf-8").splitlines()[0])
    bgr, image = decode_bgr(record["absolute_path"])
    report = {"image_id": record["image_id"], "seeds": {}}
    for seed in SEEDS:
        model = YOLO(str(WEIGHTS / f"seed{seed}.pt"), task="detect")
        assert str(model.names.get(0, "")).lower() == "fire"
        base = boxes_of(model.predict(source=bgr, **PREDICT)[0])
        assert all(box["cls"] == 0 for box in base)
        with tempfile.TemporaryDirectory() as temporary:
            upscaled = Path(temporary) / "up.png"
            image.resize((image.width * 2, image.height * 2),
                         Image.Resampling.LANCZOS).save(upscaled)
            up_bgr, _ = decode_bgr(upscaled)
            up = boxes_of(model.predict(source=up_bgr, **PREDICT)[0])
        deviation = None
        if base and up:
            deviation = max(abs(a - b) for a, b in
                            zip([v * 2 for v in base[0]["xyxy"]], up[0]["xyxy"]))
        report["seeds"][str(seed)] = {
            "boxes": len(base), "max_conf": max((b["conf"] for b in base), default=0.0),
            "all_class_0": True, "upscaled_boxes": len(up),
            "scale_max_abs_deviation_px": deviation,
            "scale_pass": deviation is not None and deviation <= 4.0,
        }
        del model
        torch.cuda.empty_cache()
    report["pass"] = all(item["boxes"] > 0 and item["scale_pass"]
                         for item in report["seeds"].values())
    (OUT / "smoke/C_N3逐seed冒烟_20261124.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
