"""Self-contained N3 threshold-pack predictor (delivery side, no internal absolute paths).

This file is copied into the delivered model pack as ``n3_predict.py``.  It re-implements
the same bounded microbatch inference contract as ``scripts/n3_threshold_portfolio_20261016``
(whole-set ``same_shapes`` frozen from decoded shapes, LetterBox bound to the full set,
conf 0.001 / iou 0.7 / max_det 300, FP32 without TF32, EXIF-transposed BGR loading,
``math.fsum(seed_scores)/3.0``) so the pack can score an image directory on any machine
with the recorded environment.  Thresholds are fixed by the pack protocol per variant.

Usage:
  python n3_predict.py --images IMAGE_DIR --model-pack PACK_DIR --output-dir OUT \
      --variant N3_BASE [--device 0] [--microbatch 16]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from ultralytics.data.augment import LetterBox
from ultralytics.data.loaders import SourceTypes
from ultralytics.models.yolo.detect import DetectionPredictor
from ultralytics.utils.checks import check_imgsz

VARIANTS = ("N3_BASE", "N3_LOW", "N3_HIGH")
IMG_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def reference_load_bgr(path: Path) -> np.ndarray:
    with Image.open(path) as handle:
        image = ImageOps.exif_transpose(handle)
        array = np.asarray(image.convert("RGB"))
    return np.ascontiguousarray(array[..., ::-1])


class ChunkSource:
    mode = "image"
    source_type = SourceTypes(stream=False, screenshot=False, from_img=True, tensor=False)

    def __init__(self, entries, microbatch):
        self.entries = entries
        self.bs = microbatch
        self.count = 0
        self._index = 0

    def __len__(self):
        return (len(self.entries) + self.bs - 1) // self.bs

    def __iter__(self):
        self.count = 0
        self._index = 0
        return self

    def __next__(self):
        if self._index >= len(self.entries):
            raise StopIteration
        chunk = self.entries[self._index : self._index + self.bs]
        self._index += self.bs
        self.count += 1
        return ([str(e["path"]) for e in chunk], [reference_load_bgr(e["path"]) for e in chunk], [""] * len(chunk))


class BoundedDetectionPredictor(DetectionPredictor):
    def configure_global_same_shapes(self, flag: bool) -> None:
        self._global_same_shapes = bool(flag)

    def setup_source(self, source=None, stride=None):
        if isinstance(source, ChunkSource):
            self.imgsz = check_imgsz(self.args.imgsz, stride=stride or self.model.stride, min_dim=2)
            self.dataset = source
            self.source_type = source.source_type
            self.vid_writer = {}
            return
        return super().setup_source(source, stride=stride)

    def pre_transform(self, im):
        letterbox = LetterBox(
            self.imgsz,
            auto=self._global_same_shapes and self.args.rect and (self.model.format == "pt"),
            stride=self.model.stride,
        )
        return [letterbox(image=x) for x in im]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--model-pack", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--device", default="0")
    parser.add_argument("--microbatch", type=int, default=16)
    args = parser.parse_args()

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    pack = args.model_pack
    manifest = json.loads((pack / "pack_manifest_20261016.json").read_text(encoding="utf-8"))
    protocol = json.loads((pack / "protocol.json").read_text(encoding="utf-8"))
    threshold = float(next(e["value_decimal"] for e in protocol["thresholds"] if e["id"] == args.variant))
    seeds = [int(seed) for seed in protocol["seed_order"]]

    weights = {}
    for entry in manifest["weights"]:
        path = pack / entry["relative_path"]
        actual = sha256_file(path)
        if actual != entry["sha256"]:
            raise SystemExit(f"weight sha mismatch: {path}")
        weights[int(entry["seed"])] = path

    if not args.images.is_dir():
        raise SystemExit(f"images directory missing: {args.images}")
    names = sorted(
        path.name for path in args.images.iterdir()
        if path.is_file() and path.suffix.lower() in IMG_SUFFIXES
    )
    if not names:
        raise SystemExit("no images found")
    entries = []
    for name in names:
        path = args.images / name
        entries.append({"file_name": name, "path": path})

    global_same_shapes = True
    shapes = set()
    for entry in entries:
        image = reference_load_bgr(entry["path"])
        shapes.add((image.shape[1], image.shape[0]))
    global_same_shapes = len(shapes) == 1

    from ultralytics import YOLO

    seed_scores = {seed: {} for seed in seeds}
    for seed in seeds:
        model = YOLO(str(weights[seed]))
        overrides = {
            **model.overrides,
            "conf": 0.001, "iou": 0.7, "max_det": 300, "half": False, "augment": False,
            "agnostic_nms": False, "rect": True, "imgsz": 640, "batch": int(args.microbatch),
            "device": args.device, "verbose": False, "save": False, "mode": "predict",
        }
        predictor = BoundedDetectionPredictor(overrides=overrides, _callbacks=model.callbacks)
        predictor.configure_global_same_shapes(global_same_shapes)
        predictor.setup_model(model=model.model, verbose=False)
        source = ChunkSource(entries, int(args.microbatch))
        for index, result in enumerate(predictor(source=source, stream=True)):
            confidences = result.boxes.conf.detach().cpu().tolist() if result.boxes is not None and len(result.boxes) else []
            seed_scores[seed][names[index]] = float(max(confidences, default=0.0))

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    detailed = out_dir / f"scores_{args.variant}_20261016.csv"
    with detailed.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["file_name", *[f"seed{seed}" for seed in seeds], "ensemble_score", "threshold", "label"])
        labels = {}
        for name in names:
            values = [seed_scores[seed][name] for seed in seeds]
            ensemble = math.fsum(values) / 3.0
            label = int(ensemble >= threshold)
            labels[name] = label
            writer.writerow([name, *[repr(v) for v in values], repr(ensemble), repr(threshold), label])
    submission = out_dir / f"submission_{args.variant}_20261016.json"
    submission.write_text(json.dumps(labels, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    receipt = {
        "pack": str(pack),
        "variant": args.variant,
        "members": len(names),
        "positive": sum(labels.values()),
        "global_same_shapes": global_same_shapes,
        "microbatch": int(args.microbatch),
        "detailed_csv": str(detailed),
        "detailed_csv_sha256": sha256_file(detailed),
        "submission_json": str(submission),
        "submission_json_sha256": sha256_file(submission),
    }
    (out_dir / "predict_receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(receipt))
    return 0


if __name__ == "__main__":
    sys.exit(main())
