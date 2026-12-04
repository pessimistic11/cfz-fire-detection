"""Produce one label-blind V_official 21-view cache for probe 01."""

import argparse
import hashlib
import io
import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import PIL
from PIL import Image, ImageOps
import safetensors
import torch
import transformers


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
BATCH = HERE.parent
MANIFEST = BATCH / "数据/探查01/manifest_blind_20261124.jsonl"
MANIFEST_SHA = "55647a08b2115373c6b7afe041b4e80f81988181d35403a6ca2352e418a930f2"
PACKAGE = PROJECT / "打榜最高版候选_20261124/提交材料_20261118"
LEDGER = PACKAGE / "03-运行说明/SHA256SUMS_20261118.txt"
LEDGER_SHA = "6bc7a63cfa0e87bc524a98a0bcbbe7c7e70d4dfc852d0b4e25d55749e572ae7f"
TASK = PROJECT / "A压高光与C保护跨场景验证任务书_20261124.md"
HELPERS = PROJECT / "三路免训练实验_20261124/A_高光压缩/scripts/a20_highlight_rule_20261124.py"
HELPERS_SHA = "ac245bff9bef5a8652afe16f0bafc9c444b7f72093da11b916eea84ed542b095"
ASSETS = (
    "01-代码/visual_inference_20261118.py",
    "02-权重/pack_config.json",
    "02-权重/vision_weights/config.json",
    "02-权重/vision_weights/model.safetensors",
    "02-权重/models/FINAL_VISUAL/last.pt",
)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pin(path, expected):
    digest = sha(path)
    if digest != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return digest


def load_images():
    manifest_bytes = MANIFEST.read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != MANIFEST_SHA:
        raise ValueError("Manifest SHA-256 mismatch")
    rows = [json.loads(line) for line in manifest_bytes.decode("utf-8-sig").splitlines()]
    if len(rows) != 9 or any(len({row[field] for row in rows}) != 9
                             for field in ("image_id", "image_sha256", "path")):
        raise ValueError("Frozen membership must contain 9 unique images")
    images = []
    for row in rows:
        path = (MANIFEST.parent / row["path"]).resolve()
        if not path.is_relative_to(MANIFEST.parent / "images"):
            raise ValueError(f"Image outside frozen directory: {path}")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["image_sha256"]:
            raise ValueError(f"Image hash mismatch: {row['image_id']}")
        with Image.open(io.BytesIO(raw), formats=["JPEG", "PNG"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        if image.size != (row["width"], row["height"]):
            raise ValueError(f"EXIF-corrected size differs: {row['image_id']}")
        images.append((row, image))
    return images


def run(out):
    started = perf_counter()
    input_hashes = {str(TASK): sha(TASK), str(LEDGER): pin(LEDGER, LEDGER_SHA),
                    str(HELPERS): pin(HELPERS, HELPERS_SHA), str(Path(__file__).resolve()): sha(Path(__file__))}
    sealed = {path: digest for digest, path in
              (line.split("  ", 1) for line in LEDGER.read_text(encoding="utf-8-sig").splitlines())}
    asset_hashes = {path: pin(PACKAGE / path, sealed[path]) for path in ASSETS}
    images = load_images()
    environment = {
        "python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
        "transformers": transformers.__version__, "numpy": np.__version__, "pillow": PIL.__version__,
        "safetensors": safetensors.__version__,
    }
    if tuple(environment.values()) != ("3.11.0", "2.11.0+cu128", "12.8", "4.57.6", "2.4.4", "12.2.0", "0.8.0"):
        raise ValueError(f"Installed runtime differs from the accepted runtime: {environment}")
    environment["gpu"] = torch.cuda.get_device_name(0)
    if environment["gpu"] != "NVIDIA GeForce RTX 4060 Laptop GPU" or not torch.cuda.is_bf16_supported():
        raise ValueError(f"Device differs from the accepted anchor runtime: {environment['gpu']}")

    sys.path[:0] = [str(PACKAGE / "01-代码"), str(HELPERS.parent)]
    from visual_inference_20261118 import VisualInference, preprocess, view_boxes
    from a20_highlight_rule_20261124 import CHROMA_MAX, LOW_CHROMA_MIN, T_PURE, T_TRIGGER, low_chroma_fraction, sigmoid

    model = VisualInference(PACKAGE / "02-权重")
    tf32 = {"matmul": torch.backends.cuda.matmul.allow_tf32, "cudnn": torch.backends.cudnn.allow_tf32}
    if tf32 != {"matmul": False, "cudnn": True}:
        raise ValueError(f"V_official TF32 setup mismatch: {tf32}")
    torch.cuda.reset_peak_memory_stats()
    scoring_started = perf_counter()
    rows = []
    for record, image in images:
        width, height = image.size
        boxes = view_boxes(width, height)
        logits = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, len(boxes), 8):
                pixels = torch.from_numpy(np.stack([preprocess(image, box) for box in boxes[start:start + 8]])).cuda()
                logits.extend(model.model(pixels).float().cpu().tolist())
        if len(boxes) != 21 or len(logits) != 21 or not all(math.isfinite(value) for value in logits):
            raise ValueError(f"Unexpected visual output: {record['image_id']}")
        maximum = max(logits)
        highest = logits.index(maximum)
        score = sigmoid(maximum)
        fraction = low_chroma_fraction(image)
        fields = ("image_id", "image_sha256", "path", "source", "capture_component", "camera_id",
                  "event_id", "source_video_id", "timestamp", "imaging_type")
        row = {field: record[field] for field in fields}
        row.update(width=width, height=height, boxes=[list(box) for box in boxes], logits=logits,
                   max_logit=maximum, highest_view_index=highest, highest_view_box=list(boxes[highest]),
                   score=score, prediction_at_t0=int(score >= T_PURE), low_chroma_fraction=fraction,
                   a_r0_eligible=int(score >= T_TRIGGER and fraction >= LOW_CHROMA_MIN))
        rows.append(row)
        print(f"{row['image_id']} p={score:.9f} low_chroma={fraction:.6f}", flush=True)
    elapsed = perf_counter() - scoring_started
    cache = out / "A_基础缓存_20261124.jsonl"
    with cache.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    result = {
        "stage": "public_base_21_views", "model": "V_official",
        "completed_beijing": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "members": len(rows), "forward_images": len(rows), "views": len(rows) * 21,
        "manifest": {"path": str(MANIFEST), "sha256": MANIFEST_SHA},
        "image_root": str(MANIFEST.parent),
        "base_cache": {"path": str(cache), "sha256": sha(cache), "rows": len(rows)},
        "input_sha256": input_hashes, "model_and_code_sha256": asset_hashes,
        "environment": environment, "visual": {"input": "RGB EXIF-transposed 384 letterbox",
                                                 "autocast": "bfloat16", "batches": [8, 8, 5], "tf32": tf32},
        "thresholds": {"pure": T_PURE, "a_r0_probability_min": T_TRIGGER,
                       "a_r0_low_chroma_min": LOW_CHROMA_MIN, "low_chroma_channel_diff_max": CHROMA_MAX},
        "pure_055_positive": sum(row["prediction_at_t0"] for row in rows),
        "a_r0_eligible_ids": [row["image_id"] for row in rows if row["a_r0_eligible"]],
        "forward_seconds": round(elapsed, 3), "seconds": round(perf_counter() - started, 3),
        "peak_cuda_reserved_mib": round(model.peak_reserved_mib(), 1),
    }
    (out / "A_基础回执_20261124.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "探查01")
    out = parser.parse_args().out.resolve()
    if not out.is_relative_to(HERE) or out == HERE:
        raise ValueError("Output must be a new subdirectory in batch02/A")
    out.mkdir(exist_ok=False)
    try:
        run(out)
    except Exception as error:
        (out / "error.json").write_text(json.dumps({"type": type(error).__name__, "error": str(error)},
                                                   ensure_ascii=False), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
