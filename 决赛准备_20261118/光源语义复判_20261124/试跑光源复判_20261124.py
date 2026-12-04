"""Test one frozen zero-shot reranker on the historical human-reviewed D set."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageOps

from 核对亮区误报_20261124 import IMAGES, OUT, load


FIRE = (
    "a surveillance camera image showing real open flames and fire",
    "a small open flame burning material",
    "a white flame from combustion seen by a black and white security camera",
    "an orange flame with an irregular outline rising from burning material",
    "a camera view of a real fire with flames and smoke",
)
LIGHT = (
    "a bright electric light bulb or lamp attached to a wall or ceiling",
    "a vehicle headlamp or headlight illuminating the scene",
    "bright sunlight shining through a window or doorway",
    "a bright reflection of a lamp on glass or shiny metal",
    "a round lens flare or camera glare from a strong light source",
)
MARGIN = 2.0


def score_rows(sample, labels, processor, model, torch):
    candidates = []
    for row in sample:
        source = labels[row["id"]]
        raw = (IMAGES / source["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != source["sha256"]:
            raise ValueError(f"Image identity mismatch: {row['id']}")
        with Image.open(io.BytesIO(raw)) as file:
            rgb = ImageOps.exif_transpose(file).convert("RGB")
        # Letterbox before CLIP so the full image and peak crop remain visible.
        candidates.extend(ImageOps.pad(img, (224, 224), Image.Resampling.BICUBIC, (123, 117, 104))
                          for img in (rgb, rgb.crop(tuple(row["box"]))))
    inputs = processor(text=list(FIRE + LIGHT), images=candidates, return_tensors="pt", padding=True)
    tokens = {key: inputs[key].cuda() for key in ("input_ids", "attention_mask")}
    logits = []
    with torch.inference_mode():
        for start in range(0, len(candidates), 16):
            result = model(pixel_values=inputs["pixel_values"][start:start+16].cuda(), **tokens)
            if not torch.isfinite(result.logits_per_image).all():
                raise ValueError("CLIP scores not finite")
            logits.extend(result.logits_per_image.cpu().tolist())
    for row, whole, crop in zip(sample, logits[::2], logits[1::2], strict=True):
        evidence = []
        for values in (whole, crop):
            fire = max(range(len(FIRE)), key=values.__getitem__)
            light = max(range(len(FIRE), len(FIRE + LIGHT)), key=values.__getitem__)
            evidence.append({"fire": FIRE[fire], "light": LIGHT[light-len(FIRE)], "margin": values[light]-values[fire]})
        row["clip_whole"], row["clip_crop"] = evidence
        row["clip_veto"] = min(evidence[0]["margin"], evidence[1]["margin"]) >= MARGIN


def metrics(labels, selected):
    tp = fp = fn = tn = weighted_tp = weighted_fp = weighted_fn = small_hits = 0
    for key, row in labels.items():
        truth = row["fire_label"]
        numerator, denominator = row["human_sampling_weight_ratio"]
        weight = numerator / denominator
        if key in selected:
            tp += truth
            fp += 1-truth
            weighted_tp += truth * weight
            weighted_fp += (1-truth) * weight
            small_hits += row["small_fire_label"] == 1 and truth == 1
        else:
            fn += truth
            tn += 1-truth
            weighted_fn += truth * weight
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "small_hits": small_hits,
            "f1": 2*tp/(2*tp+fp+fn), "weighted_f1": 2*weighted_tp/(2*weighted_tp+weighted_fp+weighted_fn)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=OUT)
    results_dir = parser.parse_args().results_dir.resolve(strict=True)
    result = results_dir / "CLIP光源复判先导结果_20261124.json"
    if result.exists():
        raise FileExistsError(result)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import torch
    from transformers import CLIPModel, CLIPProcessor

    source = OUT / "CLIP权重_20261124"
    model_id = json.loads((OUT / "CLIP来源_20261124.json").read_text(encoding="utf-8"))
    for member, digest in model_id["files_sha256"].items():
        with (source / member).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise ValueError(f"CLIP asset changed: {member}")
    diagnosis = json.loads((results_dir / "亮区分布与逐图诊断_20261124.json").read_text(encoding="utf-8"))
    labels, _ = load()
    sample = diagnosis["rows"]
    if len(sample) != 95 or len({row["id"] for row in sample}) != 95:
        raise ValueError("Expected 95 human-reviewed threshold-positive rows")
    torch.backends.cuda.matmul.allow_tf32 = False
    processor = CLIPProcessor.from_pretrained(source, local_files_only=True, use_fast=False)
    model = CLIPModel.from_pretrained(source, local_files_only=True, use_safetensors=False,
                                      weights_only=True, dtype=torch.float32).eval().cuda()
    started = perf_counter()
    score_rows(sample, labels, processor, model, torch)
    initial = {row["id"] for row in sample}
    red = {row["id"] for row in sample if row["red_pixels"]}
    clip = {row["id"] for row in sample if not row["clip_veto"]}
    results = {"T055": metrics(labels, initial), "T055_red": metrics(labels, red),
               "T055_clip": metrics(labels, clip)}
    report = {
        "scope": "D human binary retrospective; only score >=0.55 has CLIP forward",
        "human_rows": len(labels), "clip_images": len(sample), "clip_views": len(sample)*2,
        "frozen_model": model_id, "fire_prompts": FIRE, "light_prompts": LIGHT, "margin": MARGIN,
        "results": results, "seconds_forward_and_decode": perf_counter()-started,
        "old_removed_fp_rejected": sum(not row["truth"] and not row["red_pixels"] and row["clip_veto"] for row in sample),
        "old_retained_fp_rejected": sum(not row["truth"] and bool(row["red_pixels"]) and row["clip_veto"] for row in sample),
        "true_fire_rejected": [row["id"] for row in sample if row["truth"] and row["clip_veto"]],
        "rows": sample,
    }
    with result.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps({**results, "old_removed_fp_rejected": report["old_removed_fp_rejected"],
                      "old_retained_fp_rejected": report["old_retained_fp_rejected"],
                      "true_fire_rejected": report["true_fire_rejected"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
