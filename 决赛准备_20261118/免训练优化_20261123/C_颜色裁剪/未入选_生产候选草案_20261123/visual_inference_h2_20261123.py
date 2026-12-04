"""H2 production forward: frozen H0 label plus up to two frozen warm-colour crops.

The baseline label is produced by the unchanged frozen `VisualInference.score`
(21 views, same preprocessing, same BF16 path, same threshold).  Only when that
label is 0 does this module build the sealed warm-colour crops and forward them
as extra single views; the label flips 0 -> 1 when the best crop logit reaches
`logit(t0) + kappa`.  No other direction of change is possible.

Independence: every decision for one image depends only on that image's pixels
and the sealed constants; no directory, path name, ordering or batch neighbour
is read.
"""
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

import c_warm_crop
from visual_inference_20261118 import VisualInference, preprocess

BATCH = 8


class H2Inference:
    def __init__(self, weights, config_path):
        self.base = VisualInference(weights)
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        if config["t0"] != self.base.threshold:
            raise ValueError("H2 config threshold does not match the frozen H0 threshold")
        if config["logit_t0"] != math.log(config["t0"]) - math.log1p(-config["t0"]):
            raise ValueError("H2 config logit(t0) is inconsistent with t0")
        if float(config["kappa"]) != config["kappa"] or config["kappa"] < 0:
            raise ValueError("H2 config kappa must be a nonnegative number")
        if config["geometry_sha256"] != c_warm_crop.module_sha256():
            raise ValueError("H2 config does not match the sealed crop geometry module")
        if config["geometry_version"] != c_warm_crop.GEOMETRY["version"]:
            raise ValueError("H2 config geometry version mismatch")
        self.kappa = config["kappa"]
        self.logit_t0 = config["logit_t0"]
        self.config = config
        self.threshold = self.base.threshold

    def crop_logits(self, image, boxes):
        torch = self.base.torch
        logits = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, len(boxes), BATCH):
                pixels = torch.from_numpy(np.stack([
                    preprocess(image, box) for box in boxes[start:start + BATCH]])).cuda()
                logits.extend(self.base.model(pixels).float().cpu().tolist())
        return logits

    def decide(self, path):
        """Return (label, evidence) for one image."""
        score = self.base.score(path)
        if score >= self.threshold:
            return 1, {"path": str(path), "score": score, "decision": "baseline_fire"}
        with Image.open(path, formats=["JPEG", "PNG"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        crops = c_warm_crop.select_crops(
            image.width, image.height,
            c_warm_crop.regions(c_warm_crop.warm_mask(image)))
        if not crops:
            return 0, {"path": str(path), "score": score, "decision": "no_candidate"}
        logits = self.crop_logits(image, [tuple(crop["box"]) for crop in crops])
        best = max(logits)
        evidence = {
            "path": str(path),
            "score": score,
            "decision": "crop_reassessment",
            "crop_boxes": [list(crop["box"]) for crop in crops],
            "crop_logits": logits,
            "best_crop_logit": best,
            "required_logit": self.logit_t0 + self.kappa,
        }
        if best >= self.logit_t0 + self.kappa:
            evidence["decision"] = "crop_fire"
            return 1, evidence
        return 0, evidence
