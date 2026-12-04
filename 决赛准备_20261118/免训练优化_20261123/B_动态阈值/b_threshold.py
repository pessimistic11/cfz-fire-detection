"""Per-image chroma and the frozen H1 threshold policy."""
import math

import numpy as np
from PIL import Image, ImageOps


T0 = 0.014730332884937525
DELTAS = (0.0, 0.25, 0.50, 0.75, 1.00)
CHROMA = {"long_side_stride_divisor": 160, "min_channel_range": 24,
          "color_fraction_numerator": 1, "color_fraction_denominator": 10}


def chroma(path):
    with Image.open(path, formats=["JPEG", "PNG"]) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    stride = max(1, (max(image.size) + 159) // 160)
    grid = np.asarray(image)[::stride, ::stride]
    span = grid.max(axis=2) - grid.min(axis=2)
    colorful_pixels = int(np.count_nonzero(span >= 24))
    sampled_pixels = int(span.size)
    return {
        "width": image.width, "height": image.height, "stride": stride,
        "colorful_pixels": colorful_pixels, "sampled_pixels": sampled_pixels,
        "color_fraction": colorful_pixels / sampled_pixels,
        "clearly_colorful": 10 * colorful_pixels >= sampled_pixels,
    }


def raised_threshold(base, delta):
    if not math.isfinite(base) or base < 0 or not math.isfinite(delta) or delta < 0:
        raise ValueError("Invalid base threshold or nonnegative logit offset")
    # Keep comparison semantics at 0, 1 and the historical nextafter(1, +inf).
    if delta == 0 or base == 0 or base >= 1:
        return base
    logit = math.log(base) - math.log1p(-base) + delta
    if logit >= 0:
        shifted = 1 / (1 + math.exp(-logit))
    else:
        exp = math.exp(logit)
        shifted = exp / (1 + exp)
    return max(base, shifted)


def label(score, base, delta, clearly_colorful, scheme):
    if scheme not in ("H0", "B0", "BU", "H1"):
        raise ValueError(f"Unknown scheme: {scheme}")
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Invalid sigmoid score")
    threshold = raised_threshold(base, delta) if scheme == "BU" or (scheme == "H1" and clearly_colorful) else base
    return int(score >= threshold)


def predict_h1(path, score, base, delta):
    """Use the frozen forward score from this same original file."""
    raised = raised_threshold(base, delta)
    prediction = label(score, base, 0, False, "H0")
    if not prediction or score >= raised:
        return prediction
    return int(not chroma(path)["clearly_colorful"])

