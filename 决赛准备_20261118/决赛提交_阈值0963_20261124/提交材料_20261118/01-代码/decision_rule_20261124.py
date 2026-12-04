"""Fixed finals decision rule with a 0.963 score threshold and whole-image HSV."""
import math

import cv2
import numpy as np
from PIL import Image, ImageOps


THRESHOLD = 0.963


def predict_fire(score, image):
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("无效模型分数")
    if score < THRESHOLD:
        return 0

    with Image.open(image, formats=["JPEG", "PNG"]) as source:
        rgb = ImageOps.exif_transpose(source).convert("RGB")
    hsv = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2HSV)
    hue, saturation, value = cv2.split(hsv)
    red = ((hue <= 10) | (hue >= 170)) & (saturation >= 80) & (value >= 80)
    return int(np.any(red))
