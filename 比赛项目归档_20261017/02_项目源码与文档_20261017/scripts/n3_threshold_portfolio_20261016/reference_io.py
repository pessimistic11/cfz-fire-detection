"""Reference image-loading semantics for the Ultralytics 8.4.78 string-list path.

The original entry (``scripts/school_selection/unified_infer.py``) passes a list of path
strings to ``model.predict``.  In 8.4.78 that list is routed through
``check_source`` -> ``autocast_list`` (``ImageOps.exif_transpose(Image.open(path))``) and
``LoadPilAndNumpy._single_check`` (``np.asarray(im.convert("RGB"))[..., ::-1]``), i.e. the
decoded array is BGR, EXIF-transposed.  This module reproduces those exact steps and
provides a pixel fingerprint used to prove that bounded microbatch decoding reproduces
the whole-list decode per image.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

# Library files whose semantics this module reproduces; their SHAs are bound into the
# environment report so silent library drift is detectable.
ULTRAYTICS_LOADERS_PATH = Path("F:/AI/fire_yolo/Lib/site-packages/ultralytics/data/loaders.py")
ULTRAYTICS_AUGMENT_PATH = Path("F:/AI/fire_yolo/Lib/site-packages/ultralytics/data/augment.py")
ULTRAYTICS_PREDICTOR_PATH = Path("F:/AI/fire_yolo/Lib/site-packages/ultralytics/engine/predictor.py")
ULTRAYTICS_DETECT_PREDICT_PATH = Path("F:/AI/fire_yolo/Lib/site-packages/ultralytics/models/yolo/detect/predict.py")
ULTRAYTICS_NMS_PATH = Path("F:/AI/fire_yolo/Lib/site-packages/ultralytics/utils/nms.py")


def reference_autocast_pil(path: str | Path) -> Image.Image:
    """``autocast_list`` semantics for one path string."""
    return ImageOps.exif_transpose(Image.open(path))


def reference_single_check(im: Image.Image, flag: str = "RGB") -> np.ndarray:
    """``LoadPilAndNumpy._single_check`` semantics (BGR, contiguous, uint8)."""
    array = np.asarray(im.convert(flag))
    array = array[..., ::-1]  # RGB -> BGR for OpenCV-compatible downstream
    return np.ascontiguousarray(array)


def reference_load_bgr(path: str | Path) -> np.ndarray:
    """One decoded image exactly as the whole-list reference path sees it."""
    return reference_single_check(reference_autocast_pil(path))


def decoded_pixel_sha(array: np.ndarray) -> str:
    """Fingerprint of the decoded pixels (shape, dtype and bytes)."""
    header = json.dumps(
        {"shape": list(array.shape), "dtype": str(array.dtype)}, separators=(",", ":"), sort_keys=True
    ).encode("ascii")
    digest = hashlib.sha256()
    digest.update(header)
    digest.update(b"\n")
    digest.update(array.tobytes())
    return digest.hexdigest()


def library_identity() -> dict:
    from .common import sha256_file

    return {
        "ultralytics/data/loaders.py": sha256_file(ULTRAYTICS_LOADERS_PATH),
        "ultralytics/data/augment.py": sha256_file(ULTRAYTICS_AUGMENT_PATH),
        "ultralytics/engine/predictor.py": sha256_file(ULTRAYTICS_PREDICTOR_PATH),
        "ultralytics/models/yolo/detect/predict.py": sha256_file(ULTRAYTICS_DETECT_PREDICT_PATH),
        "ultralytics/utils/nms.py": sha256_file(ULTRAYTICS_NMS_PATH),
    }


def compare_with_library_loaders(paths: list[str | Path]) -> dict:
    """Prove ``reference_load_bgr`` matches the installed library for the given paths."""
    from ultralytics.data.build import autocast_list
    from ultralytics.data.loaders import LoadPilAndNumpy

    library_pils = autocast_list([str(p) for p in paths])
    library_arrays = [LoadPilAndNumpy._single_check(im, "RGB") for im in library_pils]
    mismatches = []
    for path, library_array in zip(paths, library_arrays):
        mine = reference_load_bgr(path)
        if mine.shape != library_array.shape or mine.dtype != library_array.dtype:
            mismatches.append({"path": str(path), "reason": "shape/dtype", "mine": list(mine.shape), "lib": list(library_array.shape)})
            continue
        if not np.array_equal(mine, library_array):
            mismatches.append({"path": str(path), "reason": "pixels"})
    return {"members": len(paths), "mismatches": mismatches, "pass": not mismatches}
