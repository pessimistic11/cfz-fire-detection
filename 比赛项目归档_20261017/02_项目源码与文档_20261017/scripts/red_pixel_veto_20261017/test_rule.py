import hashlib

import cv2
import numpy as np
import pytest
from PIL import Image

from .run import execute, load_json, load_verified_rgb, red_pixels_rgb, validate_baseline


@pytest.mark.parametrize("rgb,expected", [
    ((255, 0, 0), 1), ((0, 0, 0), 0), ((255, 255, 255), 0),
    ((0, 0, 255), 0), ((0, 255, 0), 0), ((255, 255, 0), 0),
    ((79, 0, 0), 0), ((80, 0, 0), 1),
])
def test_single_pixel(rgb, expected):
    assert red_pixels_rgb(Image.new("RGB", (1, 1), rgb)) == expected


def test_one_small_red_pixel_suffices():
    image = Image.new("RGB", (100, 50), "white")
    image.putpixel((0, 0), (255, 0, 0))
    assert red_pixels_rgb(image) == 1


@pytest.mark.parametrize("h,expected", [(0, 1), (10, 1), (11, 0), (169, 0), (170, 1), (179, 1)])
def test_hue_boundaries(h, expected):
    pixel = cv2.cvtColor(np.array([[[h, 255, 255]]], dtype=np.uint8), cv2.COLOR_HSV2RGB)
    assert red_pixels_rgb(Image.fromarray(pixel)) == expected


@pytest.mark.parametrize("label", [True, False, 1.0, 0.0, "1", 2, None])
def test_noninteger_or_invalid_label_rejected(label):
    manifest = {"count": 1, "records": [{"file_name": "a.jpg", "sha256": "0" * 64, "bytes": 1}]}
    with pytest.raises(ValueError):
        validate_baseline({"a.jpg": label}, manifest)


def test_duplicate_json_rejected(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"a.jpg":0,"a.jpg":1}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_json(path)


def test_missing_extra_rejected():
    manifest = {"count": 1, "records": [{"file_name": "a.jpg", "sha256": "0" * 64, "bytes": 1}]}
    for value in ({}, {"a.jpg": 1, "extra.jpg": 0}):
        with pytest.raises(ValueError):
            validate_baseline(value, manifest)


def test_existing_run_directory_not_overwritten(tmp_path):
    run = tmp_path / "existing"
    run.mkdir()
    marker = run / "original.txt"
    marker.write_text("preserved", encoding="utf-8")
    from .run import RULE
    with pytest.raises(FileExistsError):
        execute({"rule": RULE}, None, run)
    assert marker.read_text(encoding="utf-8") == "preserved"


def test_grayscale_and_exif_orientation(tmp_path):
    path = tmp_path / "grey.jpg"
    image = Image.new("L", (3, 2), 110)
    exif = image.getexif()
    exif[274] = 6
    image.save(path, exif=exif)
    raw = path.read_bytes()
    rec = {"file_name": path.name, "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw),
           "width": 3, "height": 2}
    rgb = load_verified_rgb(tmp_path, rec)
    assert rgb.mode == "RGB" and rgb.size == (2, 3)
    assert red_pixels_rgb(rgb) == 0
    with pytest.raises(ValueError):
        load_verified_rgb(tmp_path, {**rec, "sha256": "0" * 64})
