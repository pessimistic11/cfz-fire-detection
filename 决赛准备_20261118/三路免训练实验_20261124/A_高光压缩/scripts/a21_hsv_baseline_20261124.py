"""A21: recompute the frozen 0.55 + whole-image-HSV baseline without OpenCV.

The frozen highest-version screen is: any pixel with (H <= 10 or H >= 170) and
S >= 80 and V >= 80, on the EXIF-corrected original RGB.

OpenCV is not installed in the torch environment, and the N3 environment is being
rebuilt by C, so this implements OpenCV's 8-bit RGB->HSV integer arithmetic and
then VALIDATES it against the 333 per-image frozen `baseline_visual_hsv` values
from the R1 handoff. If any image disagrees the run fails rather than reporting a
baseline that is not the candidate's.

Variants are tried in a fixed order and the first one with zero disagreements is
kept; the chosen variant and its disagreement count are recorded.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

A_ROOT = Path("F:/AI/决赛准备_20261118/三路免训练实验_20261124/A_高光压缩")
R1 = Path("F:/AI/决赛准备_20261118/光源定位复判实施_20261124/A/R1_b_handoff_01")
ROOT_D284 = Path("F:/AI/离线火情规则研究_1200张_20261123")
ROOT_C49 = Path("F:/AI/决赛准备_20261118/光源定位复判实施_20261124/C/independent_01")


def sha256_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def hsv_opencv(rgb, sat_mode, hue_mode):
    """OpenCV-style 8-bit HSV. hue is returned in OpenCV's [0,180) for 8-bit."""
    src = rgb.astype(np.int32)
    r, g, b = src[:, :, 0], src[:, :, 1], src[:, :, 2]
    v = np.maximum(np.maximum(b, g), r)
    vmin = np.minimum(np.minimum(b, g), r)
    diff = v - vmin
    with np.errstate(divide="ignore", invalid="ignore"):
        if sat_mode == "round":
            s = np.where(v != 0, ((diff * 255) + v // 2) // np.maximum(v, 1), 0)
        else:
            s = np.where(v != 0, (diff * 255) // np.maximum(v, 1), 0)
    is_r = (v == r)
    is_g = (v == g) & ~is_r
    is_b = ~is_r & ~is_g
    d = np.maximum(diff, 1)
    h = np.zeros_like(v)
    if hue_mode == "trunc":
        h = np.where(is_r, (60 * (g - b)) // d,
                     np.where(is_g, 120 + (60 * (b - r)) // d,
                              240 + (60 * (r - g)) // d))
        h = np.where(h < 0, h + 360, h)
    else:  # float then floor
        h = np.where(is_r, np.floor(60.0 * (g - b) / d),
                     np.where(is_g, np.floor(120.0 + 60.0 * (b - r) / d),
                              np.floor(240.0 + 60.0 * (r - g) / d)))
        h = np.where(h < 0, h + 360, h)
    h = np.where(diff == 0, 0, h)
    h8 = (h // 2).astype(np.int32)
    mask = ((h8 <= 10) | (h8 >= 170)) & (s >= 80) & (v >= 80)
    return int(mask.any())


def load_group(name):
    if name == "d284":
        return (R1 / "A_D284_recheck.jsonl", ROOT_D284, "historical_D")
    return (R1 / "A_C49_recheck.jsonl", ROOT_C49, "independent_49")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", required=True, choices=["d284", "ind49"])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    evidence_path, root, label = load_group(args.group)
    rows = [json.loads(line) for line in
            evidence_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]

    variants = [("round", "trunc"), ("round", "float"), ("trunc", "trunc"), ("trunc", "float")]
    results = []
    for record in rows:
        source = root / record["path"]
        if sha256_file(source) != record["image_sha256"]:
            raise SystemExit(f"image changed: {record['image_id']}")
        with Image.open(source, formats=["JPEG", "PNG"]) as handle:
            image = ImageOps.exif_transpose(handle).convert("RGB")
        rgb = np.asarray(image, dtype=np.uint8)
        entry = {"image_id": record["image_id"], "path": record["path"],
                 "p": record["p"], "pure_055": int(record["p"] >= 0.55),
                 "recorded_pure": record.get("baseline_visual"),
                 "recorded_joint": record.get("baseline_visual_hsv")}
        for sat_mode, hue_mode in variants:
            present = hsv_opencv(rgb, sat_mode, hue_mode)
            entry[f"hsv_{sat_mode}_{hue_mode}"] = present
            entry[f"joint_{sat_mode}_{hue_mode}"] = int(entry["pure_055"] == 1 and present == 1)
        results.append(entry)

    # `baseline_visual_hsv` in the R1 handoff is the JOINED rule (0.55 AND red),
    # not the bare red indicator: on D it counts 73, exactly the 21 FP + 52 TP of
    # the highest version, while the bare indicator fires on far more images.
    chosen = None
    for sat_mode, hue_mode in variants:
        key = f"joint_{sat_mode}_{hue_mode}"
        disagreements = [row["image_id"] for row in results
                         if row["recorded_joint"] is not None
                         and row[key] != row["recorded_joint"]]
        if not disagreements:
            chosen = {"variant": key, "disagreements": 0}
            break
    pure_disagreements = [row["image_id"] for row in results
                          if row["recorded_pure"] is not None
                          and row["pure_055"] != row["recorded_pure"]]
    payload = {
        "script": "a21_hsv_baseline_20261124.py",
        "group": label,
        "rows": len(results),
        "chosen_variant": chosen,
        "variants_tested": [f"hsv_{a}_{b}" for a, b in variants],
        "pure_055_disagreements": pure_disagreements,
        "records": results,
    }
    Path(args.output).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
    print(json.dumps({"group": label, "rows": len(results),
                      "chosen_variant": chosen,
                      "pure_055_disagreements": pure_disagreements}, ensure_ascii=False))
    return 0 if chosen and not pure_disagreements else 1


if __name__ == "__main__":
    raise SystemExit(main())
