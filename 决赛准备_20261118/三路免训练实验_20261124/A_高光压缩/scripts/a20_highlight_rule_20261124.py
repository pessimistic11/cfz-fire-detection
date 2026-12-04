"""A20: fixed highlight-compression rule over the frozen V_official forward.

Rule (frozen before any new label is read, per the round's task book):
    trigger  = p_original >= 0.90  AND  fraction of pixels with
               max(R,G,B)-min(R,G,B) <= 8  (inclusive)  >= 0.98
    tone map = cv2 RGB->Gray Y; for Y > 200: Y' = 200 + 0.4*(Y-200),
               scale R,G,B by Y'/Y, np.rint -> uint8; other pixels untouched
    output   = for a triggered image, re-score the FULL 21 views of the compressed
               image and predict p >= 0.55; otherwise keep the pure-0.55 result.

So the rule can only turn 1 -> 0: triggering requires p >= 0.90, and the only
change it can make is dropping a positive below 0.55.

Stages:
    pilot   reproduce the 25-image pilot (20 historical FP + 5 independent fire)
    d284    run the fixed rule over the 284 human-labelled historical D images
    ind49   run the fixed rule over the 49 external images
    hsv     recompute the 0.55+whole-image-HSV baseline for a group, so the
            "highest version" column is A's own arithmetic, not a copied number
"""
import argparse
import hashlib
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

A_ROOT = Path("F:/AI/决赛准备_20261118/三路免训练实验_20261124/A_高光压缩")
PACKAGE = Path("F:/AI/决赛准备_20261118/打榜最高版候选_20261124/提交材料_20261118")
R1 = Path("F:/AI/决赛准备_20261118/光源定位复判实施_20261124/A/R1_b_handoff_01")
PILOT = Path("F:/AI/决赛准备_20261118/光源定位复判实施_20261124/D/黑白高光压缩先导_20261124.json")
CONTROLS = Path("F:/AI/决赛准备_20261118/光源定位复判实施_20261124/D/只在黑白高分图复判_20261124.json")
ROOT_D284 = Path("F:/AI/离线火情规则研究_1200张_20261123")
ROOT_C49 = Path("F:/AI/决赛准备_20261118/光源定位复判实施_20261124/C/independent_01")
T_PURE = 0.55
T_TRIGGER = 0.90
CHROMA_MAX = 8
LOW_CHROMA_MIN = 0.98


def sha256_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def sigmoid(value):
    return 1 / (1 + math.exp(-value)) if value >= 0 else math.exp(value) / (1 + math.exp(value))


def gray_u8(rgb):
    """Bit-exact OpenCV 4.x `cvtColor(RGB2GRAY)` for 8-bit input.

    OpenCV uses 15-bit fixed-point coefficients (R2Y=9798, G2Y=19235, B2Y=3735,
    yuv_shift=15) with round-half-up before the shift. Validated equal to
    `cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)` on all 333 group images (max abs diff 0),
    so this reproduces the pilot's tone map without an OpenCV dependency in the
    torch environment.
    """
    r32 = rgb.astype(np.int32)
    value = (r32[:, :, 0] * 9798 + r32[:, :, 1] * 19235 + r32[:, :, 2] * 3735
             + (1 << 14)) >> 15
    return np.clip(value, 0, 255).astype(np.uint8)


def tonemap(image):
    """Verbatim pilot implementation, with the gray step made OpenCV-exact."""
    rgb = np.asarray(image, dtype=np.uint8)
    brightness = gray_u8(rgb).astype(np.float32)
    bright = brightness > 200
    ratio = (200.0 + 0.4 * (brightness[bright] - 200.0)) / brightness[bright]
    transformed = rgb.copy()
    transformed[bright] = np.rint(rgb[bright] * ratio[:, None]).astype(np.uint8)
    return Image.fromarray(transformed), float(bright.mean())


def low_chroma_fraction(image):
    rgb = np.asarray(image, dtype=np.uint8)
    spread = rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2).astype(np.int16)
    return float((spread <= CHROMA_MAX).mean())


def hsv_red_present(image):
    """Frozen highest-version screen: any pixel with (H<=10 or H>=170) & S>=80 & V>=80.

    Uses OpenCV's own HSV conversion so the boundary matches the frozen candidate
    bit-for-bit. Imported lazily: this module must load in the torch environment,
    which has no OpenCV; the `hsv` stage is therefore run with the OpenCV env.
    """
    import cv2

    rgb = np.asarray(image, dtype=np.uint8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    mask = ((hue <= 10) | (hue >= 170)) & (sat >= 80) & (val >= 80)
    return int(mask.any())


def load_engine():
    sys.path.insert(0, str(PACKAGE / "01-代码"))
    from visual_inference_20261118 import VisualInference
    if VisualInference:
        pass
    return VisualInference


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def load_group(name):
    if name == "d284":
        return read_jsonl(R1 / "A_D284_recheck.jsonl"), ROOT_D284
    if name == "ind49":
        return read_jsonl(R1 / "A_C49_recheck.jsonl"), ROOT_C49
    raise SystemExit(f"unknown group {name}")


def pilot(args):
    controls = json.loads(CONTROLS.read_text(encoding="utf-8"))["groups"]
    VisualInference = load_engine()
    engine = VisualInference(PACKAGE / "02-权重")
    expected = {row["id"]: row for row in json.loads(
        PILOT.read_text(encoding="utf-8"))["rows"]}
    groups = {"historical_D": (R1 / "A_D284_recheck.jsonl", ROOT_D284),
              "independent_49": (R1 / "A_C49_recheck.jsonl", ROOT_C49)}
    results = []
    with tempfile.TemporaryDirectory(prefix="cfz_highlights_") as scratch:
        toned_path = Path(scratch) / "toned.png"
        for group, (evidence_path, root) in groups.items():
            evidence = {row["image_id"]: row for row in read_jsonl(evidence_path)}
            for key, old in controls[group]["slice"].items():
                record = evidence[key]
                source = root / record["path"]
                if sha256_file(source) != record["image_sha256"]:
                    raise SystemExit(f"image changed: {key}")
                original_score = engine.score(source)
                if abs(original_score - old["score"]) > 1e-12:
                    raise SystemExit(f"original score differs: {key} {original_score} vs {old['score']}")
                with Image.open(source, formats=["JPEG", "PNG"]) as handle:
                    image = ImageOps.exif_transpose(handle).convert("RGB")
                transformed, bright_fraction = tonemap(image)
                transformed.save(toned_path)
                compressed_score = engine.score(toned_path)
                reference = expected[key]
                results.append({
                    "group": group, "id": key, "image_sha256": record["image_sha256"],
                    "truth": old["truth"],
                    "original_score": original_score,
                    "compressed_score": compressed_score,
                    "pilot_compressed_score": reference["compressed_score"],
                    "compressed_matches_pilot": abs(compressed_score
                                                    - reference["compressed_score"]) <= 1e-12,
                    "delta": compressed_score - original_score,
                    "bright_fraction": bright_fraction,
                    "compressed_is_fire": int(compressed_score >= T_PURE),
                })
                print(f"  {key} orig={original_score:.6f} comp={compressed_score:.6f} "
                      f"pilot={reference['compressed_score']:.6f}", flush=True)
    mismatches = [row["id"] for row in results if not row["compressed_matches_pilot"]]
    payload = {
        "stage": "pilot_reproduction",
        "rule": "verbatim pilot tone map; no threshold fitting",
        "image_count": len(results),
        "pilot_mismatches": mismatches,
        "code_sha256": sha256_file(PACKAGE / "01-代码/visual_inference_20261118.py"),
        "weights": {
            "last.pt": sha256_file(PACKAGE / "02-权重/models/FINAL_VISUAL/last.pt"),
            "model.safetensors": sha256_file(PACKAGE / "02-权重/vision_weights/model.safetensors"),
        },
        "rows": results,
    }
    Path(args.receipt).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
    print(json.dumps({"images": len(results), "pilot_mismatches": mismatches,
                      "historical_fp_dropped": [row["id"] for row in results
                                                if row["truth"] == 0 and not row["compressed_is_fire"]],
                      "true_fire_dropped": [row["id"] for row in results
                                            if row["truth"] == 1 and not row["compressed_is_fire"]]},
                     ensure_ascii=False))
    return 0 if not mismatches else 1


def hsv_stage(args):
    rows, root = load_group(args.group)
    results = []
    for record in rows:
        source = root / record["path"]
        if sha256_file(source) != record["image_sha256"]:
            raise SystemExit(f"image changed: {record['image_id']}")
        with Image.open(source, formats=["JPEG", "PNG"]) as handle:
            image = ImageOps.exif_transpose(handle).convert("RGB")
        red = hsv_red_present(image)
        p = record["p"]
        results.append({"image_id": record["image_id"],
                        "p": p,
                        "pure_055": int(p >= T_PURE),
                        "hsv_red_present": red,
                        "hsv_055": int(p >= T_PURE and red),
                        "recorded_hsv": record.get("baseline_visual_hsv"),
                        "recorded_pure": record.get("baseline_visual")})
    disagreements = [row["image_id"] for row in results
                     if row["recorded_hsv"] is not None
                     and (row["hsv_055"] != row["recorded_hsv"]
                          or row["pure_055"] != row["recorded_pure"])]
    payload = {"stage": "hsv_baseline_recompute", "group": args.group,
               "rows": len(results), "disagreements": disagreements, "records": results}
    Path(args.output).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
    print(json.dumps({"group": args.group, "rows": len(results),
                      "disagreements": disagreements,
                      "pure_fire": sum(r["pure_055"] for r in results),
                      "hsv_fire": sum(r["hsv_055"] for r in results)}, ensure_ascii=False))
    return 0 if not disagreements else 1


def run_stage(args):
    rows, root = load_group(args.group)
    VisualInference = load_engine()
    engine = VisualInference(PACKAGE / "02-权重")
    started = time.perf_counter()
    results = []
    triggered_count = 0
    with tempfile.TemporaryDirectory(prefix="cfz_hl_") as scratch:
        toned_path = Path(scratch) / "toned.png"
        for index, record in enumerate(rows, start=1):
            source = root / record["path"]
            if sha256_file(source) != record["image_sha256"]:
                raise SystemExit(f"image changed: {record['image_id']}")
            p_original = record["p"]
            baseline = int(p_original >= T_PURE)
            entry = {
                "image_id": record["image_id"],
                "image_sha256": record["image_sha256"],
                "source_group": record.get("source_group"),
                "p_original": p_original,
                "p_compressed": None,
                "triggered": False,
                "low_chroma_fraction": None,
                "bright_fraction": None,
                "baseline_prediction": baseline,
                "candidate_prediction": baseline,
                "stage_status": None,
                "reason": None,
            }
            if p_original < T_TRIGGER:
                entry["stage_status"] = "not_triggered_low_score"
                entry["reason"] = ("kept_above_055" if baseline else "kept_below_055")
            else:
                with Image.open(source, formats=["JPEG", "PNG"]) as handle:
                    image = ImageOps.exif_transpose(handle).convert("RGB")
                fraction = low_chroma_fraction(image)
                entry["low_chroma_fraction"] = fraction
                if fraction < LOW_CHROMA_MIN:
                    entry["stage_status"] = "not_triggered_chroma"
                    entry["reason"] = ("kept_above_055" if baseline else "kept_below_055")
                else:
                    transformed, bright_fraction = tonemap(image)
                    transformed.save(toned_path)
                    p_compressed = engine.score(toned_path)
                    entry["triggered"] = True
                    entry["stage_status"] = "triggered_compressed"
                    entry["p_compressed"] = p_compressed
                    entry["bright_fraction"] = bright_fraction
                    candidate = int(p_compressed >= T_PURE)
                    entry["candidate_prediction"] = candidate
                    entry["reason"] = ("dropped_below_055" if candidate == 0
                                       else "kept_above_055")
                    triggered_count += 1
            results.append(entry)
            if index % 50 == 0 or index == len(rows):
                print(f"[{index}/{len(rows)}] triggered={triggered_count}", flush=True)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as handle:
        for entry in results:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    flips = [entry["image_id"] for entry in results
             if entry["candidate_prediction"] != entry["baseline_prediction"]]
    illegal = [entry["image_id"] for entry in results
               if entry["baseline_prediction"] == 0 and entry["candidate_prediction"] == 1]
    receipt = {
        "stage": "fixed_rule_run",
        "group": args.group,
        "rule": {"trigger_p_min": T_TRIGGER, "low_chroma_max_spread": CHROMA_MAX,
                 "low_chroma_min_fraction": LOW_CHROMA_MIN, "output_threshold": T_PURE,
                 "tone_map": "Y>200: Y'=200+0.4*(Y-200), RGB scaled by Y'/Y, rint uint8"},
        "rows": len(results),
        "triggered": triggered_count,
        "flips_1_to_0": len(flips),
        "illegal_0_to_1": illegal,
        "flipped_ids": flips,
        "seconds": round(time.perf_counter() - started, 3),
        "code_sha256": sha256_file(PACKAGE / "01-代码/visual_inference_20261118.py"),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "weights": {
            "last.pt": sha256_file(PACKAGE / "02-权重/models/FINAL_VISUAL/last.pt"),
            "model.safetensors": sha256_file(PACKAGE / "02-权重/vision_weights/model.safetensors"),
        },
        "output_jsonl": str(out),
        "output_sha256": sha256_file(out),
        "peak_cuda_reserved_mib": round(engine.peak_reserved_mib(), 1),
    }
    Path(args.receipt).write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in
                      ("group", "rows", "triggered", "flips_1_to_0", "illegal_0_to_1",
                       "seconds")}, ensure_ascii=False))
    return 0 if not illegal else 1


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="stage", required=True)
    p_pilot = sub.add_parser("pilot")
    p_pilot.add_argument("--receipt", required=True)
    p_hsv = sub.add_parser("hsv")
    p_hsv.add_argument("--group", required=True, choices=["d284", "ind49"])
    p_hsv.add_argument("--output", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--group", required=True, choices=["d284", "ind49"])
    p_run.add_argument("--output", required=True)
    p_run.add_argument("--receipt", required=True)
    args = parser.parse_args()
    if args.stage == "pilot":
        return pilot(args)
    if args.stage == "hsv":
        return hsv_stage(args)
    return run_stage(args)


if __name__ == "__main__":
    raise SystemExit(main())
