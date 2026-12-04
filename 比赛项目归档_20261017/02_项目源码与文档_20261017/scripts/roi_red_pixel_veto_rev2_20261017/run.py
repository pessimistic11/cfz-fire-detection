"""Recover frozen classifier views, then apply the rev2 fixed local red-pixel veto.

Execute this file directly: frozen pack code must be the first scripts package.
The selected view is an image-classification window, never an object detection box.

Rev2 keeps the original per-image 8+8+5 BF16 replay and adds a pre-registered
numeric gate: exact replay within 1e-6, or one adjacent BF16 grid step in the
maximum logit with full per-row evidence.  The old formal CSV never stored the
21 logits or the old max index, so the window definition is the replay model's
first argmax, not a claimed recovery of the old window.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import importlib
import importlib.metadata
import io
import json
import math
import platform
import struct
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

DATE = "20261017"
THRESHOLD = 0.55
TOLERANCE = 1e-6
SCOPE = "roi_red_pixel_veto_rev2_20261017"
GATE_VERSION = "rev2_bf16_one_step_20261017"
AUX_CAP = 0.002
RECONSTRUCTION_TOLERANCE = 1e-12
MAX_BF16_STEPS = 1
WINDOW_DEFINITION = ("replay model first-argmax on original oriented RGB; "
                     "old max index/logits not saved; exact old window not claimed")
GATE = {"version": GATE_VERSION, "exact_abs_tolerance": TOLERANCE,
        "exception_aux_cap": AUX_CAP, "max_bf16_steps": MAX_BF16_STEPS,
        "reconstruction_abs_tolerance": RECONSTRUCTION_TOLERANCE,
        "label_threshold": THRESHOLD}
RULE = "((H<=10)|(H>=170))&(S>=80)&(V>=80); keep if count>=1"


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def unique_pairs(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("Duplicate JSON key: " + key)
        value[key] = item
    return value


def parse_json(raw):
    return json.loads(raw, object_pairs_hook=unique_pairs,
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def read(path, expected=None, sha256=None):
    expected = expected or sha256
    raw = Path(path).read_bytes()
    if expected and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Input SHA mismatch: " + str(path))
    return parse_json(raw.decode("utf-8-sig"))


def write(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def table(spec):
    path = Path(spec["path"])
    if sha(path) != spec["sha256"]:
        raise ValueError("CSV SHA mismatch: " + str(path))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {r["file_name"]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate CSV member")
    return result


def validate_labels(value, names):
    if type(value) is not dict or set(value) != set(names):
        raise ValueError("Submission membership mismatch")
    if any(type(v) is not int or v not in (0, 1) for v in value.values()):
        raise ValueError("Exact integer labels required")


def views(w, h):
    result = [(0, 0, w, h)]
    for ratio, n in ((0.6, 2), (0.3, 4)):
        cw, ch = min(w, math.ceil(w * ratio)), min(h, math.ceil(h * ratio))
        for yi in range(n):
            for xi in range(n):
                x = math.floor(xi * (w - cw) / (n - 1) + 0.5)
                y = math.floor(yi * (h - ch) / (n - 1) + 0.5)
                result.append((x, y, x + cw, y + ch))
    return result


def red_count(image, box=None):
    if box is not None:
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height):
            raise ValueError("Invalid original-resolution view box")
        image = image.crop(box)
    array = np.asarray(image, dtype=np.uint8)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("RGB image required")
    hsv = cv2.cvtColor(array, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return int(np.count_nonzero(((h <= 10) | (h >= 170)) & (s >= 80) & (v >= 80)))


def stable_sigmoid(logit):
    if logit >= 0:
        return 1 / (1 + math.exp(-logit))
    exponential = math.exp(logit)
    return exponential / (1 + exponential)


def _f32_bits(value):
    if not math.isfinite(value):
        raise ValueError("Non-finite numeric value")
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def _bits_f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def bf16_bits(value):
    """Round a finite float to bfloat16 with round-to-nearest-even."""
    bits = _f32_bits(value)
    if (bits & 0x7F800000) == 0x7F800000:
        raise ValueError("Non-finite float32 value")
    lsb = (bits >> 16) & 1
    rounded = (bits + 0x7FFF + lsb) & 0xFFFF0000
    if (rounded & 0x7F800000) == 0x7F800000:
        raise ValueError("BF16 rounding overflow")
    return (rounded >> 16) & 0xFFFF


def bf16_value(bits):
    return _bits_f32((bits & 0xFFFF) << 16)


def bf16_key(bits):
    """Monotonic integer key; adjacent representable BF16 values differ by one."""
    bits &= 0xFFFF
    return (0xFFFF - bits) if (bits & 0x8000) else (bits | 0x8000)


def bits_from_key(key):
    if not (0 <= key <= 0xFFFF):
        raise ValueError("Invalid BF16 key")
    return (0xFFFF - key) if key < 0x8000 else (key & 0x7FFF)


def exception_gate(old_score, new_logit, new_score):
    """Apply the single pre-registered BF16 one-step exception.

    Returns the evidence dict; raises when any condition fails.  The auxiliary
    cap is a defensive bound: consistent adjacent BF16 sigmoids differ by at
    most about 0.00163078848, so it only rejects inconsistent inputs.
    """
    if not (0 < old_score < 1):
        raise ValueError("Old probability is 0 or 1; no logit reconstruction")
    reconstructed_logit = math.log(old_score) - math.log1p(-old_score)
    old_bits = bf16_bits(reconstructed_logit)
    old_grid = bf16_value(old_bits)
    reconstruction_error = abs(stable_sigmoid(old_grid) - old_score)
    if reconstruction_error > RECONSTRUCTION_TOLERANCE:
        raise ValueError("Old probability is not a BF16-grid sigmoid")
    new_bits = bf16_bits(new_logit)
    if bf16_value(new_bits) != new_logit:
        raise ValueError("New max logit is not exactly BF16-representable")
    distance = abs(bf16_key(old_bits) - bf16_key(new_bits))
    if distance != MAX_BF16_STEPS:
        raise ValueError("BF16 grid distance is not one step")
    if abs(new_score - old_score) > AUX_CAP:
        raise ValueError("Replay difference exceeds auxiliary cap")
    if int(new_score >= THRESHOLD) != int(old_score >= THRESHOLD):
        raise ValueError("Replay changed the T055 label")
    return {"branch": "bf16_one_step", "old_score": old_score,
            "replay_score": new_score, "abs_difference": abs(new_score - old_score),
            "old_logit_reconstructed": reconstructed_logit,
            "old_logit_bf16": old_grid,
            "new_logit_bf16": bf16_value(new_bits),
            "bf16_key_old": bf16_key(old_bits),
            "bf16_key_new": bf16_key(new_bits),
            "bf16_key_distance": distance,
            "old_probability_reconstruction_error": reconstruction_error,
            "auxiliary_cap": AUX_CAP}


def gate_result(logits, max_index, score, old_score):
    if len(logits) != 21 or not all(math.isfinite(value) for value in logits):
        raise ValueError("Invalid 21-view logits")
    best = max(range(21), key=lambda index: logits[index])
    if type(max_index) is not int or best != max_index:
        raise ValueError("First-argmax mismatch")
    expected = stable_sigmoid(logits[best])
    if score != expected:
        raise ValueError("Score/sigmoid mismatch")
    if not math.isfinite(old_score) or not (0 <= old_score <= 1):
        raise ValueError("Invalid reference probability")
    if int(score >= THRESHOLD) != int(old_score >= THRESHOLD):
        raise ValueError("Replay changed the T055 label")
    difference = abs(score - old_score)
    if difference <= TOLERANCE:
        return {"branch": "exact", "old_score": old_score,
                "replay_score": score, "abs_difference": difference,
                "old_logit_reconstructed": None, "old_logit_bf16": None,
                "new_logit_bf16": None, "bf16_key_old": None,
                "bf16_key_new": None, "bf16_key_distance": 0,
                "old_probability_reconstruction_error": None,
                "auxiliary_cap": AUX_CAP}
    return exception_gate(old_score, logits[best], score)


def source_hashes():
    folder = Path(__file__).parent
    return {name: sha(folder / name) for name in
            ("__init__.py", "run.py", "test_rule.py", "gallery.py")}


def base_inputs(protocol_path):
    p = read(protocol_path)
    if p["scope"] != SCOPE or p["rule"] != RULE:
        raise ValueError("Protocol rule/scope mismatch")
    if p["threshold"] != THRESHOLD or p["replay_abs_tolerance"] != TOLERANCE:
        raise ValueError("Frozen threshold/tolerance mismatch")
    if p.get("numeric_gate") != GATE or p.get("window_definition") != WINDOW_DEFINITION:
        raise ValueError("Numeric gate/window definition mismatch")
    baseline = read(**p["baseline"])
    manifest = read(**p["manifest"])
    records = {r["file_name"]: r for r in manifest["records"]}
    if len(records) != 5313 or len(records) != len(manifest["records"]):
        raise ValueError("Manifest must contain 5313 unique images")
    for name in records:
        if Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError("Unsafe image member")
    validate_labels(baseline, records)
    if sum(baseline.values()) != 1199:
        raise ValueError("Pinned T055 positive count mismatch")
    old = table(p["scores"])
    full = table(p["whole_pixels"])
    if set(old) != set(records) or set(full) != {n for n in baseline if baseline[n] == 1}:
        raise ValueError("Score/full-color membership mismatch")
    for n in records:
        s = float(old[n]["old_visual_score"])
        if not math.isfinite(s) or baseline[n] != int(s >= THRESHOLD):
            raise ValueError("T055 source score/label mismatch")
    for n, row in full.items():
        count = int(row["red_pixels"])
        if count < 0 or row["image_sha256"] != records[n]["sha256"]:
            raise ValueError("Full image color evidence mismatch")
        if int(row["candidate_label"]) != int(count > 0):
            raise ValueError("Full image color label mismatch")
    skipped = sorted(n for n in full if int(full[n]["red_pixels"]) == 0)
    needed = sorted(n for n in full if int(full[n]["red_pixels"]) > 0)
    if len(skipped) != 106 or len(needed) != 1093:
        raise ValueError("Pinned full-color counts mismatch")
    pack = Path(p["pack"]["path"])
    pack_manifest = read(pack / "pack_manifest_20261007.json", p["pack"]["manifest_sha256"])
    if pack_manifest["pack_sha256"] != p["pack"]["logical_sha256"]:
        raise ValueError("Wrong visual pack")
    for relative, info in pack_manifest["members"].items():
        path = pack / relative
        if path.stat().st_size != info["bytes"] or sha(path) != info["sha256"]:
            raise ValueError("Frozen pack member differs: " + relative)
    binding = {"protocol_sha256": sha(protocol_path), "source": source_hashes(),
        "pack_manifest_sha256": p["pack"]["manifest_sha256"],
        "pack_sha256": pack_manifest["pack_sha256"], "images": manifest["count"],
        "needed_names_sha256": digest(needed), "skipped_names_sha256": digest(skipped),
        "numeric_gate": GATE, "window_definition": WINDOW_DEFINITION}
    return p, baseline, records, old, full, skipped, needed, binding


def image_verified(root, rec):
    path = root / rec["file_name"]
    if path.stat().st_size != rec["bytes"] or sha(path) != rec["sha256"]:
        raise ValueError("Image bytes/SHA mismatch: " + rec["file_name"])
    with Image.open(path) as image:
        image.load()
        return ImageOps.exif_transpose(image).convert("RGB")


def frozen_predict(p):
    code = (Path(p["pack"]["path"]) / "code").resolve()
    if "scripts" in sys.modules:
        raise ValueError("Run this CLI directly; a scripts package was already imported")
    sys.path.insert(0, str(code))
    module = importlib.import_module("scripts.f1_candidate_delivery_20261007.predict")
    if Path(module.__file__).resolve() != code / "scripts/f1_candidate_delivery_20261007/predict.py":
        raise ValueError("Frozen prediction module path mismatch")
    return module


def environment():
    import torch
    if not torch.cuda.is_available():
        raise ValueError("CUDA GPU is unavailable; local GPU smoke/run cannot start")
    if not torch.cuda.is_bf16_supported():
        raise ValueError("CUDA BF16 is unsupported; do not change frozen precision")
    driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                            check=True, capture_output=True, text=True, timeout=20).stdout.strip()
    return {"python": platform.python_version(), "platform": platform.platform(),
        "packages": {n: importlib.metadata.version(n) for n in
                     ("torch", "torchvision", "transformers", "numpy", "Pillow", "opencv-python")},
        "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
        "cuda_available": True, "bf16_supported": True, "driver_version": driver,
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32}


def scored_row(name, rec, old_score, image, score):
    gate = gate_result(score["view_logits"], score["max_index"], score["score"], old_score)
    boxes = views(*image.size)
    box = boxes[score["max_index"]]
    count = red_count(image, box)
    return {"file_name": name, "image_sha256": rec["sha256"],
        "width": image.width, "height": image.height, "old_score": old_score,
        "replay_score": score["score"], "abs_difference": abs(old_score - score["score"]),
        "view_logits": score["view_logits"], "max_index": score["max_index"],
        "view_box": list(box), "roi_red_pixels": count,
        "candidate_label": int(count > 0), "gate_branch": gate["branch"], "gate": gate}


def smoke(protocol_path, out):
    p, *_, binding = base_inputs(protocol_path)
    out.mkdir(parents=True, exist_ok=False)
    write(out / "binding_20261017.json", binding)
    plan = read(**p["smoke_plan"])
    reference = table(p["smoke_scores"])
    selected = [m for s in plan["shards"] for m in s["members"]][:12]
    predictor = frozen_predict(p)
    env = environment()
    import torch
    torch.cuda.reset_peak_memory_stats()
    model = predictor.load_visual(Path(p["pack"]["path"]))
    started = time.perf_counter()
    rows = []
    for name, expected_sha in selected:
        path = Path(plan["images_root"]) / name
        if sha(path) != expected_sha:
            raise ValueError("Smoke image SHA mismatch")
        image = predictor.load_image(path)
        boxes = predictor.views_for(image)
        if boxes != views(*image.size):
            raise ValueError("Frozen view geometry differs")
        score = predictor.score_visual(model, image, boxes)
        row = scored_row(name, {"sha256": expected_sha},
                         float(reference[name]["old_visual_score"]), image, score)
        rows.append(row)
        print(f"smoke {len(rows)}/12 {name} diff={row['abs_difference']:.3g}", flush=True)
    seconds = time.perf_counter() - started
    write(out / "smoke_receipt_20261017.json", {"pass": True, "binding": binding,
        "binding_sha256": digest(binding), "environment": env, "records": rows,
        "count": 12, "seconds": seconds, "seconds_per_image": seconds / 12,
        "formal_images_forwarded": 0, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "completed_utc": now()})


def validate_smoke(p, smoke_receipt, binding):
    if (smoke_receipt.get("pass") is not True or smoke_receipt.get("binding") != binding or
            smoke_receipt.get("binding_sha256") != digest(binding) or smoke_receipt.get("count") != 12):
        raise ValueError("Valid bound smoke receipt required")
    plan = read(**p["smoke_plan"])
    reference = table(p["smoke_scores"])
    selected = [m for s in plan["shards"] for m in s["members"]][:12]
    rows = smoke_receipt.get("records", [])
    if len(rows) != 12 or [r.get("file_name") for r in rows] != [m[0] for m in selected]:
        raise ValueError("Smoke receipt selected training members mismatch")
    for row, (name, expected_sha) in zip(rows, selected):
        old = float(reference[name]["old_visual_score"])
        if row["image_sha256"] != expected_sha or row["old_score"] != old:
            raise ValueError("Smoke receipt image/reference mismatch")
        gate = gate_result(row["view_logits"], row["max_index"], row["replay_score"], old)
        if row.get("gate") != gate or row.get("gate_branch") != gate["branch"]:
            raise ValueError("Smoke receipt numeric gate mismatch")
        if row["view_box"] != list(views(row["width"], row["height"])[row["max_index"]]):
            raise ValueError("Smoke receipt selected view mismatch")


def final_directory(out, requested=None):
    dest = requested or out / "finalized_20261017"
    if not dest.resolve().is_relative_to(out.resolve()) or dest.resolve() == out.resolve():
        raise ValueError("Final output must be a new child directory inside run root")
    return dest


def verify_completed(out, dest, binding):
    receipt = read(dest / f"execution_receipt_{DATE}.json")
    if receipt.get("pass") is not True or receipt.get("binding") != binding:
        raise ValueError("Completed output receipt/binding mismatch")
    if receipt.get("progress_sha256") != sha(out / "view_progress_20261017.jsonl"):
        raise ValueError("Completed output progress SHA mismatch")
    if not receipt.get("artifacts"):
        raise ValueError("Completed output has no artifacts")
    for rel, info in receipt["artifacts"].items():
        path = dest / rel
        if not path.resolve().is_relative_to(dest.resolve()):
            raise ValueError("Unsafe completed output member")
        if not path.is_file() or path.stat().st_size != info["bytes"] or sha(path) != info["sha256"]:
            raise ValueError("Completed output artifact damaged: " + rel)
    if f"V_official_T055_ROI_RED_VETO_{DATE}.json" not in receipt["artifacts"]:
        raise ValueError("Completed output candidate is missing")
    return receipt


def validate_progress(path, binding, needed, records, old):
    result = {}
    if not path.exists():
        return result
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                item = parse_json(line)
                row = item["row"]
                name = row["file_name"]
                if item["binding_sha256"] != digest(binding) or item["row_sha256"] != digest(row):
                    raise ValueError("Progress binding/row hash mismatch")
                if name not in needed or name in result or row["image_sha256"] != records[name]["sha256"]:
                    raise ValueError("Progress image/member mismatch")
                reference_score = float(old[name]["old_visual_score"])
                gate = gate_result(row["view_logits"], row["max_index"],
                                   row["replay_score"], reference_score)
                if row.get("gate") != gate or row.get("gate_branch") != gate["branch"]:
                    raise ValueError("Progress numeric gate mismatch")
                if row["old_score"] != reference_score:
                    raise ValueError("Progress reference score mismatch")
                if row["abs_difference"] != abs(row["old_score"] - row["replay_score"]):
                    raise ValueError("Progress difference mismatch")
                if row["view_box"] != list(views(row["width"], row["height"])[row["max_index"]]):
                    raise ValueError("Progress box mismatch")
                if type(row["roi_red_pixels"]) is not int or row["roi_red_pixels"] < 0:
                    raise ValueError("Progress color count invalid")
                if type(row["candidate_label"]) is not int or row["candidate_label"] != int(row["roi_red_pixels"] > 0):
                    raise ValueError("Progress label invalid")
                result[name] = row
            except Exception as error:
                raise ValueError(f"Corrupt progress line {number}; preserve attempt: {error}") from error
    return result


def run(protocol_path, out, smoke_path, resume):
    p, baseline, records, old, full, skipped, needed, binding = base_inputs(protocol_path)
    smoke_receipt = read(smoke_path)
    validate_smoke(p, smoke_receipt, binding)
    predictor = frozen_predict(p)
    env = environment()
    if smoke_receipt["environment"] != env:
        raise ValueError("Runtime environment differs from smoke")
    if resume:
        if read(out / "binding_20261017.json") != binding:
            raise ValueError("Resume binding mismatch")
        if read(out / "environment_20261017.json") != env:
            raise ValueError("Resume environment mismatch")
        if read(out / "smoke_binding_20261017.json")["sha256"] != sha(smoke_path):
            raise ValueError("Resume smoke receipt SHA mismatch")
    else:
        out.mkdir(parents=True, exist_ok=False)
        write(out / "binding_20261017.json", binding)
        write(out / "environment_20261017.json", env)
        write(out / "smoke_binding_20261017.json", {"path": str(smoke_path), "sha256": sha(smoke_path)})
    progress = out / "view_progress_20261017.jsonl"
    rows = validate_progress(progress, binding, needed, records, old)
    seconds, peak = 0.0, 0
    if len(rows) == len(needed):
        print("All valid forwards already present; no GPU re-forward.", flush=True)
    else:
        import torch
        torch.cuda.reset_peak_memory_stats()
        model = predictor.load_visual(Path(p["pack"]["path"]))
        cv2.setNumThreads(1)
        started = time.perf_counter()
        with progress.open("a", encoding="utf-8", newline="\n") as stream:
            for name in needed:
                if name in rows:
                    continue
                rec = records[name]
                image = image_verified(Path(p["images_root"]), rec)
                boxes = predictor.views_for(image)
                if boxes != views(*image.size):
                    raise ValueError("Frozen view geometry differs")
                score = predictor.score_visual(model, image, boxes)
                row = scored_row(name, rec, float(old[name]["old_visual_score"]), image, score)
                item = {"binding_sha256": digest(binding), "row_sha256": digest(row), "row": row}
                stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
                stream.flush()
                rows[name] = row
                if len(rows) % 25 == 0 or len(rows) == len(needed):
                    print(f"scored {len(rows)}/{len(needed)} elapsed_this_run={time.perf_counter()-started:.1f}s", flush=True)
        del model
        seconds = time.perf_counter() - started
        peak = torch.cuda.max_memory_allocated()
    exact = sum(1 for row in rows.values() if row["gate_branch"] == "exact")
    exceptions = sorted(name for name in needed if rows[name]["gate_branch"] == "bf16_one_step")
    receipt_path = out / "forward_receipt_20261017.json"
    if receipt_path.exists():
        receipt = read(receipt_path)
        if (receipt.get("pass") is not True or receipt.get("binding") != binding
                or receipt.get("count") != len(rows)):
            raise ValueError("Forward receipt mismatch")
    else:
        write(receipt_path, {"pass": True, "binding": binding,
              "environment": env, "count": len(rows),
              "exact_count": exact, "exception_count": len(exceptions),
              "exception_names_sha256": digest(exceptions),
              "max_abs_difference": max(row["abs_difference"] for row in rows.values()),
              "max_exception_abs_difference": max(
                  (rows[name]["abs_difference"] for name in exceptions), default=0.0),
              "max_bf16_key_distance": max(
                  row["gate"]["bf16_key_distance"] for row in rows.values()),
              "peak_allocated_bytes": peak, "seconds_this_run": seconds,
              "gate_version": GATE_VERSION, "completed_utc": now()})
    print(json.dumps({"scored": len(rows), "exact": exact,
        "exceptions": len(exceptions),
        "next": "run verify-exceptions, then finalize"}, ensure_ascii=False), flush=True)


def verify_exceptions(protocol_path, out):
    p, baseline, records, old, full, skipped, needed, binding = base_inputs(protocol_path)
    if read(out / "binding_20261017.json") != binding:
        raise ValueError("Exception replay binding mismatch")
    rows = validate_progress(out / "view_progress_20261017.jsonl", binding, needed, records, old)
    if set(rows) != set(needed):
        raise ValueError("Not all required forwards are valid; no exception replay")
    receipt_path = out / "exception_replay_20261017.json"
    if receipt_path.exists():
        raise ValueError("Preserve existing exception replay receipt")
    exceptions = sorted(name for name in needed if rows[name]["gate_branch"] == "bf16_one_step")
    if not exceptions:
        write(receipt_path, {"pass": True, "binding": binding, "count": 0,
            "exception_names_sha256": digest([]), "model_loaded": False,
            "gate_version": GATE_VERSION, "completed_utc": now()})
        print("No BF16 exception rows; empty replay receipt written.", flush=True)
        return
    predictor = frozen_predict(p)
    env = environment()
    import torch
    torch.cuda.reset_peak_memory_stats()
    model = predictor.load_visual(Path(p["pack"]["path"]))
    cv2.setNumThreads(1)
    started = time.perf_counter()
    replay_records = []
    for name in exceptions:
        rec = records[name]
        image = image_verified(Path(p["images_root"]), rec)
        boxes = predictor.views_for(image)
        if boxes != views(*image.size):
            raise ValueError("Frozen view geometry differs")
        score = predictor.score_visual(model, image, boxes)
        replay = scored_row(name, rec, float(old[name]["old_visual_score"]), image, score)
        first = rows[name]
        if replay != first:
            raise ValueError("Exception replay mismatch: " + name)
        replay_records.append({"file_name": name,
            "first_row_sha256": digest(first),
            "replay_row_sha256": digest(replay), "equal": True})
    del model
    write(receipt_path, {"pass": True, "binding": binding, "count": len(exceptions),
        "exception_names_sha256": digest(exceptions), "model_loaded": True,
        "environment": env, "records": replay_records,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "seconds": time.perf_counter() - started,
        "gate_version": GATE_VERSION, "completed_utc": now()})
    print(json.dumps({"exceptions": len(exceptions), "replayed": len(replay_records),
        "pass": True}, ensure_ascii=False), flush=True)


def finalize(protocol_path, out, final_out=None):
    p, baseline, records, old, full, skipped, needed, binding = base_inputs(protocol_path)
    if read(out / "binding_20261017.json") != binding:
        raise ValueError("Finalize binding mismatch")
    rows = validate_progress(out / "view_progress_20261017.jsonl", binding, needed, records, old)
    if set(rows) != set(needed):
        raise ValueError("Not all required forwards are valid; no candidate")
    forward_receipt = read(out / "forward_receipt_20261017.json")
    if (forward_receipt.get("pass") is not True or forward_receipt.get("binding") != binding
            or forward_receipt.get("count") != len(rows)):
        raise ValueError("Forward receipt mismatch")
    exceptions = sorted(name for name in needed if rows[name]["gate_branch"] == "bf16_one_step")
    exception_path = out / "exception_replay_20261017.json"
    if not exception_path.exists():
        raise ValueError("Exception replay receipt is missing")
    exception_receipt = read(exception_path)
    if (exception_receipt.get("pass") is not True
            or exception_receipt.get("binding") != binding
            or exception_receipt.get("count") != len(exceptions)
            or exception_receipt.get("exception_names_sha256") != digest(exceptions)
            or exception_receipt.get("model_loaded") != bool(exceptions)):
        raise ValueError("Exception replay receipt mismatch")
    if exceptions:
        replay_records = exception_receipt.get("records", [])
        if [record.get("file_name") for record in replay_records] != exceptions:
            raise ValueError("Exception replay member order mismatch")
        for record in replay_records:
            name = record["file_name"]
            expected = digest(rows[name])
            if (record.get("first_row_sha256") != expected
                    or record.get("replay_row_sha256") != expected
                    or record.get("equal") is not True):
                raise ValueError("Exception replay row mismatch: " + name)
    exact_count = sum(1 for row in rows.values() if row["gate_branch"] == "exact")
    max_exception_difference = max(
        (rows[name]["abs_difference"] for name in exceptions), default=0.0)
    max_bf16_key_distance = max(
        row["gate"]["bf16_key_distance"] for row in rows.values())
    dest = final_directory(out, final_out)
    if dest.exists():
        verify_completed(out, dest, binding)
        print("Completed output validated; no repeated export.", flush=True)
        return
    dest.mkdir(exist_ok=False)
    candidate = dict(baseline)
    removed = []
    for name in skipped:
        image = image_verified(Path(p["images_root"]), records[name])
        if red_count(image) != 0:
            raise ValueError("Whole-image zero-red skip proof failed")
        candidate[name] = 0
        removed.append({"file_name": name, "image_sha256": records[name]["sha256"],
            "old_score": float(old[name]["old_visual_score"]), "reason": "whole_image_zero_red",
            "max_index": None, "view_box": None, "roi_red_pixels": 0})
    new_removed = []
    for name in needed:
        row = rows[name]
        image = image_verified(Path(p["images_root"]), records[name])
        if image.size != (row["width"], row["height"]) or red_count(image, row["view_box"]) != row["roi_red_pixels"]:
            raise ValueError("Saved ROI color evidence does not recompute")
        candidate[name] = row["candidate_label"]
        if candidate[name] == 0:
            item = dict(row, reason="selected_view_zero_red")
            removed.append(item)
            new_removed.append(item)
    for row in removed:
        row["selected_box"] = row["view_box"]
        row["origin"] = "whole_image" if row["view_box"] is None else "selected_view"
        row["old_visual_score"] = row["old_score"]
    validate_labels(candidate, records)
    if any(candidate[n] != 0 for n in baseline if baseline[n] == 0):
        raise ValueError("Original negative label changed")
    write(dest / f"removed_images_{DATE}.json", {"count": len(removed), "records": removed})
    write(dest / f"new_local_removed_images_{DATE}.json", {"count": len(new_removed), "records": new_removed})
    fields = ["file_name", "image_sha256", "reason", "old_score", "max_index", "view_box", "roi_red_pixels"]
    with (dest / f"removed_images_{DATE}.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(removed)
    import importlib.util
    gallery_path = Path(__file__).with_name("gallery.py")
    spec = importlib.util.spec_from_file_location("roi_red_gallery_20261017", gallery_path)
    gallery_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gallery_module)
    gallery_result = gallery_module.export_gallery(dest, Path(p["images_root"]), records, removed)
    # Candidate is written last, only after all numerical and CPU evidence checks.
    path = dest / f"V_official_T055_ROI_RED_VETO_{DATE}.json"
    write(path, candidate)
    artifacts = {f.relative_to(dest).as_posix(): {"sha256": sha(f), "bytes": f.stat().st_size}
                 for f in sorted(dest.rglob("*")) if f.is_file()}
    write(dest / f"execution_receipt_{DATE}.json", {"pass": True,
        "status": "ENGINEERING_READY_FOR_INDEPENDENT_REVIEW", "binding": binding,
        "progress_sha256": sha(out / "view_progress_20261017.jsonl"), "total": 5313,
        "baseline_positive": 1199, "forwarded": len(rows), "whole_image_removed": len(skipped),
        "new_local_removed": len(new_removed), "total_removed": len(removed),
        "positive": sum(candidate.values()), "negative": len(candidate)-sum(candidate.values()),
        "max_score_abs_difference": max(r["abs_difference"] for r in rows.values()),
        "gate_version": GATE_VERSION, "exact_count": exact_count,
        "exception_count": len(exceptions),
        "max_exception_abs_difference": max_exception_difference,
        "max_bf16_key_distance": max_bf16_key_distance,
        "forward_receipt_sha256": sha(out / "forward_receipt_20261017.json"),
        "exception_replay_sha256": sha(exception_path),
        "window_definition": WINDOW_DEFINITION,
        "full_image_argmax": sum(r["max_index"] == 0 for r in rows.values()),
        "artifacts": artifacts, "official_score": None, "uploaded": False,
        "gallery": gallery_result,
        "local_window_is_detection_box": False, "completed_utc": now()})
    print(json.dumps({"positive": sum(candidate.values()), "removed": len(removed),
        "new_local_removed": len(new_removed), "candidate": str(path)}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "run", "verify-exceptions", "finalize"))
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--out", "--run-root", dest="out", required=True, type=Path)
    parser.add_argument("--smoke-receipt", "--smoke", dest="smoke_receipt", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--final-out", type=Path, help="Fresh child of run root for CPU-only export recovery")
    args = parser.parse_args()
    try:
        if args.action == "smoke":
            smoke(args.protocol, args.out)
        elif args.action == "run":
            if not args.smoke_receipt:
                parser.error("run requires --smoke-receipt")
            run(args.protocol, args.out, args.smoke_receipt, args.resume)
        elif args.action == "verify-exceptions":
            verify_exceptions(args.protocol, args.out)
        else:
            finalize(args.protocol, args.out, args.final_out)
    except Exception as error:
        print(f"STOP: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        raise


if __name__ == "__main__":
    main()
