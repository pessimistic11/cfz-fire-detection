"""Local diagnostic collection for the frozen V_official 21-view classifier.

This entry is diagnostic-only.  It reuses the already reviewed 457 rev2 rows,
forwards the remaining 636 T055-positive members, and records every numeric
anomaly.  It never exports a submission, candidate, or finalize artifact.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import importlib.metadata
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
from PIL import Image, ImageOps

DATE = "20261017"
THRESHOLD = 0.55
TOLERANCE = 1e-6
SCOPE = "roi_red_pixel_veto_diagnostic_20261017"
GATE_VERSION = "rev2_bf16_one_step_20261017"
AUX_CAP = 0.002
RECONSTRUCTION_TOLERANCE = 1e-12
MAX_BF16_STEPS = 1
ANOMALY_REPLAY_CAP = 20
WINDOW_DEFINITION = ("replay model first-argmax on original oriented RGB; "
                     "old max index/logits not saved; exact old window not claimed")
GATE = {"version": GATE_VERSION, "exact_abs_tolerance": TOLERANCE,
        "exception_aux_cap": AUX_CAP, "max_bf16_steps": MAX_BF16_STEPS,
        "reconstruction_abs_tolerance": RECONSTRUCTION_TOLERANCE,
        "label_threshold": THRESHOLD}
RULE = "((H<=10)|(H>=170))&(S>=80)&(V>=80); keep if count>=1"
REV2_PROGRESS_SHA = "4f946429c5981dbd1334e73facf2570e008f2c2ebb13e9856b52963b25ae9225"
REV2_BINDING_SHA = "7cabb72ca7cb9c18ebeb5f3a7c4cba2fe2d7519315468b2b9651b0e61c670c90"
REV2_PROTOCOL_SHA = "ea3ebcb42c6760db32f29695e5ad0bf75dbdccf2bd2adb13232519d6487c2924"
REUSE_COUNT = 457
NEW_COUNT = 636
TOTAL_COUNT = 1093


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
    bits &= 0xFFFF
    return (0xFFFF - bits) if (bits & 0x8000) else (bits | 0x8000)


def bits_from_key(key):
    if not (0 <= key <= 0xFFFF):
        raise ValueError("Invalid BF16 key")
    return (0xFFFF - key) if key < 0x8000 else (key & 0x7FFF)


def source_hashes():
    folder = Path(__file__).parent
    return {name: sha(folder / name) for name in
            ("__init__.py", "run_diagnostic.py", "test_rule.py")}


def shard_plans(root):
    root = Path(root)
    plans = {}
    names = {}
    for index in range(11):
        path = root / f"shard_{index:02d}" / "chunk_images_20261014.json"
        if not path.is_file():
            raise ValueError("Missing shard plan: " + str(path))
        plans[f"shard_{index:02d}"] = sha(path)
        items = parse_json(path.read_text(encoding="utf-8-sig"))
        if not isinstance(items, list):
            raise ValueError("Shard plan must be a list: " + str(path))
        for item in items:
            name = Path(item).name
            if name in names:
                raise ValueError("Duplicate image across shard plans: " + name)
            names[name] = f"shard_{index:02d}"
    return plans, names


def base_inputs(protocol_path):
    p = read(protocol_path)
    if p["scope"] != SCOPE or p["rule"] != RULE:
        raise ValueError("Protocol rule/scope mismatch")
    if p["threshold"] != THRESHOLD or p["replay_abs_tolerance"] != TOLERANCE:
        raise ValueError("Frozen threshold/tolerance mismatch")
    if p.get("numeric_gate") != GATE or p.get("window_definition") != WINDOW_DEFINITION:
        raise ValueError("Numeric gate/window definition mismatch")
    if p.get("rev2_progress", {}).get("sha256") != REV2_PROGRESS_SHA:
        raise ValueError("Rev2 progress SHA pin mismatch")
    if p.get("rev2_binding_sha256") != REV2_BINDING_SHA:
        raise ValueError("Rev2 binding pin mismatch")
    if p.get("rev2_protocol_sha256") != REV2_PROTOCOL_SHA:
        raise ValueError("Rev2 protocol pin mismatch")
    if (p.get("reuse_count"), p.get("new_forward_count"), p.get("total_count"),
            p.get("anomaly_replay_cap")) != (REUSE_COUNT, NEW_COUNT, TOTAL_COUNT, ANOMALY_REPLAY_CAP):
        raise ValueError("Diagnostic count/cap pin mismatch")
    if p.get("candidate_generated") is not False or p.get("uploaded") is not False:
        raise ValueError("Diagnostic protocol must forbid candidate/upload")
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
    plans, shards = shard_plans(p["shard_plan_root"])
    if set(shards) != set(records):
        raise ValueError("Shard plan coverage differs from 5313 manifest")
    if any(name not in shards for name in needed):
        raise ValueError("Needed member missing from shard plans")
    binding = {"protocol_sha256": sha(protocol_path), "source": source_hashes(),
        "pack_manifest_sha256": p["pack"]["manifest_sha256"],
        "pack_sha256": pack_manifest["pack_sha256"], "images": manifest["count"],
        "needed_names_sha256": digest(needed), "skipped_names_sha256": digest(skipped),
        "reused_names_sha256": digest(needed[:REUSE_COUNT]),
        "new_names_sha256": digest(needed[REUSE_COUNT:]),
        "numeric_gate": GATE, "window_definition": WINDOW_DEFINITION,
        "rev2_progress_sha256": REV2_PROGRESS_SHA,
        "rev2_binding_sha256": REV2_BINDING_SHA,
        "rev2_protocol_sha256": REV2_PROTOCOL_SHA,
        "reuse_count": REUSE_COUNT, "new_forward_count": NEW_COUNT,
        "total_count": TOTAL_COUNT, "anomaly_replay_cap": ANOMALY_REPLAY_CAP,
        "shard_plan_sha256": digest(plans), "shard_plans": plans,
        "diagnostic_only": True, "candidate_generated": False, "uploaded": False}
    return p, baseline, records, old, full, skipped, needed, shards, binding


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
        raise ValueError("CUDA GPU is unavailable; diagnostic forward cannot start")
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


def numerical_evidence(old_score, new_logit, new_score):
    evidence = {"old_score": old_score, "replay_score": new_score,
                "abs_difference": abs(new_score - old_score),
                "old_logit_reconstructed": None, "old_logit_bf16": None,
                "new_logit_bf16": None, "bf16_key_old": None,
                "bf16_key_new": None, "bf16_key_distance": None,
                "old_probability_reconstruction_error": None,
                "auxiliary_cap": AUX_CAP}
    new_bits = bf16_bits(new_logit)
    evidence["new_logit_bf16"] = bf16_value(new_bits)
    evidence["bf16_key_new"] = bf16_key(new_bits)
    if 0 < old_score < 1:
        reconstructed = math.log(old_score) - math.log1p(-old_score)
        old_bits = bf16_bits(reconstructed)
        old_grid = bf16_value(old_bits)
        evidence["old_logit_reconstructed"] = reconstructed
        evidence["old_logit_bf16"] = old_grid
        evidence["old_probability_reconstruction_error"] = abs(stable_sigmoid(old_grid) - old_score)
        evidence["bf16_key_old"] = bf16_key(old_bits)
        evidence["bf16_key_distance"] = abs(bf16_key(old_bits) - bf16_key(new_bits))
    return evidence


def diagnostic_gate(logits, max_index, score, old_score):
    """Classify a replay as exact, one-step, or gross; hard errors still raise."""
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
    old_label = int(old_score >= THRESHOLD)
    replay_label = int(score >= THRESHOLD)
    label_changed = old_label != replay_label
    evidence = numerical_evidence(old_score, logits[best], score)
    evidence["old_label"] = old_label
    evidence["replay_label"] = replay_label
    evidence["label_changed"] = label_changed
    difference = abs(score - old_score)
    if difference <= TOLERANCE:
        if label_changed:
            evidence.update(branch="gross_score_mismatch", reason="label_changed",
                            one_step_numeric_pass=True)
        else:
            evidence.update(branch="exact", reason=None, one_step_numeric_pass=True)
        return evidence
    reasons = []
    if not (0 < old_score < 1):
        reasons.append("old_probability_0_or_1")
    elif evidence["old_probability_reconstruction_error"] > RECONSTRUCTION_TOLERANCE:
        reasons.append("bad_reconstruction")
    if evidence["new_logit_bf16"] != logits[best]:
        reasons.append("new_logit_not_bf16")
    if evidence["bf16_key_distance"] is None:
        reasons.append("no_bf16_distance")
    elif evidence["bf16_key_distance"] != MAX_BF16_STEPS:
        reasons.append("bf16_distance_" + str(evidence["bf16_key_distance"]))
    if difference > AUX_CAP:
        reasons.append("aux_cap")
    if label_changed:
        reasons.append("label_changed")
    numeric_reasons = [reason for reason in reasons if reason != "label_changed"]
    if not reasons:
        evidence.update(branch="bf16_one_step", reason=None, one_step_numeric_pass=True)
    else:
        evidence.update(branch="gross_score_mismatch", reason=";".join(reasons),
                        one_step_numeric_pass=not numeric_reasons)
    return evidence


def diagnostic_row(name, rec, old_score, image, score, whole_red, shard, source):
    gate = diagnostic_gate(score["view_logits"], score["max_index"], score["score"], old_score)
    box = views(*image.size)[score["max_index"]]
    roi = red_count(image, box)
    old_label = int(old_score >= THRESHOLD)
    replay_label = int(score["score"] >= THRESHOLD)
    logit_difference = (abs(gate["old_logit_reconstructed"] - score["view_logits"][score["max_index"]])
                        if gate["old_logit_reconstructed"] is not None else None)
    row = {"file_name": name, "image_sha256": rec["sha256"],
        "width": image.width, "height": image.height, "old_score": old_score,
        "replay_score": score["score"], "abs_difference": abs(old_score - score["score"]),
        "view_logits": score["view_logits"], "max_index": score["max_index"],
        "view_box": list(box), "roi_red_pixels": roi, "whole_red_pixels": whole_red,
        "roi_keep_label": int(roi > 0), "old_label": old_label,
        "replay_label": replay_label, "label_changed": old_label != replay_label,
        "old_logit_reconstructed": gate["old_logit_reconstructed"],
        "old_logit_bf16": gate["old_logit_bf16"], "new_logit_bf16": gate["new_logit_bf16"],
        "bf16_key_old": gate["bf16_key_old"], "bf16_key_new": gate["bf16_key_new"],
        "bf16_key_distance": gate["bf16_key_distance"],
        "old_probability_reconstruction_error": gate["old_probability_reconstruction_error"],
        "logit_difference": logit_difference, "gate_branch": gate["branch"],
        "reject_reason": gate["reason"], "one_step_numeric_pass": gate["one_step_numeric_pass"],
        "gate": gate, "shard": shard, "source_kind": source["kind"],
        "source_progress": source.get("progress"), "source_progress_sha256": source.get("progress_sha256"),
        "source_line": source.get("line"), "source_row_sha256": source.get("row_sha256"),
        "runtime_seconds": source.get("runtime_seconds")}
    return row


def reuse_rows(protocol, binding, needed, records, old, full, images_root, shard):
    rev2_progress = Path(protocol["rev2_progress"]["path"])
    if sha(rev2_progress) != REV2_PROGRESS_SHA:
        raise ValueError("Rev2 progress SHA changed")
    items = []
    with rev2_progress.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                item = parse_json(line)
            except Exception as error:
                raise ValueError(f"Corrupt rev2 progress line {number}: {error}") from error
            if item.get("binding_sha256") != REV2_BINDING_SHA:
                raise ValueError(f"Rev2 progress binding mismatch: line {number}")
            row = item["row"]
            if item.get("row_sha256") != digest(row):
                raise ValueError(f"Rev2 progress row SHA mismatch: line {number}")
            items.append((number, item))
    if len(items) != REUSE_COUNT:
        raise ValueError("Rev2 reuse count mismatch")
    names = [item["row"]["file_name"] for _, item in items]
    if names != needed[:REUSE_COUNT]:
        raise ValueError("Rev2 progress is not the first 457 needed members")
    rows = {}
    for number, item in items:
        row = item["row"]
        name = row["file_name"]
        rec = records[name]
        if row["image_sha256"] != rec["sha256"]:
            raise ValueError("Reused image SHA mismatch: " + name)
        old_score = float(old[name]["old_visual_score"])
        if row["old_score"] != old_score:
            raise ValueError("Reused reference score mismatch: " + name)
        if row["abs_difference"] != abs(row["old_score"] - row["replay_score"]):
            raise ValueError("Reused difference mismatch: " + name)
        if row["view_box"] != list(views(row["width"], row["height"])[row["max_index"]]):
            raise ValueError("Reused view box mismatch: " + name)
        image = image_verified(images_root, rec)
        if (image.width, image.height) != (row["width"], row["height"]):
            raise ValueError("Reused image dimensions mismatch: " + name)
        whole = red_count(image)
        if whole != int(full[name]["red_pixels"]):
            raise ValueError("Reused whole-image color mismatch: " + name)
        gate = diagnostic_gate(row["view_logits"], row["max_index"],
                               row["replay_score"], old_score)
        if row["gate_branch"] != row["gate"].get("branch"):
            raise ValueError("Reused stored gate branch mismatch: " + name)
        if gate["branch"] != row["gate_branch"]:
            raise ValueError("Reused gate branch mismatch: " + name)
        if gate["bf16_key_distance"] != row["gate"]["bf16_key_distance"]:
            raise ValueError("Reused BF16 distance mismatch: " + name)
        if row["gate"].get("old_score") != row["old_score"] or row["gate"].get("replay_score") != row["replay_score"]:
            raise ValueError("Reused stored gate fields mismatch: " + name)
        if type(row["roi_red_pixels"]) is not int or row["roi_red_pixels"] < 0:
            raise ValueError("Reused color count invalid: " + name)
        if type(row["candidate_label"]) is not int or row["candidate_label"] != int(row["roi_red_pixels"] > 0):
            raise ValueError("Reused color label invalid: " + name)
        diag = diagnostic_row(name, rec, old_score, image, {
            "view_logits": row["view_logits"], "max_index": row["max_index"],
            "score": row["replay_score"]}, whole, shard[name], {
            "kind": "rev2_reused", "progress": str(rev2_progress),
            "progress_sha256": REV2_PROGRESS_SHA, "line": number,
            "row_sha256": item["row_sha256"], "runtime_seconds": None})
        if diag["roi_red_pixels"] != row["roi_red_pixels"]:
            raise ValueError("Reused window color mismatch: " + name)
        diag["rev2_gate"] = row["gate"]
        diag["rev2_gate_branch"] = row["gate_branch"]
        rows[name] = diag
    return rows


def write_progress(stream, binding, row):
    item = {"binding_sha256": digest(binding), "row_sha256": digest(row), "row": row}
    stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False,
                            separators=(",", ":")) + "\n")
    stream.flush()
    return item


def summary(rows, needed, binding, shard_plan_sha256):
    names = [row["file_name"] for row in rows]
    exact = [row for row in rows if row["gate_branch"] == "exact"]
    one = [row for row in rows if row["gate_branch"] == "bf16_one_step"]
    gross = [row for row in rows if row["gate_branch"] not in ("exact", "bf16_one_step")]
    label_changed = [row for row in rows if row["label_changed"]]
    anomaly_names = sorted(row["file_name"] for row in one + gross)
    by_shard = {}
    for row in rows:
        item = by_shard.setdefault(row["shard"], {"total": 0, "exact": 0,
            "bf16_one_step": 0, "gross_score_mismatch": 0, "label_changed": 0})
        item["total"] += 1
        item[row["gate_branch"]] += 1
        if row["label_changed"]:
            item["label_changed"] += 1
    logit_differences = [row["logit_difference"] for row in rows
                         if row["logit_difference"] is not None]
    return {"count": len(rows), "exact_count": len(exact), "one_step_count": len(one),
        "gross_count": len(gross), "label_changed_count": len(label_changed),
        "anomaly_count": len(one) + len(gross), "anomaly_names": anomaly_names,
        "max_abs_difference": max((row["abs_difference"] for row in rows), default=0.0),
        "max_logit_difference": max(logit_differences) if logit_differences else None,
        "logit_defined_count": len(logit_differences),
        "max_bf16_key_distance": max((row["bf16_key_distance"] for row in rows
                                      if row["bf16_key_distance"] is not None), default=0),
        "by_shard": by_shard, "shard_plan_sha256": shard_plan_sha256}


def collect(protocol_path, out):
    p, baseline, records, old, full, skipped, needed, shard, binding = base_inputs(protocol_path)
    reference = read(**p["environment_reference"])
    env = environment()
    if reference.get("pass") is not True or reference.get("count") != 12 or reference.get("environment") != env:
        raise ValueError("Diagnostic environment differs from the frozen rev2 smoke receipt")
    out = Path(out)
    if out.exists():
        raise ValueError("Preserve existing diagnostic attempt: " + str(out))
    out.mkdir(parents=True)
    write(out / "binding_20261017.json", binding)
    write(out / "environment_20261017.json", env)
    progress = out / "diagnostic_progress_20261017.jsonl"
    reused = reuse_rows(p, binding, needed, records, old, full, Path(p["images_root"]), shard)
    reused_names = [row["file_name"] for row in reused.values()]
    missing = [name for name in needed if name not in reused]
    if reused_names != needed[:REUSE_COUNT] or len(missing) != NEW_COUNT:
        raise ValueError("Diagnostic reuse/new split mismatch")
    if digest(reused_names) != binding["reused_names_sha256"] or digest(missing) != binding["new_names_sha256"]:
        raise ValueError("Diagnostic reuse/new name digest mismatch")
    rows = {}
    started_all = time.perf_counter()
    with progress.open("x", encoding="utf-8", newline="\n") as stream:
        for name in needed[:REUSE_COUNT]:
            write_progress(stream, binding, reused[name])
            rows[name] = reused[name]
    started = time.perf_counter()
    last_name = None
    try:
        predictor = frozen_predict(p)
        import torch
        torch.cuda.reset_peak_memory_stats()
        model = predictor.load_visual(Path(p["pack"]["path"]))
        cv2.setNumThreads(1)
        with progress.open("a", encoding="utf-8", newline="\n") as stream:
            for name in missing:
                last_name = name
                rec = records[name]
                image = image_verified(Path(p["images_root"]), rec)
                boxes = predictor.views_for(image)
                if boxes != views(*image.size):
                    raise ValueError("Frozen view geometry differs: " + name)
                forward_started = time.perf_counter()
                score = predictor.score_visual(model, image, boxes)
                runtime = time.perf_counter() - forward_started
                whole = red_count(image)
                if whole != int(full[name]["red_pixels"]):
                    raise ValueError("Diagnostic whole-image color mismatch: " + name)
                row = diagnostic_row(name, rec, float(old[name]["old_visual_score"]),
                                     image, score, whole, shard[name], {
                                     "kind": "diagnostic_forward", "progress": str(progress),
                                     "progress_sha256": None, "line": len(rows) + 1,
                                     "row_sha256": None, "runtime_seconds": runtime})
                write_progress(stream, binding, row)
                rows[name] = row
                if len(rows) % 25 == 0 or len(rows) == len(needed):
                    print(f"diagnostic {len(rows)}/{len(needed)} last={name} branch={row['gate_branch']}",
                          flush=True)
        seconds = time.perf_counter() - started
        peak = torch.cuda.max_memory_allocated()
        del model
    except Exception as error:
        failure = {"pass": False, "scope": SCOPE, "last_name": last_name,
            "error": type(error).__name__ + ": " + str(error),
            "progress_count": len(rows), "completed_utc": now(),
            "binding": binding, "binding_sha256": digest(binding),
            "candidate_generated": False, "uploaded": False,
            "diagnostic_only": True}
        write(out / "diagnostic_failure_20261017.json", failure)
        raise
    ordered = [rows[name] for name in needed]
    stats = summary(ordered, needed, binding, binding["shard_plan_sha256"])
    anomalies = {"count": stats["anomaly_count"], "one_step_count": stats["one_step_count"],
        "gross_count": stats["gross_count"], "label_changed_count": stats["label_changed_count"],
        "one_step_names": [row["file_name"] for row in ordered if row["gate_branch"] == "bf16_one_step"],
        "gross_names": [row["file_name"] for row in ordered if row["gate_branch"] not in ("exact", "bf16_one_step")],
        "label_changed_names": [row["file_name"] for row in ordered if row["label_changed"]],
        "records": [row for row in ordered if row["gate_branch"] != "exact"],
        "by_shard": stats["by_shard"], "max_abs_difference": stats["max_abs_difference"],
        "max_logit_difference": stats["max_logit_difference"],
        "max_bf16_key_distance": stats["max_bf16_key_distance"],
        "binding": binding, "binding_sha256": digest(binding), "completed_utc": now()}
    write(out / "anomalies_20261017.json", anomalies)
    fields = ["file_name", "shard", "source_kind", "source_line", "source_row_sha256",
              "image_sha256", "width", "height", "old_score", "replay_score",
              "abs_difference", "old_label", "replay_label", "label_changed",
              "max_index", "view_box", "roi_red_pixels", "whole_red_pixels",
              "roi_keep_label", "old_logit_reconstructed", "new_logit_bf16",
              "bf16_key_distance", "logit_difference", "gate_branch", "reject_reason",
              "one_step_numeric_pass", "runtime_seconds"]
    with (out / "diagnostic_scores_20261017.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in ordered:
            writer.writerow({field: row.get(field) for field in fields})
    receipt = {"pass": True, "scope": SCOPE, "diagnostic_only": True,
        "candidate_generated": False, "uploaded": False, "formal_rev2_continued": False,
        "binding": binding, "binding_sha256": digest(binding), "environment": env,
        "environment_reference_sha256": sha(Path(p["environment_reference"]["path"])),
        "reused_count": REUSE_COUNT, "new_count": len(missing), "total_count": len(ordered),
        "reused_names_sha256": digest(needed[:REUSE_COUNT]),
        "new_names_sha256": digest(needed[REUSE_COUNT:]),
        "all_names_sha256": digest(needed),
        "progress_sha256": sha(progress),
        "anomalies_sha256": sha(out / "anomalies_20261017.json"),
        "scores_sha256": sha(out / "diagnostic_scores_20261017.csv"),
        "exact_count": stats["exact_count"], "one_step_count": stats["one_step_count"],
        "gross_count": stats["gross_count"], "label_changed_count": stats["label_changed_count"],
        "anomaly_count": stats["anomaly_count"], "anomaly_names": stats["anomaly_names"],
        "max_abs_difference": stats["max_abs_difference"],
        "max_logit_difference": stats["max_logit_difference"],
        "max_bf16_key_distance": stats["max_bf16_key_distance"],
        "by_shard": stats["by_shard"], "shard_plan_sha256": stats["shard_plan_sha256"],
        "forward_seconds": seconds, "seconds_per_new_image": seconds / len(missing),
        "total_seconds": time.perf_counter() - started_all,
        "peak_allocated_bytes": peak, "completed_utc": now(),
        "reuse_source_progress_sha256": REV2_PROGRESS_SHA,
        "reuse_source_binding_sha256": REV2_BINDING_SHA,
        "rev2_protocol_sha256": REV2_PROTOCOL_SHA}
    write(out / "diagnostic_receipt_20261017.json", receipt)
    print(json.dumps({"pass": True, "counts": {"exact": stats["exact_count"],
        "one_step": stats["one_step_count"], "gross": stats["gross_count"],
        "label_changed": stats["label_changed_count"]}, "candidate_generated": False,
        "uploaded": False}, ensure_ascii=False), flush=True)


def replay_anomalies(protocol_path, out):
    p, baseline, records, old, full, skipped, needed, shard, binding = base_inputs(protocol_path)
    out = Path(out)
    receipt = read(out / "diagnostic_receipt_20261017.json")
    if receipt.get("pass") is not True or receipt.get("binding") != binding:
        raise ValueError("Diagnostic receipt/binding mismatch")
    anomalies = read(out / "anomalies_20261017.json")
    if receipt.get("progress_sha256") != sha(out / "diagnostic_progress_20261017.jsonl"):
        raise ValueError("Diagnostic progress SHA mismatch")
    if receipt.get("anomalies_sha256") != sha(out / "anomalies_20261017.json"):
        raise ValueError("Anomaly file SHA mismatch")
    if anomalies.get("binding") != binding or anomalies.get("count") != receipt.get("anomaly_count"):
        raise ValueError("Anomaly receipt/binding mismatch")
    records_list = anomalies["records"]
    if len(records_list) != anomalies["count"]:
        raise ValueError("Anomaly record count mismatch")
    if len({row["file_name"] for row in records_list}) != len(records_list):
        raise ValueError("Duplicate anomaly member")
    if any(row.get("gate_branch") == "exact" for row in records_list):
        raise ValueError("Exact row in anomaly list")
    if anomalies["count"] == 0:
        write(out / "anomaly_replay_20261017.json", {"pass": True, "performed": False,
            "reason": "no_anomalies", "count": 0, "cap": ANOMALY_REPLAY_CAP,
            "records": [], "binding": binding, "binding_sha256": digest(binding),
            "candidate_generated": False, "uploaded": False, "completed_utc": now()})
        print("No anomalies; replay not required.", flush=True)
        return
    if anomalies["count"] > ANOMALY_REPLAY_CAP:
        write(out / "anomaly_replay_20261017.json", {"pass": True, "performed": False,
            "reason": "anomaly_count_over_20", "count": anomalies["count"],
            "cap": ANOMALY_REPLAY_CAP, "records": [], "binding": binding,
            "binding_sha256": digest(binding), "candidate_generated": False,
            "uploaded": False, "completed_utc": now()})
        print("Anomaly count exceeds 20; replay not performed, hand back table.", flush=True)
        return
    predictor = frozen_predict(p)
    env = environment()
    if receipt.get("environment") != env:
        raise ValueError("Replay environment differs from collection")
    import torch
    torch.cuda.reset_peak_memory_stats()
    model = predictor.load_visual(Path(p["pack"]["path"]))
    cv2.setNumThreads(1)
    started = time.perf_counter()
    comparisons = []
    all_equal = True
    for row in records_list:
        name = row["file_name"]
        rec = records[name]
        image = image_verified(Path(p["images_root"]), rec)
        boxes = predictor.views_for(image)
        if boxes != views(*image.size):
            raise ValueError("Frozen view geometry differs: " + name)
        score = predictor.score_visual(model, image, boxes)
        whole = red_count(image)
        replay_row = diagnostic_row(name, rec, float(old[name]["old_visual_score"]),
                                    image, score, whole, shard[name], {
                                    "kind": "diagnostic_replay", "progress": None,
                                    "progress_sha256": None, "line": None,
                                    "row_sha256": None, "runtime_seconds": None})
        fields = ["view_logits", "replay_score", "max_index", "view_box",
                  "roi_red_pixels", "whole_red_pixels", "old_label", "replay_label",
                  "label_changed", "gate_branch", "reject_reason", "bf16_key_distance",
                  "gate"]
        differences = [field for field in fields if row.get(field) != replay_row.get(field)]
        equal = not differences
        all_equal = all_equal and equal
        comparisons.append({"file_name": name, "equal": equal, "differences": differences,
                            "first_row_sha256": digest(row),
                            "replay_row_sha256": digest(replay_row),
                            "first_gate": row.get("gate"), "replay_gate": replay_row.get("gate")})
        print(f"replay {len(comparisons)}/{len(records_list)} {name} equal={equal}", flush=True)
    seconds = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated()
    del model
    result = {"pass": all_equal, "performed": True, "count": len(comparisons),
        "records": comparisons, "environment": env, "seconds": seconds,
        "peak_allocated_bytes": peak, "binding": binding, "binding_sha256": digest(binding),
        "candidate_generated": False, "uploaded": False, "completed_utc": now()}
    write(out / "anomaly_replay_20261017.json", result)
    if not all_equal:
        raise ValueError("Anomaly replay differs; preserve both, do not select a favorable result")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("collect", "replay-anomalies"))
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.action == "collect":
            collect(args.protocol, args.out)
        else:
            replay_anomalies(args.protocol, args.out)
    except Exception as error:
        print("STOP: " + type(error).__name__ + ": " + str(error), file=sys.stderr)
        import traceback
        traceback.print_exc()
        raise SystemExit(2)


if __name__ == "__main__":
    main()
