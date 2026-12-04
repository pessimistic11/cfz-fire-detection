"""Verify the historical cache, prepare A's handoff and apply B's frozen output."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import time

import PIL

from light_recheck import (
    PROTOCOL_SHA256, _PROTOCOL, analyze_image, cv2, decode_rgb, decide, np, probability,
)


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
BJT = timezone(timedelta(hours=8))
FILES = json.loads((HERE / "historical_d_inputs_20261124.json").read_bytes())
SHA_RE = re.compile("[0-9a-f]{64}")
HISTORICAL = _PROTOCOL["historical_d"]
VISUAL_CODE = "01-代码/visual_inference_20261118.py"
CONTROL_CODE = "01-代码/decision_rule_20261124.py"
SELF_CHECK = "04-自测数据与结果/自测图片清单_20261118.json"
VISUAL_WEIGHTS = (
    "02-权重/models/FINAL_VISUAL/last.pt",
    "02-权重/vision_weights/model.safetensors",
    "02-权重/pack_config.json",
    "02-权重/vision_weights/config.json",
)


def sha_file(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify_file(path, expected):
    if not isinstance(expected, str) or not SHA_RE.fullmatch(expected):
        raise ValueError(f"Invalid SHA-256 for {path}")
    actual = sha_file(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path}: {actual} != {expected}")
    return actual


def _pairs_no_duplicates(items):
    result = {}
    for name, value in items:
        if name in result:
            raise ValueError(f"Duplicate JSON key: {name!r}")
        result[name] = value
    return result


def _reject_constant(value):
    raise ValueError(f"Invalid JSON number: {value}")


def load_json(text_or_bytes):
    return json.loads(text_or_bytes, object_pairs_hook=_pairs_no_duplicates, parse_constant=_reject_constant)


def load_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                row = load_json(line)
                if not isinstance(row, dict):
                    raise ValueError("each JSONL line must be an object")
                yield row
            except ValueError as error:
                raise ValueError(f"{path}:{line_no}: {error}") from error


def write_json(path, record):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def write_jsonl(path, rows):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def keyed(rows, id_key, hash_key):
    by_id = {}
    for row in rows:
        image_id, digest = row[id_key], row[hash_key]
        if not isinstance(image_id, str) or not image_id or not isinstance(digest, str) or not SHA_RE.fullmatch(digest):
            raise ValueError(f"Invalid image identity: {image_id!r}, {digest!r}")
        if image_id in by_id:
            raise ValueError(f"Duplicate image_id: {image_id}")
        by_id[image_id] = row
    return by_id


def load_source_package():
    inputs = {}
    for name, lock in FILES.items():
        path = (PROJECT / lock["path"]).resolve()
        inputs[name] = {"path": str(path), "sha256": verify_file(path, lock["sha256"])}

    approval = Path(inputs["visual_acceptance"]["path"])
    package = approval.parents[1]
    accepted = {}
    for line in approval.read_text(encoding="utf-8-sig").splitlines():
        digest, relative_path = line.split("  ", 1)
        if relative_path in accepted:
            raise ValueError(f"Duplicate package member: {relative_path}")
        accepted[relative_path] = digest

    prior = load_json(Path(inputs["prior_cache_receipt"]["path"]).read_bytes())
    if prior["score_cache_sha256"] != inputs["prior_cache"]["sha256"]:
        raise ValueError("Historical cache mismatches its original receipt")
    if prior["code"]["a11_score_views_20261124.py"] != inputs["prior_cache_code"]["sha256"]:
        raise ValueError("Historical recording code mismatches its original receipt")
    for relative in (VISUAL_CODE, CONTROL_CODE, SELF_CHECK, *VISUAL_WEIGHTS):
        expected = accepted[relative]
        if relative == VISUAL_CODE and prior["code"][relative] != expected:
            raise ValueError("Accepted and historical view code diverge")
        if relative in VISUAL_WEIGHTS and prior["weights"][relative] != expected:
            raise ValueError(f"Accepted and historical visual assets diverge: {relative}")
        path = package / relative
        inputs[relative] = {"path": str(path), "sha256": verify_file(path, expected)}
    return inputs, prior


def import_verified(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _path_for_image(root, path):
    relative = Path(path)
    if relative.is_absolute() or relative.drive or ".." in relative.parts:
        raise ValueError(f"Expected a safe relative path: {path}")
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Image outside dataset root: {path}")
    return resolved


def _baseline_metrics(entries, field):
    counts = dict.fromkeys(("tp", "fp", "fn", "tn"), 0)
    weighted = dict.fromkeys(counts, Fraction(0))
    small_tp = small_total = 0
    for row, label in entries:
        pred, truth = row[field], label["fire_label"]
        bucket = {(1, 1): "tp", (1, 0): "fp", (0, 1): "fn", (0, 0): "tn"}[pred, truth]
        counts[bucket] += 1
        weighted[bucket] += Fraction(*label["human_sampling_weight_ratio"])
        if truth == 1 and label["small_fire_label"] == 1:
            small_total += 1
            small_tp += pred

    def summary(table):
        tp, fp, fn, tn = (table[name] for name in ("tp", "fp", "fn", "tn"))
        return {"precision": float(tp / (tp + fp)), "recall": float(tp / (tp + fn)),
                "f1": float(2 * tp / (2 * tp + fp + fn))}

    return {"counts": counts, **summary(counts), "weighted": summary(weighted),
            "weighted_counts_exact": {name: str(value) for name, value in weighted.items()},
            "confirmed_small_fire_recalled": small_tp, "confirmed_small_fire_total": small_total}


def prepare(out):
    inputs, prior = load_source_package()
    geometry = import_verified(inputs[VISUAL_CODE]["path"], "accepted_visual_geometry")
    control = import_verified(inputs[CONTROL_CODE]["path"], "accepted_hsv_control")
    manifest_path = Path(inputs["historical_manifest"]["path"])
    image_root = manifest_path.parent
    manifest_data = load_json(manifest_path.read_bytes())
    manifest = keyed(manifest_data["images"], "id", "sha256")
    historical_members = {key for key, row in manifest.items() if row["split"] == "调参"}
    labels = keyed(load_json(Path(inputs["historical_labels"]["path"]).read_bytes())["records"], "id", "sha256")
    if len(manifest) != 1200 or len(historical_members) != 800 or labels.keys() != historical_members:
        raise ValueError("Unexpected historical manifest and label membership")
    cache = keyed(load_jsonl(inputs["prior_cache"]["path"]), "id", "sha256")
    if len(cache) != prior["score_cache_lines"] or cache.keys() != manifest.keys():
        raise ValueError("Prior view cache and historical manifest membership differ")
    selected = {key: label for key, label in labels.items()
                if label["label_source"] == "human" and type(label["fire_label"]) is int and label["fire_label"] in (0, 1)}
    if len(selected) != HISTORICAL["manual_binary_members"]:
        raise ValueError("Unexpected size of human binary subset")
    if len({row["sha256"] for row in selected.values()}) != len(selected):
        raise ValueError("Repeated image content in the human binary subset")

    evidence_rows, detect_manifest, entries = [], [], []
    pixel_outcomes = Counter()
    for key in sorted(selected):
        label, item, visual = selected[key], manifest[key], cache[key]
        try:
            if len({label["sha256"], item["sha256"], visual["sha256"]}) != 1 or label["path"] != item["path"]:
                raise ValueError("Historical manifests and cache disagree on image identity")
            path = _path_for_image(image_root, item["path"])
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != item["sha256"] or len(raw) != item["bytes"]:
                raise ValueError(f"Original file bytes mismatch: {path}")
            rgb = decode_rgb(raw)
            a = analyze_image(rgb, visual["boxes"], visual["logits"], hsv_control=True)
            if (a["width"], a["height"]) != (visual["width"], visual["height"]):
                raise ValueError("EXIF-corrected dimensions mismatch the visual cache")
            if a["boxes"] != [list(box) for box in geometry.view_boxes(a["width"], a["height"])]:
                raise ValueError("Cached visual box ordering disagrees with the approved code")
            if (a["highest_view_index"] != visual["argmax_index"] or a["p"] != visual["score"]
                    or a["logits"][a["highest_view_index"]] != visual["max_logit"]):
                raise ValueError("Cached max-logit aggregation differs")
            accepted_hsv = control.predict_fire(a["p"], path)
            if a["baseline_visual_hsv"] != accepted_hsv:
                raise ValueError("HSV control differs from the accepted rule")
            # Source archive is known. The historical manifest has no camera identifier.
            row = {"image_id": key, "image_sha256": item["sha256"], "path": item["path"],
                   "source_group": "historical_D_leaderboard_archive", "historical_color_group": item["color_group"], **a}
            evidence_rows.append(row)
            entries.append((row, label))
            if a["baseline_visual"]:
                detect_manifest.append({name: row[name] for name in ("image_id", "image_sha256", "path", "source_group",
                                        "width", "height", "p", "highest_view_index", "highest_view_box",
                                        "whole_crop", "context_crop")})
                insufficient = a["bright"]["insufficient_reasons"]
                pixel_outcomes.update(insufficient or ["eligible_for_spatial_pairing"])
        except (OSError, KeyError, ValueError, cv2.error) as error:
            raise ValueError(f"Historical image {key}: {error}") from error

    if len(detect_manifest) != HISTORICAL["triggered_members"]:
        raise ValueError("Unexpected number of triggered members")
    controls = {name: _baseline_metrics(entries, field) for name, field in
                (("visual", "baseline_visual"), ("visual_hsv", "baseline_visual_hsv"))}
    for name, result in controls.items():
        if result["counts"] != HISTORICAL["controls"][name]:
            raise ValueError(f"Control counts mismatch: {name}: {result['counts']}")
    if round(controls["visual_hsv"]["weighted"]["f1"], 10) != HISTORICAL["prior_weighted_f1"]:
        raise ValueError("Weighted HSV control F1 mismatch")

    evidence_path = out / "A_D284_evidence.jsonl"
    manifest_path = out / "A_D95_detector_manifest.jsonl"
    write_jsonl(evidence_path, evidence_rows)
    write_jsonl(manifest_path, detect_manifest)
    return {"scope": "human binary historical D controls and label-free geometric preparation", "inputs": inputs,
            "image_root": str(image_root), "members": len(evidence_rows), "detector_members": len(detect_manifest),
            "full_only_detector_members": sum(row["context_crop"] is None for row in detect_manifest),
            "expected_successful_detector_views": sum(1 + (row["context_crop"] is not None) for row in detect_manifest),
            "controls": controls, "pixel_preparation_counts": dict(pixel_outcomes),
            "artifacts": {path.name: sha_file(path) for path in (evidence_path, manifest_path)}}


def evaluate(out, prepared_dir, detector_jsonl, b_receipt_path, b_lock_path, c_manifest_path=None):
    prepared = load_json((prepared_dir / "receipt.json").read_bytes())
    if prepared["stage"] != "prepare" or prepared["protocol_sha256"] != PROTOCOL_SHA256:
        raise ValueError("A preparation receipt is incompatible with this rule")
    current_code = code_hashes()
    if current_code != prepared["a_code_sha256"]:
        raise ValueError("A code changed since preparation")
    cache = prepared_dir / "A_D284_evidence.jsonl"
    manifest = prepared_dir / "A_D95_detector_manifest.jsonl"
    verify_file(cache, prepared["artifacts"][cache.name])
    manifest_sha = verify_file(manifest, prepared["artifacts"][manifest.name])
    receipt = load_json(b_receipt_path.read_bytes())
    if receipt["protocol_sha256"] != PROTOCOL_SHA256 or receipt["input_manifest_sha256"] != manifest_sha:
        raise ValueError("B receipt binds a different protocol or manifest")
    digest = verify_file(detector_jsonl, receipt["output_sha256"])
    lock_sha = verify_file(b_lock_path, receipt["detector_lock_sha256"])

    source = keyed(load_jsonl(cache), "image_id", "image_sha256")
    c_manifest_sha = None
    if c_manifest_path is not None:
        c_rows = keyed(load_jsonl(c_manifest_path), "image_id", "image_sha256")
        if c_rows.keys() != source.keys():
            raise ValueError("A and C manifests have different image membership")
        for key, item in c_rows.items():
            if any(item[field] != source[key][field] for field in ("image_sha256", "path", "width", "height")):
                raise ValueError(f"A and C manifest rows disagree for {key}")
        c_manifest_sha = sha_file(c_manifest_path)
    detected = defaultdict(list)
    views_seen = set()
    for row in load_jsonl(detector_jsonl):
        key = row["image_id"]
        if key not in source or row["image_sha256"] != source[key]["image_sha256"]:
            raise ValueError(f"B output has unknown ID/SHA-256 pair: {key}")
        view_key = (key, row["view"])
        if view_key in views_seen:
            raise ValueError(f"Duplicate B output row: {view_key}")
        views_seen.add(view_key)
        detected[key].append(row)
    if len(source) != HISTORICAL["manual_binary_members"]:
        raise ValueError("A preparation has the wrong D membership")

    rows = []
    for key, item in source.items():
        try:
            decision = decide(item, detected.get(key, ()))
            rows.append({**item, **decision, "reason": decision["reasons"][0]})
        except (KeyError, ValueError) as error:
            raise ValueError(f"Historical image {key}: {error}") from error
    result = out / "A_D284_recheck.jsonl"
    write_jsonl(result, rows)
    return {"scope": "human binary historical D decisions, with no labels joined",
            "members": len(rows), "detector_rows": len(views_seen),
            "detector_source_sha256": digest, "detector_receipt_sha256": sha_file(b_receipt_path),
            "detector_lock_sha256": lock_sha, "manifest_sha256": c_manifest_sha,
            "candidate_sha256": sha_file(result),
            "prepare_receipt_sha256": sha_file(prepared_dir / "receipt.json"),
            "decision_reasons": dict(Counter(reason for row in rows for reason in row["reasons"])),
            "artifacts": {result.name: sha_file(result)}}


def code_hashes():
    return {name: sha_file(HERE / name) for name in ("light_recheck.py", "run_a.py", "historical_d_inputs_20261124.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    prep = stages.add_parser("prepare")
    prep.add_argument("--out", required=True, type=Path)
    fitted = stages.add_parser("evaluate", help="Apply B's completed historical D run after R0")
    fitted.add_argument("--out", required=True, type=Path)
    fitted.add_argument("--prepared", required=True, type=Path)
    fitted.add_argument("--detector", required=True, type=Path)
    fitted.add_argument("--b-receipt", required=True, type=Path)
    fitted.add_argument("--b-lock", required=True, type=Path)
    fitted.add_argument("--c-manifest", type=Path, help="C's label-free manifest for the metrics receipt")
    args = parser.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    meta = {"stage": args.stage, "started_beijing": datetime.now(BJT).isoformat(timespec="seconds"),
            "protocol_sha256": PROTOCOL_SHA256, "a_code_sha256": code_hashes(),
            "environment": {"python": sys.version.split()[0], "opencv": cv2.__version__,
                            "numpy": np.__version__, "pillow": PIL.__version__}}
    try:
        if args.stage == "prepare":
            result = prepare(out)
        else:
            result = evaluate(out, args.prepared.resolve(), args.detector.resolve(), args.b_receipt.resolve(),
                              args.b_lock.resolve(), args.c_manifest.resolve() if args.c_manifest else None)
    except Exception as error:
        write_json(out / "error.json", {**meta, "error_type": type(error).__name__, "error": str(error),
                                       "seconds": round(time.perf_counter() - started, 3)})
        raise
    write_json(out / "receipt.json", {**meta, **result, "seconds": round(time.perf_counter() - started, 3)})
    print(f"{args.stage}: {result['members']} images; {out / 'receipt.json'}")


if __name__ == "__main__":
    main()
