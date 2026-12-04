"""Apply and verify the two label-free B handoffs for R1."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from time import perf_counter

from light_recheck import DETECTOR, PROTOCOL_SHA256, analyze_image, decode_rgb, decide
from run_a import (
    BJT, HERE, VISUAL_CODE, _path_for_image, code_hashes, import_verified,
    keyed, load_json, load_jsonl, sha_file, verify_file, write_json, write_jsonl,
)


B = HERE.parent / "B"
C = HERE.parent / "C"
IDENTITY = ("image_sha256", "path", "width", "height")
GEOMETRY = ("p", "highest_view_index", "whole_crop", "context_crop")
RUNS = {
    "historical_D": ("03_D组95", "B_D组95", "9b8180fdb973db822b0b7df09de390750bdfbcc553b979fa654101b7f5f2330e", 284),
    "independent_49": ("04_独立验证49", "B_清单前向", "f1b20584623d900a073eb1db505ad0d7dd7c28a93867742f720f019b2d025586", 49),
}
EDGE_TOLERANCE_PX = 2


def receipt(path):
    return load_json(path.read_bytes())


def verify_model(binding, inputs):
    settings = ("model", "revision", "prompt", "local_files_only", "trust_remote_code", "use_safetensors")
    if any(binding[field] != DETECTOR[field] for field in settings):
        raise ValueError("B detector settings differ from the protocol")
    runtime = binding["runtime_overrides"]
    expected_size = {"shortest_edge": DETECTOR["short_edge"], "longest_edge": DETECTOR["long_edge_max"]}
    if (runtime["processor_size"]["value"] != expected_size
            or any(runtime[key] != DETECTOR[key] for key in
                   ("precision", "batch", "disable_custom_kernels", "tf32_matmul", "tf32_cudnn", "tf32_scope"))):
        raise ValueError("B processor or runtime settings differ from the protocol")
    weight = DETECTOR["weights"]
    locked_files = binding["files"]
    if locked_files[weight["file"]] != {key: weight[key] for key in ("bytes", "sha256")}:
        raise ValueError("B detector weights differ from the protocol")
    for name in (*DETECTOR["processor_tokenizer_files"], weight["file"]):
        path = B / "00_模型缓存/GroundingDINO_tiny_a2bb814" / name
        record = locked_files[name]
        if path.stat().st_size != record["bytes"]:
            raise ValueError(f"Model asset size differs: {path}")
        inputs[str(path)] = verify_file(path, record["sha256"])


def index(path):
    return keyed(load_jsonl(path), "image_id", "image_sha256")


def verify_trigger_manifest(path, evidence):
    expected = {key for key, item in evidence.items() if item["baseline_visual"]}
    triggers = index(path)
    if triggers.keys() != expected:
        raise ValueError(f"Authorized trigger manifest has different members: {path}")
    for key, row in triggers.items():
        if any(row[field] != evidence[key][field] for field in (*IDENTITY, *GEOMETRY)):
            raise ValueError(f"Authorized trigger manifest differs at {key}")


def edge_diagnostics(result, rows):
    crops = {row["view"]: row["crop"] for row in rows}
    matched = defaultdict(list)
    for component in result["matches"]:
        for pair in component["light_pairs"]:
            if pair["matched"]:
                matched[pair["detection_index"]].append(component["component_label"])
    flags = []
    for i, det in enumerate(result["detections"]):
        crop = crops[det["view"]]
        if all(abs(edge - limit) <= EDGE_TOLERANCE_PX for edge, limit in zip(det["box"], crop)):
            flags.append({"detection_index": i, "view": det["view"], "crop": crop, "box": det["box"],
                          "text_label": det["text_label"], "score": det["score"], "kind": det["kind"],
                          "matched_component_labels": matched[i]})
    return flags


def run_group(name, evidence, manifest_path, trigger_path, c_result_dir, context, out):
    inputs, authorized, prep, binding = context
    group_dir, prefix, expected_hash, expected_members = RUNS[name]
    folder = B / group_dir
    path = folder / f"{prefix}检测框_20261124.jsonl"
    b_receipt_path = folder / f"{prefix}回执_20261124.json"
    b_run = receipt(b_receipt_path)
    inputs[str(b_receipt_path)] = sha_file(b_receipt_path)
    if b_run["jsonl_sha256"] != expected_hash or b_run["detector_binding"] != binding:
        raise ValueError(f"B cache or detector binding differs for {name}")
    inputs[str(path)] = verify_file(path, expected_hash)
    inputs[str(manifest_path)] = verify_file(manifest_path, b_run["inputs"]["manifest_sha256"])
    inputs[str(trigger_path)] = verify_file(trigger_path, authorized["manifests"][str(trigger_path)])
    if name == "historical_D" and b_run["inputs"]["view_cache_sha256"] != prep["inputs"]["prior_cache"]["sha256"]:
        raise ValueError("B historical visual view cache differs from A's")
    for filename, digest in b_run["code"].items():
        code_path = Path(prep["inputs"][VISUAL_CODE]["path"]) if filename == Path(VISUAL_CODE).name else B / "01_脚本" / filename
        inputs[str(code_path)] = verify_file(code_path, digest)

    manifest = index(manifest_path)
    if manifest.keys() != evidence.keys() or len(evidence) != expected_members or b_run["members"] != expected_members:
        raise ValueError(f"{name}: manifest/evidence membership mismatch")
    verify_trigger_manifest(trigger_path, evidence)

    grouped = defaultdict(list)
    counts = Counter()
    for row in load_jsonl(path):
        key = row["image_id"]
        item = evidence.get(key)
        if item is None or any(row[field] != manifest[key][field] for field in (*IDENTITY, "source_group")):
            raise ValueError(f"Unknown or incorrect B image identity: {key}")
        if any(row[field] != item[field] for field in GEOMETRY):
            raise ValueError(f"B score or planned geometry differs: {key}")
        for extra in ("logits", "highest_view_box"):
            if extra in row and row[extra] != item[extra]:
                raise ValueError(f"B {extra} differs: {key}")
        if any(previous["view"] == row["view"] for previous in grouped[key]):
            raise ValueError(f"Duplicate B view: {key} {row['view']}")
        grouped[key].append(row)
        counts[row["status"]] += 1
    if (grouped.keys() != evidence.keys() or sum(counts.values()) != b_run["jsonl_rows"]
            or counts["not_triggered"] != b_run["not_triggered"] or counts["error"]
            or sum(row["baseline_visual"] for row in evidence.values()) != b_run["triggered"]):
        raise ValueError(f"Missing, failed or inconsistent B rows: {name}")

    if name == "independent_49":
        geometry = import_verified(prep["inputs"][VISUAL_CODE]["path"], "approved_visual_geometry")
        image_root = manifest_path.parent
        for key, item in evidence.items():
            image = _path_for_image(image_root, item["path"])
            verify_file(image, item["image_sha256"])
            independently_analyzed = analyze_image(
                decode_rgb(image.read_bytes()), geometry.view_boxes(item["width"], item["height"]),
                grouped[key][0]["logits"], hsv_control=True)
            if any(independently_analyzed[field] != item[field] for field in independently_analyzed):
                raise ValueError(f"Recomputed B visual/pixel evidence differs from C: {key}")

    candidate_rows = []
    for key, item in evidence.items():
        if any(item[field] != manifest[key][field] for field in IDENTITY):
            raise ValueError(f"A/C input identity differs: {key}")
        decision = decide(item, grouped[key])
        candidate_rows.append({**item, **decision, "reason": decision["reasons"][0],
                               "crop_edge_box_diagnostics": edge_diagnostics(decision, grouped[key])})

    c_receipt_path = c_result_dir / "receipt.json"
    c_candidate = c_result_dir / "candidate_unlabeled.jsonl"
    inputs[str(c_receipt_path)] = sha_file(c_receipt_path)
    inputs[str(c_candidate)] = verify_file(c_candidate, receipt(c_receipt_path)["outputs"][c_candidate.name])
    c_rows = index(c_candidate)
    if c_rows.keys() != evidence.keys():
        raise ValueError(f"C result membership differs: {name}")
    for row in candidate_rows:
        reference = c_rows[row["image_id"]]
        if any(row[field] != reference[field] for field in ("image_sha256", "prediction", "reasons")):
            raise ValueError(f"A and C prediction or reasons differ at {row['image_id']}")

    result = out / ("A_D284_recheck.jsonl" if name == "historical_D" else "A_C49_recheck.jsonl")
    write_jsonl(result, candidate_rows)
    digest = sha_file(result)
    return {
        "manifest_sha256": inputs[str(manifest_path)], "candidate_sha256": digest,
        "filename": result.name, "members": len(candidate_rows), "triggered": b_run["triggered"],
        "detector_rows": b_run["jsonl_rows"], "statuses": dict(counts),
        "c_predictions_and_reasons_matching": len(c_rows),
        "withdrawn_ids": [row["image_id"] for row in candidate_rows if row["baseline_visual"] and not row["prediction"]],
        "edge_boxes": sum(len(row["crop_edge_box_diagnostics"]) for row in candidate_rows),
        "edge_eligible_light_boxes": [
            {"image_id": row["image_id"], "prediction": row["prediction"], "reasons": row["reasons"], **box}
            for row in candidate_rows for box in row["crop_edge_box_diagnostics"] if box["kind"] == "light"
        ],
    }


def main():
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    inputs = {}
    try:
        prep_path = HERE / "prepare_03/receipt.json"
        authorization = C / "C_R0放行_20261124.json"
        prep, authorized = receipt(prep_path), receipt(authorization)
        if (not authorized["approved"] or authorized["protocol_sha256"] != PROTOCOL_SHA256
                or prep["protocol_sha256"] != PROTOCOL_SHA256 or prep["a_code_sha256"] != code_hashes()):
            raise ValueError("A source or R0 authorization does not bind this protocol")
        for file in (prep_path, authorization, HERE / "protocol_20261124.json", HERE / "apply_b_handoff.py"):
            inputs[str(file)] = sha_file(file)
        d_evidence = HERE / "prepare_03/A_D284_evidence.jsonl"
        inputs[str(d_evidence)] = verify_file(d_evidence, prep["artifacts"][d_evidence.name])
        c_prep_dir = C / "independent_controls_01"
        c_prep = receipt(c_prep_dir / "receipt.json")
        c_lock_path = C / "independent_01/lock_receipt.json"
        c_manifest = C / "independent_01/manifest_blind.jsonl"
        c_lock = receipt(c_lock_path)
        if (c_prep["protocol_sha256"] != PROTOCOL_SHA256 or c_lock["frozen_protocol_sha256"] != PROTOCOL_SHA256
                or c_lock["annotations_and_audits"][c_manifest.name] != c_prep["input_manifest_sha256"]):
            raise ValueError("C independent lock or preparation disagrees")
        inputs[str(c_manifest)] = verify_file(c_manifest, c_prep["input_manifest_sha256"])
        inputs[str(c_lock_path)] = sha_file(c_lock_path)
        inputs[str(c_prep_dir / "receipt.json")] = sha_file(c_prep_dir / "receipt.json")
        c_evidence = c_prep_dir / "evidence.jsonl"
        inputs[str(c_evidence)] = verify_file(c_evidence, c_prep["outputs"][c_evidence.name])
        binding = receipt(B / "03_D组95/B_D组95回执_20261124.json")["detector_binding"]
        verify_model(binding, inputs)
        context = (inputs, authorized, prep, binding)
        results = {
            "historical_D": run_group("historical_D", index(d_evidence), C / "historical_D/manifest_blind.jsonl",
                                      HERE / "prepare_03/A_D95_detector_manifest.jsonl",
                                      C / "historical_evaluation_02", context, out),
            "independent_49": run_group("independent_49", index(c_evidence), c_manifest,
                                         c_prep_dir / "detector_manifest_blind.jsonl",
                                         C / "independent_evaluation_02", context, out),
        }
    except Exception as error:
        write_json(out / "error.json", {"type": type(error).__name__, "error": str(error), "inputs": inputs})
        raise
    write_json(out / "receipt.json", {
        "stage": "evaluate", "finished_beijing": datetime.now(BJT).isoformat(timespec="seconds"),
        "protocol_sha256": PROTOCOL_SHA256, "a_code_sha256": code_hashes(),
        "scope": "label-free B cache validation, A recheck and comparison with C candidate decisions",
        "bbox_edge_diagnostic_tolerance_px": EDGE_TOLERANCE_PX, "sets": results, "inputs": inputs,
        "artifacts": {v["filename"]: v["candidate_sha256"] for v in results.values()},
        "seconds": round(perf_counter() - started, 3),
    })
    print({name: (result["members"], result["withdrawn_ids"]) for name, result in results.items()})


if __name__ == "__main__":
    main()
