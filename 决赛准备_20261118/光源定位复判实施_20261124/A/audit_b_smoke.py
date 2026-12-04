"""Cross-check B's real R0 crops independently against the frozen V_official order."""

import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path
import time

from light_recheck import DETECTOR, PROTOCOL_SHA256, analyze_image, context_box, decode_rgb, decide
from run_a import VISUAL_CODE, code_hashes, import_verified, load_json, load_jsonl, sha_file, verify_file, write_json, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--b-receipt", required=True, type=Path)
    parser.add_argument("--b-journal", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    prep = load_json((args.prepared / "receipt.json").read_bytes())
    if prep["protocol_sha256"] != PROTOCOL_SHA256 or prep["a_code_sha256"] != code_hashes():
        raise ValueError("A preparation and current rule disagree")
    receipt = load_json(args.b_receipt.read_bytes())
    journal_sha = verify_file(args.b_journal, receipt["journal_sha256"])
    visual_info = prep["inputs"][VISUAL_CODE]
    verify_file(visual_info["path"], visual_info["sha256"])
    if receipt["code_sha256"]["visual_inference_20261118.py"] != visual_info["sha256"]:
        raise ValueError("B smoke used different visual code")
    binding = receipt["detector_binding"]
    if (binding["model"] != DETECTOR["model"] or binding["revision"] != DETECTOR["revision"]
            or binding["weight_check"]["actual_sha256"] != DETECTOR["weights"]["sha256"]):
        raise ValueError("B smoke used a different detector")
    view_boxes = import_verified(visual_info["path"], "accepted_visual_geometry").view_boxes

    audit_rows = []
    contexts = Counter(expected=0, observed=0)
    seen_sha = set()
    for row in load_jsonl(args.b_journal):
        path = Path(row["image_path"])
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest in seen_sha or digest != row["image_sha256"]:
            raise ValueError(f"Repeated or incorrect smoke image identity: {path}")
        seen_sha.add(digest)
        rgb = decode_rgb(raw)
        height, width = rgb.shape[:2]
        if (width, height) != (row["width"], row["height"]):
            raise ValueError(f"Invalid corrected image size: {path}")
        a = analyze_image(rgb, view_boxes(width, height), row["logits"])
        highest = a["highest_view_box"]
        expanded = context_box(highest, width, height)
        expected = {"whole": a["whole_crop"]}
        if expanded != a["whole_crop"]:
            expected["context"] = expanded
            contexts["expected"] += 1
        observed = {v["view"]: v["crop"] for v in row["views"]}
        contexts["observed"] += int("context" in observed)
        errors = []
        if (row["highest_view_index"] != a["highest_view_index"] or row["highest_view_box"] != highest
                or not math.isclose(row["p"], a["p"], rel_tol=1e-14, abs_tol=1e-16)):
            errors.append("incorrect_highest_visual_evidence")
        if row["context_crop"] != expanded or row["context_deduplicated"] != ("context" not in expected):
            errors.append("incorrect_expanded_crop_or_deduplication")
        if expected != observed or len(observed) != len(row["views"]):
            errors.append("incorrect_detector_input_views")
        if any(view["status"] != "ok" for view in row["views"]):
            errors.append("detector_failure")
        decision = decide(a, row["views"]) if not errors and a["baseline_visual"] else None
        audit_rows.append({"image_id": row["image_name"], "image_sha256": digest, "p": a["p"],
                           "highest_view_index": a["highest_view_index"],
                           "expected_highest_view_box": highest, "observed_highest_view_box": row["highest_view_box"],
                           "expected_views": expected, "observed_views": observed, "errors": errors,
                           "a_decision_if_geometry_valid_and_triggered": decision})
    if len(audit_rows) != receipt["images"]:
        raise ValueError("Smoke receipt and journal membership differ")

    args.out.mkdir(parents=True, exist_ok=False)
    rows_path = args.out / "A_R0_real_smoke_audit.jsonl"
    write_jsonl(rows_path, audit_rows)
    error_count = sum(bool(row["errors"]) for row in audit_rows)
    summary = {"scope": "official training images; engineering smoke only",
               "protocol_sha256": PROTOCOL_SHA256, "script_sha256": sha_file(__file__),
               "b_receipt_sha256": sha_file(args.b_receipt), "b_journal_sha256": journal_sha,
               "a_receipt_sha256": sha_file(args.prepared / "receipt.json"),
               "reported_images": len(audit_rows), "context_views": contexts,
               "images_with_errors": error_count,
               "error_counts": dict(Counter(error for row in audit_rows for error in row["errors"])),
               "artifacts": {rows_path.name: sha_file(rows_path)},
               "seconds": round(time.perf_counter() - started, 3)}
    write_json(args.out / "receipt.json", summary)
    print(summary)
    raise SystemExit(int(error_count != 0 or contexts["observed"] == 0))


if __name__ == "__main__":
    main()
