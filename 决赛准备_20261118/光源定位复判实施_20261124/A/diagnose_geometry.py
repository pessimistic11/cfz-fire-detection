"""Describe the optimistic historical D geometry bound before detector inference."""

import argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path
from time import perf_counter

from light_recheck import PROTOCOL_SHA256, VISUAL, probability
from run_a import FILES, PROJECT, keyed, load_json, load_jsonl, sha_file, verify_file, write_json, write_jsonl


def optimistic_separate_views(row):
    centers = [component["centroid"] for component in row["bright"]["components"]]
    hot = [index for index, (box, logit) in enumerate(zip(row["boxes"], row["logits"]))
           if box != row["whole_crop"] and probability(logit) >= VISUAL["fire_p_min_inclusive"]]
    return [
        index for index in hot
        if not any(row["boxes"][index][0] <= x < row["boxes"][index][2]
                   and row["boxes"][index][1] <= y < row["boxes"][index][3] for x, y in centers)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--c-base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    prep_receipt_path = args.prepared / "receipt.json"
    prep = load_json(prep_receipt_path.read_bytes())
    c_receipt = load_json((args.c_base / "baseline_receipt.json").read_bytes())
    if prep["stage"] != "prepare" or prep["protocol_sha256"] != PROTOCOL_SHA256:
        raise ValueError("Prepared data mismatches the fixed protocol")
    a_path = args.prepared / "A_D284_evidence.jsonl"
    a_sha = verify_file(a_path, prep["artifacts"][a_path.name])
    c_manifest = args.c_base / "manifest_blind.jsonl"
    c_controls = args.c_base / "controls.jsonl"
    for path in (c_manifest, c_controls):
        verify_file(path, c_receipt["outputs"][path.name])
    a_rows = keyed(load_jsonl(a_path), "image_id", "image_sha256")
    c_rows = keyed(load_jsonl(c_manifest), "image_id", "image_sha256")
    controls_c = keyed(load_jsonl(c_controls), "image_id", "image_sha256")
    if a_rows.keys() != c_rows.keys() or a_rows.keys() != controls_c.keys():
        raise ValueError("A/C member disagreement")
    source_labels = PROJECT / FILES["historical_labels"]["path"]
    labels_sha = verify_file(source_labels, FILES["historical_labels"]["sha256"])
    labels = keyed(load_json(source_labels.read_bytes())["records"], "id", "sha256")

    summaries = {group: Counter(triggered=0, eligible_brightness=0, eligible_brightness_and_view_protection=0)
                 for group in ("old_rule_suppressed_fp", "old_rule_remaining_fp", "visual_true_fire")}
    eligible_fp_weight = Fraction(0)
    precheck_rows = []
    for key, row in a_rows.items():
        c_row, c_control, label = c_rows[key], controls_c[key], labels[key]
        if (any(c_row[field] != row[field] for field in ("image_sha256", "path", "width", "height"))
                or c_control["image_sha256"] != row["image_sha256"] or label["sha256"] != row["image_sha256"]):
            raise ValueError(f"Image identity or geometry mismatches: {key}")
        if (any(c_control[field] != row[field] for field in ("boxes", "logits", "p", "highest_view_index"))
                or (c_control["visual"], c_control["hsv"]) != (row["baseline_visual"], row["baseline_visual_hsv"])):
            raise ValueError(f"A/C baseline mismatch: {key}")
        reasons = []
        detached_views = []
        if row["baseline_visual"]:
            reasons = row["bright"]["insufficient_reasons"]
            if not reasons:
                detached_views = optimistic_separate_views(row)
                reasons = (["high_score_view_outside_all_significant_centroids"] if detached_views
                           else ["detector_evidence_pending"])
        else:
            reasons = ["visual_below_threshold"]
        precheck_rows.append({"image_id": key, "image_sha256": row["image_sha256"],
                              "p": row["p"], "highest_view_index": row["highest_view_index"],
                              "detector_status": "pending" if row["baseline_visual"] else "not_triggered",
                              "geometric_reasons": reasons, "unavoidable_detached_view_indices": detached_views})
        if not row["baseline_visual"]:
            continue
        truth = label["fire_label"]
        if truth == 1:
            group = "visual_true_fire"
        else:
            group = "old_rule_remaining_fp" if row["baseline_visual_hsv"] else "old_rule_suppressed_fp"
        counts = summaries[group]
        counts["triggered"] += 1
        if row["bright"]["insufficient_reasons"]:
            continue
        counts["eligible_brightness"] += 1
        if detached_views:
            continue
        counts["eligible_brightness_and_view_protection"] += 1
        if truth == 0:
            eligible_fp_weight += Fraction(*label["human_sampling_weight_ratio"])

    unweighted = prep["controls"]["visual"]["counts"]
    max_suppressed_fp = sum(group["eligible_brightness_and_view_protection"]
                            for name, group in summaries.items() if name != "visual_true_fire")
    weighted = {k: Fraction(v) for k, v in prep["controls"]["visual"]["weighted_counts_exact"].items()}
    f1 = lambda tp, fp, fn: float(2 * tp / (2 * tp + fp + fn))
    args.out.mkdir(parents=True, exist_ok=False)
    precheck_path = args.out / "A_D284_precheck_reasons.jsonl"
    write_jsonl(precheck_path, precheck_rows)
    write_json(args.out / "geometry_bound.json", {
        "scope": "historical D geometry upper bound; assumes all significant components match and no detector flames, "
                 "keeps visual view protection, assumes no true-fire loss for the theoretical maximum F1; "
                 "uses no detector predictions",
        "protocol_sha256": PROTOCOL_SHA256,
        "input_sha256": {"a_evidence": a_sha, "a_receipt": sha_file(prep_receipt_path),
                         "c_manifest": sha_file(c_manifest), "c_controls": sha_file(c_controls),
                         "existing_labels": labels_sha, "script": sha_file(__file__)},
        "a_c_members_and_controls_matching": len(a_rows),
        "artifacts": {precheck_path.name: sha_file(precheck_path)},
        "groups": summaries,
        "optimistic_maximum_suppressed_fp": max_suppressed_fp,
        "optimistic_maximum_suppressed_fp_weight": str(eligible_fp_weight),
        "optimistic_max_unweighted_f1": f1(unweighted["tp"], unweighted["fp"] - max_suppressed_fp, unweighted["fn"]),
        "optimistic_max_weighted_f1": f1(weighted["tp"], weighted["fp"] - eligible_fp_weight, weighted["fn"]),
        "seconds": round(perf_counter() - started, 3),
    })


if __name__ == "__main__":
    main()
