"""C / N3 protection: the frozen two-of-three-seed box rule.

Frozen rule (task book item 3):
  An image whose light-only branch withdrew a pure-0.55 alarm is restored to 1
  when at least two different seeds each provide a fire box with conf >= 0.25,
  the two boxes have IoU >= 0.30, and both box centres lie inside the main
  model's highest-scoring view box in original half-open coordinates.
  Boundaries are inclusive.  Boxes may overlap lamp bright areas by design.

Only class-0 detections from the frozen extraction are used.  Labels are never
read here; the evaluation step is a separate script.
"""
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

BASE = Path("F:/AI/决赛准备_20261118")
OUT = BASE / "三路免训练实验_20261124/C_N3保护/out"
CONF_MIN = 0.25
IOU_MIN = 0.30
SEED_ORDER = [20260721, 20260722, 20260723]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def iou(first, second):
    x0 = max(first[0], second[0])
    y0 = max(first[1], second[1])
    x1 = min(first[2], second[2])
    y1 = min(first[3], second[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    area_first = (first[2] - first[0]) * (first[3] - first[1])
    area_second = (second[2] - second[0]) * (second[3] - second[1])
    union = area_first + area_second - inter
    return inter / union if union > 0 else 0.0


def centre_inside(box, view):
    cx = (box[0] + box[2]) / 2
    cy = (box[1] + box[3]) / 2
    return view[0] <= cx < view[2] and view[1] <= cy < view[3]


def boxes_by_seed(record):
    mapping = {}
    for entry in record["seeds"]:
        mapping[int(entry["seed"])] = entry["boxes"]
    if sorted(mapping) != SEED_ORDER:
        raise SystemExit(f"{record['image_id']}: seed set mismatch")
    return mapping


def evaluate_record(record):
    view = record["highest_view_box"]
    mapping = boxes_by_seed(record)
    eligible = {seed: [box for box in mapping[seed] if box["conf"] >= CONF_MIN]
                for seed in SEED_ORDER}
    pair_checks = []
    qualified = []
    for first_seed, second_seed in combinations(SEED_ORDER, 2):
        for first in eligible[first_seed]:
            for second in eligible[second_seed]:
                value = iou(first["xyxy"], second["xyxy"])
                inside_first = centre_inside(first["xyxy"], view)
                inside_second = centre_inside(second["xyxy"], view)
                pair_checks.append({
                    "seeds": [first_seed, second_seed],
                    "first_conf": first["conf"], "second_conf": second["conf"],
                    "iou": value, "both_centres_inside_view": inside_first and inside_second,
                    "qualified": value >= IOU_MIN and inside_first and inside_second,
                })
                if value >= IOU_MIN and inside_first and inside_second:
                    qualified.append({
                        "seeds": [first_seed, second_seed],
                        "first_box": first["xyxy"], "second_box": second["xyxy"],
                        "conf": [first["conf"], second["conf"]], "iou": value,
                    })
    if qualified:
        qualified.sort(key=lambda item: (-item["iou"], item["seeds"][0]))
        chosen = qualified[0]
        return 1, "n3_two_seed_boxes", {
            "chosen": chosen, "qualified_pairs": len(qualified),
            "pair_checks": len(pair_checks),
            "max_iou_any_pair": max((item["iou"] for item in pair_checks), default=None),
        }
    eligible_total = sum(len(value) for value in eligible.values())
    seeds_with_boxes = sum(1 for value in eligible.values() if value)
    if eligible_total == 0:
        reason = "n3_no_eligible_box"
    elif seeds_with_boxes == 1:
        reason = "n3_single_seed_only"
    elif all(not item["both_centres_inside_view"] for item in pair_checks):
        reason = "n3_centres_outside_view"
    elif max((item["iou"] for item in pair_checks), default=0.0) < IOU_MIN:
        reason = "n3_iou_below_threshold"
    else:
        reason = "n3_no_qualified_pair"
    return 0, reason, {
        "qualified_pairs": 0, "pair_checks": len(pair_checks),
        "max_iou_any_pair": max((item["iou"] for item in pair_checks), default=None),
    }


def main():
    manifest = read_jsonl(OUT / "C_N3输入清单_20261124.jsonl")
    boxes = {row["image_id"]: row for row in
             read_jsonl(OUT / "C_N3三种子火焰框_20261124.jsonl")}
    if set(boxes) != {row["image_id"] for row in manifest}:
        raise SystemExit("extraction ids do not match the manifest")
    rows = []
    for record in manifest:
        image_id = record["image_id"]
        extraction = boxes[image_id]
        if extraction["image_sha256"] != record["image_sha256"]:
            raise SystemExit(f"{image_id}: sha mismatch in extraction")
        if int(extraction["baseline_light_only"]) != 0:
            raise SystemExit(f"{image_id}: not a withdrawn image")
        candidate, reason, detail = evaluate_record(extraction)
        per_seed = {}
        for entry in extraction["seeds"]:
            best = max((box["conf"] for box in entry["boxes"]), default=0.0)
            per_seed[str(entry["seed"])] = {
                "boxes": len(entry["boxes"]), "max_conf": best,
                "eligible_ge_025": sum(1 for box in entry["boxes"]
                                       if box["conf"] >= CONF_MIN),
            }
        rows.append({
            "image_id": image_id,
            "image_sha256": record["image_sha256"],
            "source_group": record["source_group"],
            "source_subgroup": record["source_subgroup"],
            "p_original": record["p_original"],
            "stage_status": "ok",
            "baseline_prediction": 0,
            "candidate_prediction": candidate,
            "reason": reason,
            "highest_view_index": record["highest_view_index"],
            "highest_view_box": record["highest_view_box"],
            "per_seed": per_seed,
            "pair_detail": detail,
        })
    deliverable = OUT / "C_N3保护配对_20261124.jsonl"
    with open(deliverable, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    restored = [row["image_id"] for row in rows if row["candidate_prediction"] == 1]
    receipt = {
        "rule": {
            "conf_min_inclusive": CONF_MIN, "iou_min_inclusive": IOU_MIN,
            "seeds_required": 2, "seed_order": SEED_ORDER,
            "centre_test": "centre inside highest_view_box, half-open, inclusive lower bound",
            "class": 0, "boxes_may_overlap_bright_areas": True,
        },
        "members": len(rows),
        "restored_candidate_positive": len(restored),
        "restored_ids": restored,
        "reason_counts": {reason: sum(1 for row in rows if row["reason"] == reason)
                          for reason in sorted({row["reason"] for row in rows})},
        "inputs": {
            "manifest_sha256": sha256_file(OUT / "C_N3输入清单_20261124.jsonl"),
            "boxes_sha256": sha256_file(OUT / "C_N3三种子火焰框_20261124.jsonl"),
        },
        "deliverable": str(deliverable),
        "deliverable_sha256": sha256_file(deliverable),
        "predict_protect_code_sha256": sha256_file(Path(__file__)),
        "labels_read": False,
    }
    (OUT / "C_N3保护回执_20261124.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
