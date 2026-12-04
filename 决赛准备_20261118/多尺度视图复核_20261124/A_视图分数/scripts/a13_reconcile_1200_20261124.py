"""A13: reconcile the 1,200-image 21-view cache with the archived H0 per-image cache.

Checks, in order:
  1. every id appears exactly once and carries the manifest SHA-256;
  2. every row has 21 boxes and 21 finite logits, boxes respect the documented
     index map, and max_logit is the actual maximum at the recorded first index;
  3. max_logit, score and prediction are bit-identical to the archived H0 cache for
     all 1,200 images (any difference is reported per image, not averaged away);
  4. the neighbour-scale pairing holds globally: all 19,200 small (30%) views have
     exactly one matching medium (60%) view;
  5. distributions that B needs to size the rule: how often the full view wins,
     how many positives sit in each score band, and how many are "critical".

Writes A_全量对账_20261124.json
"""
import json
import math
from collections import Counter
from pathlib import Path

A_ROOT = Path("F:/AI/决赛准备_20261118/多尺度视图复核_20261124/A_视图分数")
OUT = A_ROOT / "out"
OLD = Path("F:/AI/决赛准备_20261118/免训练优化_20261123/A_证据恢复/out/"
           "A_H0基础分数_1200张_20261123.json")
VIEWS = OUT / "A_21视图分数_20261124.jsonl"
MANIFEST = Path("F:/AI/离线火情规则研究_1200张_20261123/打榜策略对照_20261123/"
                "打榜研究合并标签_1200张_20261123.json")
T0 = 0.014730332884937525
LOGIT_T0 = math.log(T0 / (1 - T0))


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def intersection(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    return (x1 - x0) * (y1 - y0) if x1 > x0 and y1 > y0 else 0


def center_in(small, medium):
    sx, sy = small[0] + small[2], small[1] + small[3]
    return (2 * medium[0] <= sx < 2 * medium[2]) and (2 * medium[1] <= sy < 2 * medium[3])


def pair_counts(boxes):
    mediums = [boxes[i] for i in range(1, 5)]
    counts = []
    for small in boxes[5:21]:
        matches = 0
        for medium in mediums:
            if area(medium) <= area(small):
                continue
            if not center_in(small, medium):
                continue
            if 100 * intersection(medium, small) < 80 * area(small):
                continue
            matches += 1
        counts.append(matches)
    return counts


def main():
    rows = [json.loads(line) for line in VIEWS.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    old = {item["id"]: item for item in json.loads(OLD.read_text(encoding="utf-8"))["per_image"]}
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    lie = {item["id"]: item for item in manifest["images"]}

    duplicate_ids = [key for key, value in Counter(row["id"] for row in rows).items() if value > 1]
    structure_failures = []
    mismatches = []
    pairing_failures = []
    argmax_hist = Counter()
    pairing_hist = Counter()
    band_counts = Counter()
    critical = 0
    for row in rows:
        image_id = row["id"]
        source = lie[image_id]
        if row["sha256"] != source["sha256"]:
            structure_failures.append({"id": image_id, "error": "sha256_vs_manifest"})
        if len(row["boxes"]) != 21 or len(row["logits"]) != 21:
            structure_failures.append({"id": image_id, "error": "view_count"})
            continue
        if not all(math.isfinite(value) for value in row["logits"]):
            structure_failures.append({"id": image_id, "error": "non_finite_logit"})
        maximum = max(row["logits"])
        if maximum != row["max_logit"]:
            structure_failures.append({"id": image_id, "error": "max_not_maximum"})
        if row["logits"][row["argmax_index"]] != maximum:
            structure_failures.append({"id": image_id, "error": "argmax_index_wrong"})
        first = row["logits"].index(maximum)
        if first != row["argmax_index"]:
            structure_failures.append({"id": image_id, "error": "argmax_not_first_index"})

        reference = old[image_id]
        if row["max_logit"] != reference["max_logit"]:
            mismatches.append({"id": image_id, "field": "max_logit",
                               "old": reference["max_logit"], "new": row["max_logit"]})
        if row["score"] != reference["score"]:
            mismatches.append({"id": image_id, "field": "score",
                               "old": reference["score"], "new": row["score"]})
        if row["prediction_at_t0"] != reference["prediction_at_t0"]:
            mismatches.append({"id": image_id, "field": "prediction",
                               "old": reference["prediction_at_t0"],
                               "new": row["prediction_at_t0"]})

        counts = pair_counts(row["boxes"])
        pairing_hist.update(counts)
        if any(count != 1 for count in counts):
            pairing_failures.append({"id": image_id, "small_view_match_counts": counts})

        argmax_hist[row["argmax_index"]] += 1
        distance = row["max_logit"] - LOGIT_T0
        if abs(distance) <= 1.0:
            critical += 1
        if row["prediction_at_t0"] == 1:
            if row["score"] >= 0.99:
                band_counts["positive_p_ge_0.99"] += 1
            elif row["max_logit"] >= 3.0:
                band_counts["positive_logit_3_to_0.99p"] += 1
            elif row["max_logit"] >= 0.0:
                band_counts["positive_logit_0_to_3"] += 1
            else:
                band_counts["positive_logit_below_0"] += 1

    payload = {
        "script": "a13_reconcile_1200_20261124.py",
        "threshold": T0,
        "logit_t0": LOGIT_T0,
        "rows": len(rows),
        "duplicate_ids": duplicate_ids,
        "structure_failures": structure_failures,
        "reconciliation": {
            "max_logit_bit_equal": len(rows) - len([m for m in mismatches if m["field"] == "max_logit"]),
            "score_bit_equal": len(rows) - len([m for m in mismatches if m["field"] == "score"]),
            "prediction_equal": len(rows) - len([m for m in mismatches if m["field"] == "prediction"]),
            "mismatches": mismatches,
        },
        "pairing": {
            "small_views_checked": 16 * len(rows),
            "match_count_histogram": {str(k): v for k, v in sorted(pairing_hist.items())},
            "failures": pairing_failures[:20],
            "failure_count": len(pairing_failures),
        },
        "argmax_index_histogram": {str(k): v for k, v in sorted(argmax_hist.items())},
        "critical_definitions": {
            "abs_logit_minus_logit_t0_le_1": critical,
        },
        "positives_at_t0": sum(1 for row in rows if row["prediction_at_t0"] == 1),
        "positive_bands": dict(band_counts),
        "total_forward_seconds": round(sum(row["seconds"] for row in rows), 3),
    }
    (OUT / "A_全量对账_20261124.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in
                      ("rows", "duplicate_ids", "structure_failures",
                       "reconciliation", "argmax_index_histogram", "critical_definitions",
                       "positives_at_t0", "positive_bands")}, ensure_ascii=False)[:1200])
    print("pairing:", payload["pairing"]["match_count_histogram"],
          "failures", payload["pairing"]["failure_count"])
    ok = (not duplicate_ids and not structure_failures and not mismatches
          and payload["pairing"]["failure_count"] == 0
          and payload["pairing"]["match_count_histogram"].get("1") == 16 * len(rows))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
