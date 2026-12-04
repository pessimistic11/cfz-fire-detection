"""A12: check the 12-image pre-extraction against the archived H0 cache and the boxes.

Three things are verified before committing to the 1,200-image run:
  1. max_logit and score are bit-identical to the archived per-image H0 cache;
  2. every image really yields 21 boxes in the documented index map, with the full
     view at index 0 and 60%/30% areas as computed by `view_boxes`;
  3. the neighbour-scale pairing the rule relies on is diagnosable from these
     boxes: each 30% view has exactly one matching 60% view under the three stated
     conditions. This is A's independent diagnostic; B's implementation is the
     authoritative one.

Writes A_12张核对_20261124.json
"""
import json
from pathlib import Path

A_ROOT = Path("F:/AI/决赛准备_20261118/多尺度视图复核_20261124/A_视图分数")
OUT = A_ROOT / "out"
OLD = Path("F:/AI/决赛准备_20261118/免训练优化_20261123/A_证据恢复/out/"
           "A_H0基础分数_1200张_20261123.json")
T0 = 0.014730332884937525


def area(box):
    x0, y0, x1, y1 = box
    return (x1 - x0) * (y1 - y0)


def intersection(a, b):
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0
    return (x1 - x0) * (y1 - y0)


def center_in(small, medium):
    # half-open comparison without floats: 2*M.x0 <= S.x0+S.x1 < 2*M.x1
    sx = small[0] + small[2]
    sy = small[1] + small[3]
    return (2 * medium[0] <= sx < 2 * medium[2]) and (2 * medium[1] <= sy < 2 * medium[3])


def pair_count(boxes):
    """Count how many 60% views match each 30% view under the frozen conditions."""
    mediums = [boxes[i] for i in range(1, 5)]
    smalls = [boxes[i] for i in range(5, 21)]
    counts = []
    for small in smalls:
        matches = []
        for index, medium in enumerate(mediums, start=1):
            if area(medium) <= area(small):
                continue
            if not center_in(small, medium):
                continue
            # integer cross-multiplication: inter/S >= 80/100
            if 100 * intersection(medium, small) < 80 * area(small):
                continue
            matches.append(index)
        counts.append(matches)
    return counts


def main():
    rows = [json.loads(line) for line in
            (OUT / "A_12张视图分数_20261124.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    old = {item["id"]: item for item in json.loads(OLD.read_text(encoding="utf-8"))["per_image"]}

    checks = []
    for row in rows:
        reference = old[row["id"]]
        width, height = row["width"], row["height"]
        boxes = row["boxes"]
        geometry = {
            "view_count": len(boxes),
            "full_view_is_index_0": boxes[0] == [0, 0, width, height],
            "full_view_area_ok": area(boxes[0]) == width * height,
            "sixty_percent_areas_ok": all(area(box) == min(width, -(-width * 6 // 10)) *
                                          min(height, -(-height * 6 // 10)) for box in boxes[1:5]),
            "thirty_percent_areas_ok": all(area(box) == min(width, -(-width * 3 // 10)) *
                                           min(height, -(-height * 3 // 10)) for box in boxes[5:21]),
            "boxes_inside_image": all(0 <= b[0] < b[2] <= width and 0 <= b[1] < b[3] <= height
                                      for b in boxes),
            "distinct_boxes": len({tuple(b) for b in boxes}) == 21,
        }
        pairing = pair_count(boxes)
        checks.append({
            "id": row["id"],
            "sha256_matches": row["sha256"] == reference["sha256"],
            "max_logit_equal": row["max_logit"] == reference["max_logit"],
            "score_equal": row["score"] == reference["score"],
            "prediction_equal": row["prediction_at_t0"] == reference["prediction_at_t0"],
            "old_max_logit": reference["max_logit"],
            "new_max_logit": row["max_logit"],
            "argmax_index": row["argmax_index"],
            "geometry": geometry,
            "pairing_one_match_per_small": all(len(m) == 1 for m in pairing),
            "pairing_detail": pairing,
        })

    failures = [c["id"] for c in checks
                if not all(c[key] for key in
                           ("sha256_matches", "max_logit_equal", "score_equal",
                            "prediction_equal", "pairing_one_match_per_small"))
                or not all(c["geometry"].values())]

    payload = {
        "script": "a12_check_12_20261124.py",
        "threshold": T0,
        "checked": len(checks),
        "failures": failures,
        "max_logit_bit_equal": sum(1 for c in checks if c["max_logit_equal"]),
        "score_bit_equal": sum(1 for c in checks if c["score_equal"]),
        "prediction_equal": sum(1 for c in checks if c["prediction_equal"]),
        "pairing_ok": sum(1 for c in checks if c["pairing_one_match_per_small"]),
        "argmax_index_histogram": {
            str(index): sum(1 for c in checks if c["argmax_index"] == index)
            for index in sorted({c["argmax_index"] for c in checks})},
        "checks": checks,
    }
    (OUT / "A_12张核对_20261124.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in
                      ("checked", "failures", "max_logit_bit_equal", "score_bit_equal",
                       "prediction_equal", "pairing_ok", "argmax_index_histogram")},
                     ensure_ascii=False))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
