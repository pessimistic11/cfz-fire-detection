"""Compare fixed V_official view prefixes on the same archived images and labels."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIGHT = "光源定位复判实施_20261124"
CROSS = "A_C跨场景验证_20261124"
GROUPS = {
    "historical_D": (f"{LIGHT}/A/R1_b_handoff_01/A_D284_recheck.jsonl",
                     f"{LIGHT}/C/historical_D/private_labels/labels.jsonl", 284),
    "external_review_49": (f"{LIGHT}/A/R1_b_handoff_01/A_C49_recheck.jsonl",
                           f"{LIGHT}/C/independent_01/private_labels/labels.jsonl", 49),
    "diagnostic_35": (f"{CROSS}/A/out/A_基础缓存_20261124.jsonl",
                      f"{CROSS}/C/诊断暂存35_01/adapter_labels/labels_20261124.jsonl", 35),
}
LIMITS = (1, 5, 21)
SCORE_CUTOFF = 0.55


def read_rows(relative):
    return [json.loads(line) for line in (ROOT / relative).read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def measure(rows, limit):
    n = str(limit)
    tp = sum(row["label"] == 1 and row["predictions"][n] == 1 for row in rows)
    fp = sum(row["label"] == 0 and row["predictions"][n] == 1 for row in rows)
    fn = sum(row["label"] == 1 and row["predictions"][n] == 0 for row in rows)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": len(rows) - tp - fp - fn,
        "f1": 2 * tp / (2 * tp + fp + fn),
        "small_hits": sum(row["small_fire"] and row["predictions"][n] == 1 for row in rows),
        "small_total": sum(row["small_fire"] for row in rows),
    }


def replay(cache_path, label_path, count):
    cache = read_rows(cache_path)
    label_rows = read_rows(label_path)
    labels = {row["image_id"]: row for row in label_rows}
    ids = [row.get("image_id", row.get("id")) for row in cache]
    if len(cache) != count or len(label_rows) != count or len(set(ids)) != count or set(ids) != set(labels):
        raise ValueError("Cache and labels must match one-to-one")
    rows = []
    for image_id, item in zip(ids, cache, strict=True):
        label = labels[image_id]
        digest = item.get("image_sha256", item.get("sha256"))
        if digest != label["image_sha256"] or label["fire_label"] not in (0, 1):
            raise ValueError(f"Unexpected label binding for {image_id}")
        width, height = item["width"], item["height"]
        boxes, logits = item["boxes"], item["logits"]
        if len(boxes) != 21 or len(logits) != 21 or boxes[0] != [0, 0, width, height]:
            raise ValueError(f"Unexpected view order for {image_id}")
        for start, end, ratio in [(1, 5, 0.6), (5, 21, 0.3)]:
            sizes = {(x2 - x1, y2 - y1) for x1, y1, x2, y2 in boxes[start:end]}
            if sizes != {(math.ceil(width * ratio), math.ceil(height * ratio))}:
                raise ValueError(f"View prefix dimension mismatch for {image_id}")
        scores = {str(limit): 1.0 / (1.0 + math.exp(-max(logits[:limit]))) for limit in LIMITS}
        predicted = {key: int(score >= SCORE_CUTOFF) for key, score in scores.items()}
        cached_score = item.get("p", item.get("score"))
        cached_prediction = item.get("baseline_visual", item.get("prediction_at_t0"))
        if not math.isclose(scores["21"], cached_score, abs_tol=1e-12) or predicted["21"] != cached_prediction:
            raise ValueError(f"21-view cache replay mismatch for {image_id}")
        rows.append({
            "image_id": image_id, "image_sha256": digest, "label": label["fire_label"],
            "small_fire": label["small_fire_label"] == 1,
            "scores": scores, "predictions": predicted,
            "highest_view_index": logits.index(max(logits)),
        })
    return {
        "images": count,
        "metrics": {str(limit): measure(rows, limit) for limit in LIMITS},
        "flips_from_whole_to_21": [row for row in rows if row["predictions"]["1"] != row["predictions"]["21"]],
        "rows": rows,
    }


def main():
    data = {
        "scope": "Archived logits replay at one fixed cutoff. No new forward, no tuned per-method thresholds, no new split.",
        "threshold": SCORE_CUTOFF,
        "prefixes": {"1": "full frame", "5": "full frame plus 4 60% views", "21": "also includes 16 30% views"},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "sources_sha256": {
            path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
            for paths in GROUPS.values() for path in paths[:2]
        },
        "groups": {name: replay(*definition) for name, definition in GROUPS.items()},
    }
    output = Path(__file__).with_name("视觉视图数量对照_20261124.json")
    with output.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    for name, group in data["groups"].items():
        print(name, json.dumps(group["metrics"]), flush=True)


if __name__ == "__main__":
    main()
