"""A05: export the shared study inputs for B and C, and the shared H0 baseline metrics.

Outputs (all under A_证据恢复/out/):
  1. A_共享输入_D组标签_20261123.json    800 tuning-group records with labels and
     the human sampling weight, so B and C fit parameters on D only.
  2. A_共享输入_全量基础分数_20261123.csv label-free id/sha/max_logit/score for all
     1,200 images, so B/C can join without seeing any label.
  3. A_H0基线_D组指标_20261123.json      H0 metrics on D under the two separate
     accounting schemes the task book requires (human-weighted and mixed), plus
     small-fire hits and AI-only fire counts, as the shared reference B/C must match.

The R group (400) is deliberately absent from every label-bearing export: D holds
those labels. Uncertain images are scored but excluded from all binary metrics.
"""
import csv
import json
from pathlib import Path

A_ROOT = Path("F:/AI/决赛准备_20261118/免训练优化_20261123/A_证据恢复")
OUT = A_ROOT / "out"
MANIFEST = Path("F:/AI/离线火情规则研究_1200张_20261123/打榜策略对照_20261123/"
                "打榜研究合并标签_1200张_20261123.json")
SCORES = OUT / "A_H0基础分数_1200张_20261123.json"
THRESHOLD = 0.014730332884937525


def weighted_counts(rows):
    tp = fp = fn = tn = 0.0
    for row in rows:
        weight = row["weight"]
        label = row["label"]
        prediction = row["prediction"]
        if label == 1 and prediction == 1:
            tp += weight
        elif label == 1 and prediction == 0:
            fn += weight
        elif label == 0 and prediction == 1:
            fp += weight
        else:
            tn += weight
    return tp, fp, fn, tn


def prf(tp, fp, fn, tn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1}


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    scores = json.loads(SCORES.read_text(encoding="utf-8"))
    score_by_id = {item["id"]: item for item in scores["per_image"]}
    if len(score_by_id) != 1200:
        raise SystemExit(f"score rows {len(score_by_id)} != 1200")

    d_labels, d_rows, strata = [], [], {}
    ai_only_fire = 0
    small_hits = 0
    small_total = 0
    for item in manifest["images"]:
        if item["split"] != "调参":
            continue
        score = score_by_id[item["id"]]
        prediction = int(score["score"] >= THRESHOLD)
        ratio = item["human_sampling_weight_ratio"]
        weight = None
        if ratio is not None:
            weight = ratio[0] / ratio[1]
        record = {
            "id": item["id"],
            "path": item["path"],
            "sha256": item["sha256"],
            "fire_label": item["fire_label"],
            "small_fire_label": item["small_fire_label"],
            "label_source": item["label_source"],
            "ai_fire_label": item["ai_fire_label"],
            "human_sampling_weight_ratio": ratio,
            "human_weight": weight,
        }
        d_labels.append(record)
        if item["label_source"] == "ai_only":
            if prediction == 1:
                ai_only_fire += 1
        if item["label_source"] == "human" and item["small_fire_label"] == 1:
            small_total += 1
            if prediction == 1:
                small_hits += 1
        if item["label_source"] == "human" and item["fire_label"] in (0, 1):
            label = int(item["fire_label"])
            key = (str(item["fire_label"]), tuple(ratio) if ratio else None)
            entry = strata.setdefault(key, {"label": label, "weight": weight,
                                            "count": 0, "pred_fire": 0})
            entry["count"] += 1
            entry["pred_fire"] += prediction
            d_rows.append({"id": item["id"], "label": label,
                           "weight": weight if weight is not None else 1.0,
                           "prediction": prediction})

    human_metrics = prf(*weighted_counts(d_rows))
    mixed_rows = []
    for item in manifest["images"]:
        if item["split"] != "调参" or item["fire_label"] not in (0, 1):
            continue
        mixed_rows.append({"label": int(item["fire_label"]), "weight": 1.0,
                           "prediction": int(score_by_id[item["id"]]["score"] >= THRESHOLD)})
    mixed_metrics = prf(*weighted_counts(mixed_rows))

    payload = {
        "script": "a05_export_shared_inputs_20261123.py",
        "threshold": THRESHOLD,
        "score_source": {"path": str(SCORES),
                         "sha256": __import__("hashlib").sha256(SCORES.read_bytes()).hexdigest()},
        "label_source": {"path": str(MANIFEST),
                         "sha256": __import__("hashlib").sha256(MANIFEST.read_bytes()).hexdigest()},
        "h0_on_tuning_group_D": {
            "human_weighted": human_metrics,
            "human_weighted_records": len(d_rows),
            "mixed_equal_weight": mixed_metrics,
            "mixed_records": len(mixed_rows),
            "small_fire_hits": f"{small_hits}/{small_total}",
            "ai_only_predicted_fire": ai_only_fire,
            "ai_only_total": sum(1 for item in manifest["images"]
                                 if item["split"] == "调参" and item["label_source"] == "ai_only"),
            "human_strata": [{"fire_label": k[0],
                              "weight_ratio": None if k[1] is None else f"{k[1][0]}/{k[1][1]}",
                              "count": v["count"],
                              "predicted_fire": v["pred_fire"]}
                             for k, v in sorted(strata.items(), key=lambda kv: str(kv[0]))],
        },
    }

    label_path = OUT / "A_共享输入_D组标签_20261123.json"
    label_path.write_text(
        json.dumps({"split": "调参", "count": len(d_labels),
                    "label_policy": manifest.get("label_policy"),
                    "analysis_weight_policy": manifest.get("analysis_weight_policy"),
                    "records": d_labels},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    csv_path = OUT / "A_共享输入_全量基础分数_20261123.csv"
    with csv_path.open("w", encoding="utf-8", newline="\n") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "sha256", "max_logit", "score"])
        for item in manifest["images"]:
            score = score_by_id[item["id"]]
            writer.writerow([item["id"], item["sha256"],
                             repr(score["max_logit"]), repr(score["score"])])

    metrics_path = OUT / "A_H0基线_D组指标_20261123.json"
    metrics_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")

    print(json.dumps({
        "human_weighted": {k: round(v, 6) if isinstance(v, float) else v
                           for k, v in human_metrics.items()},
        "mixed_equal_weight": {k: round(v, 6) if isinstance(v, float) else v
                               for k, v in mixed_metrics.items()},
        "small_fire_hits": payload["h0_on_tuning_group_D"]["small_fire_hits"],
        "ai_only_predicted_fire": ai_only_fire,
        "records": len(d_labels),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
