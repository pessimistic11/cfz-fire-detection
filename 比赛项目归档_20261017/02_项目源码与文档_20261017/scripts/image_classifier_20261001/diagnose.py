"""Read-only historical diagnosis; writes only a new report directory."""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

from .common import N3_RUNS, N4_REVIEW, SEEDS, complete_stage, new_stage, read_csv, read_json, sha256, write_csv, write_json
from .metrics import choose_threshold, summarize


def quantiles(values):
    import numpy as np
    return {str(q): float(np.quantile(values, q)) for q in [0, .1, .25, .5, .75, .9, .99, 1]} if values else None


def diagnose(project, output):
    project = Path(project)
    frozen = read_json(project/"configs/frozen_candidates/20260830_n3_submission_baseline.json")
    original = N3_RUNS/"calibration/pooled_oof_predictions.csv"
    if sha256(original) != frozen["authoritative_oof"]["sha256"]:
        raise ValueError("authoritative OOF hash mismatch")
    stage = new_stage(output)
    rows = read_csv(original)
    threshold = frozen["architecture"]["frozen_threshold"]
    labels = read_json(project/"train/train_image.json")
    manifest = read_csv(project/"data/n3_20260820/official1100_grouped_folds.csv")
    if len(rows) != 1100 or set(labels) != {r["file_name"] for r in rows}:
        raise ValueError("official/OOF member mismatch")
    drift = 0
    for r in rows:
        if labels[r["file_name"]] != int(r["true_label"]):
            raise ValueError("OOF label mismatch")
        if abs(sum(float(r[f"seed{s}"]) for s in SEEDS)/3-float(r["ensemble_score"])) > 1e-8:
            raise ValueError("ensemble formula mismatch")
        drift += int(float(r["ensemble_score"]) >= threshold) != int(r["pred"])
    if drift:
        raise ValueError("saved prediction/frozen threshold mismatch")
    metric_rows, distributions = [], []
    for column in [f"seed{s}" for s in SEEDS]+["ensemble_score"]:
        for fold in [None, 0, 1, 2, 3, 4]:
            part = rows if fold is None else [r for r in rows if int(r["fold"]) == fold]
            y, score = [int(r["true_label"]) for r in part], [float(r[column]) for r in part]
            metrics = summarize(y, score, threshold)
            best = choose_threshold(y, score, 0) if any(y) else None
            metric_rows.append({"member": column, "fold": "overall" if fold is None else fold, "threshold": threshold, **metrics,
                                "diagnostic_best_f1": best["metrics"]["f1"] if best else None, "diagnostic_best_threshold": best["threshold"] if best else None,
                                "diagnostic_only": True})
            distributions.append({"member": column, "fold": fold, "positive_fraction": sum(y)/len(y),
                                  "positive_scores": quantiles([s for s, label in zip(score, y) if label]),
                                  "negative_scores": quantiles([s for s, label in zip(score, y) if not label]), "zero_scores": sum(s == 0 for s in score),
                                  "mean_score": sum(score)/len(score), "brier_descriptive": sum((s-label)**2 for s, label in zip(score, y))/len(y),
                                  "calibration_bins": [{"bin": j, "n": len(pairs), "mean_score": sum(s for s, label in pairs)/len(pairs),
                                                        "positive_fraction": sum(label for s, label in pairs)/len(pairs)}
                                                       for j in range(10) if (pairs := [(s, label) for s, label in zip(score, y) if min(9, int(s*10)) == j])],
                                  "claim": "YOLO scores are not calibrated image probabilities; bin statistics descriptive only"})
    reviews = read_csv(N4_REVIEW)
    review_by_name = {r["file_name"]: r for r in reviews}
    errors = []
    for row in rows:
        if int(row["pred"]) == int(row["true_label"]):
            continue
        review = review_by_name.get(row["file_name"])
        if review is None:
            raise ValueError("historical error missing N4 review")
        errors.append({"file_name": row["file_name"], "fold": int(row["fold"]), "error_type": "FP" if int(row["pred"]) else "FN",
                       "semantic_category": review["semantic_category"], "confidence": review["ai_review_confidence"],
                       "bbox_area_ratio": review["min_bbox_area_ratio"], "secondary_tags": review["secondary_tags"],
                       "score": row["ensemble_score"], "review_origin": "AI pre-review plus two user-resolved disputes; not 204 independent human labels"})
    target = {"fold2_fp": Counter(r["semantic_category"] for r in errors if r["fold"] == 2 and r["error_type"] == "FP"),
              "fold4_fn": Counter(r["semantic_category"] for r in errors if r["fold"] == 4 and r["error_type"] == "FN")}
    cross = Counter()
    for row in errors:
        area = float(row["bbox_area_ratio"]) if row["bbox_area_ratio"] else None
        size_bin = "no_bbox" if area is None else "<0.1%" if area < .001 else "0.1%-1%" if area < .01 else "1%-10%" if area < .1 else ">=10%"
        text = row["semantic_category"]+row["secondary_tags"]
        quality = [name for name in ["过曝", "压缩", "模糊", "低照度", "遮挡", "烟雾", "远景", "合成"] if name in text] or ["not_tagged"]
        for flag in quality: cross[(row["fold"], row["error_type"], row["semantic_category"], size_bin, flag)] += 1
    curves, summaries = [], []
    for fold in range(5):
        train_count = sum(int(r["fold"]) != fold for r in manifest)
        for seed in SEEDS:
            folder = N3_RUNS/"oof"/f"fold{fold}_seed{seed}"
            data = read_csv(folder/"results.csv")
            args = {}
            for line in (folder/"args.yaml").read_text(encoding="utf-8").splitlines():
                if ": " in line:
                    key, value = line.split(": ", 1)
                    args[key] = value
            for row in data:
                curves.append({"fold": fold, "seed": seed, **{key: float(value) for key, value in row.items()}})
            lr_cols = [key for key in data[0] if key.startswith("lr/")]
            summaries.append({"fold": fold, "seed": seed, "train_images": train_count, "epochs": len(data),
                              "batch": int(args["batch"]), "estimated_batches_per_epoch": math.ceil(train_count/int(args["batch"])),
                              "estimated_batch_steps": len(data)*math.ceil(train_count/int(args["batch"])),
                              "step_claim": "batch-step estimate only; actual optimizer updates depend on accumulation",
                              "configured_optimizer": args.get("optimizer"), "actual_optimizer": None,
                              "actual_optimizer_evidence": "args.yaml records auto, CSV contains LR but no resolved optimizer name; unavailable in retained files",
                              "lr_first": {c: float(data[0][c]) for c in lr_cols}, "lr_last": {c: float(data[-1][c]) for c in lr_cols},
                              "loss_first": {c: float(data[0][c]) for c in data[0] if "loss" in c},
                              "loss_last": {c: float(data[-1][c]) for c in data[-1] if "loss" in c},
                              "best_detection_map_epoch": int(max(data, key=lambda r: float(r["metrics/mAP50-95(B)"]))["epoch"]),
                              "detection_map_last": float(data[-1]["metrics/mAP50-95(B)"]),
                              "interpretation": "detection metrics, not image-level F1; no checkpoint re-selection"})
    coco = read_json(project/"train/train_coco.json")
    names = {im["id"]: Path(im["file_name"]).name for im in coco["images"]}
    counts = Counter(names[a["image_id"]] for a in coco["annotations"])
    consistency = {"n": len(rows), "prediction_drift": drift, "categories": coco["categories"],
                   "positive_without_box": sum(y == 1 and not counts[name] for name, y in labels.items()),
                   "negative_with_box": sum(y == 0 and bool(counts[name]) for name, y in labels.items()),
                   "new_batch_runtime_claim": "historical runner inspected; fresh CUDA batch/single consistency pending cloud",
                   "official_image_link": "train/images is a junction to F:/AI/fire_project/datasets/official_train_flat_20260922"}
    write_csv(stage/"metrics.csv", metric_rows)
    write_csv(stage/"error_cross_table.csv", errors)
    write_csv(stage/"error_cross_summary.csv", [{"fold": fold, "error_type": kind, "semantic_category": semantic, "min_bbox_area_bin": size, "quality_tag": quality, "n": n}
                                              for (fold, kind, semantic, size, quality), n in sorted(cross.items())])
    write_csv(stage/"training_curves.csv", curves)
    write_json(stage/"score_distributions.json", distributions)
    write_json(stage/"training_summary.json", summaries)
    write_json(stage/"target_errors.json", target)
    write_json(stage/"consistency.json", consistency)
    (stage/"report.md").write_text(
        "# N3 历史诊断与结论勘误\n\n"
        "N3冻结结果为TP/FP/FN/TN=818/158/46/78，F1=0.889130，Recall=0.946759。逐图公式和标签复算无差异。\n\n"
        "Fold2贡献97个FP，Fold4贡献32个FN；语义分布见target_errors.json。整体与各来源AUC、PR-AUC、最佳阈值诊断见metrics.csv。\n\n"
        "最优F1阈值为零表示该评估分布下全判正策略最优，不等同于网络输出恒定或训练塌缩。"
        "固定Qwen JSON契约及B5裁剪复核失败，不能据此否定所有VLM或整图分类。\n\n"
        "15个保留训练目录均有实际LR和损失曲线。args.yaml只记载optimizer=auto，保留的CSV没有解析后的optimizer名称；报告未知，不从配置猜测。"
        "训练步数按图片数/batch估算，不声称等于实际优化器更新次数。\n\n"
        "这是历史诊断，阈值扫描不产生新候选。原始标签和N3冻结权重未修改。新云端CUDA一致性尚待运行。\n", encoding="utf-8")
    complete_stage(stage, {"oof": sha256(original), "review": sha256(N4_REVIEW)})
    return {"output": str(stage), "training_runs": len(summaries), "errors": len(errors), "target_errors": target, "n3_unchanged": True}


if __name__ == "__main__":
    import argparse, json, sys
    if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--project", type=Path, default=Path.cwd()); p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(); print(json.dumps(diagnose(args.project, args.output), ensure_ascii=False, indent=2))
