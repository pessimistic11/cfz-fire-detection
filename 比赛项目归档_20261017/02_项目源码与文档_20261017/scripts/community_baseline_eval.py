#!/usr/bin/env python3
"""社区开源火灾检测模型在官方 220 dev 上的诊断性基线评估。

状态：DIAGNOSTIC ONLY。本脚本读取 dev 标签做阈值校准，结果只用于校赛消融表中
"开源社区模型对比"一行，不用于任何晋升或排名决策。

治理披露（必读）：
1. rabahdev/fire-smoke-yolov8n 与 SalahALHaismawi/yolov26-fire-detection 的训练数据
   与本地 DFS(D-Fire) 同源。DFS 与官方 1100 之间存在 47 张 pHash<=4 近重复
   （见 docs/coordination/reports/data/DFS数据审计去重与隔离事实报告_20260829.md），
   因此这两个模型的训练知识中包含官方评测图的近重复副本，其 dev 分数存在轻微
   乐观偏置，只能作为外部参照，不得混入任何 ensemble。
2. 禁止在 DFS 压力集（328 张）上评估这两个模型：压力集大概率在其训练集内，
   结果必然被污染。

用法：
  F:/AI/fire_yolo/Scripts/python.exe scripts/community_baseline_eval.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

PROJECT = Path(r"C:\Users\34756\Desktop\人工智能挑战赛")
IMAGES_DIR = PROJECT / "train" / "images"
MANIFEST = PROJECT / "data" / "derived" / "fire_yolo_val" / "manifest.csv"
OUT_DIR = Path(r"F:\AI\fire_project\runs\community_baseline_20260829")

MODELS = [
    {
        "model_id": "rabahdev/fire-smoke-yolov8n",
        "alias": "community_yolov8n_dfire",
        "weights": Path(r"F:\AI\fire_project\models\community_models_20260829\rabahdev_yolov8n_fire_best.pt"),
        "source_url": "https://huggingface.co/rabahdev/fire-smoke-yolov8n",
    },
    {
        "model_id": "SalahALHaismawi/yolov26-fire-detection",
        "alias": "community_yolov26s_dfire",
        "weights": Path(r"F:\AI\fire_project\models\community_models_20260829\salah_yolov26s_fire_best.pt"),
        "source_url": "https://huggingface.co/SalahALHaismawi/yolov26-fire-detection",
    },
]

IMGSZ = 640
CONF = 0.001  # 保留完整分数分布，图像级阈值在评估时校准


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fire_class_indices(names: dict) -> list[int]:
    idx = [i for i, n in names.items() if str(n).strip().lower() == "fire"]
    if not idx:
        raise RuntimeError(f"模型类别中未找到 fire: {names}")
    return idx


def calibrate_max_f1(scores: list[float], labels: list[int]) -> dict:
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    npos = sum(labels)
    best = (-1.0, -1.0, 0.0)
    for k in range(len(order) + 1):
        thr = 0.0 if k == len(order) else scores[order[k]]
        tp = sum(1 for i, s in enumerate(scores) if s >= thr and labels[i] == 1)
        fp = sum(1 for i, s in enumerate(scores) if s >= thr and labels[i] == 0)
        fn = npos - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / npos if npos else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        cand = (f1, rec, thr)
        if cand > best:
            best = cand
    f1, rec, thr = best
    tp = sum(1 for i, s in enumerate(scores) if s >= thr and labels[i] == 1)
    fp = sum(1 for i, s in enumerate(scores) if s >= thr and labels[i] == 0)
    fn = npos - tp
    tn = len(scores) - tp - fp - fn
    prec = tp / (tp + fp) if tp + fp else 0.0
    return {"threshold": thr, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": prec, "recall": rec, "f1": f1}


def main() -> int:
    from ultralytics import YOLO

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(MANIFEST, encoding="utf-8-sig")))
    labels = {r["file_name"]: int(r["label"]) for r in rows}
    files = sorted(labels)
    print(f"dev220: {len(files)} images, positives={sum(labels.values())}")

    per_image = {"file_name": files, "true_label": [labels[f] for f in files]}
    summary = {"status": "DIAGNOSTIC_ONLY_reads_dev_labels", "imgsz": IMGSZ, "conf_floor": CONF, "models": []}

    for spec in MODELS:
        w = spec["weights"]
        model = YOLO(str(w))
        names = model.names
        fire_idx = set(fire_class_indices(names))
        scores = []
        results = model.predict(
            source=[str(IMAGES_DIR / f) for f in files],
            imgsz=IMGSZ, conf=CONF, verbose=False, stream=True,
        )
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                scores.append(0.0)
                continue
            confs = [float(c) for c, cls in zip(r.boxes.conf.tolist(), r.boxes.cls.tolist()) if int(cls) in fire_idx]
            scores.append(max(confs) if confs else 0.0)
        metrics = calibrate_max_f1(scores, [labels[f] for f in files])
        per_image[spec["alias"]] = scores
        entry = {**spec, "weight_sha256": sha256(w), "class_names": {str(k): v for k, v in names.items()},
                 "metrics_at_dev_max_f1": metrics}
        summary["models"].append(entry)
        m = metrics
        print(f"{spec['alias']:28s} thr={m['threshold']:.4f} TP/FP/FN/TN={m['tp']}/{m['fp']}/{m['fn']}/{m['tn']} "
              f"P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.6f} names={names}")

    with open(OUT_DIR / "per_image_scores.csv", "w", newline="", encoding="utf-8") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(per_image.keys())
        wcsv.writerows(zip(*per_image.values()))
    with open(OUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"saved: {OUT_DIR / 'per_image_scores.csv'}")
    print(f"saved: {OUT_DIR / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
