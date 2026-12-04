#!/usr/bin/env python3
"""B6 部署阈值标定测量（协议：docs/coordination/B6部署阈值标定计划.md §4）。

对日常场景标定集（全部为负样本：灯干扰帧 + Smoke100k 无烟抽样 + 用户截图）
运行 N3 三 seed 部署集成（与 B6 每帧判定同口径：各 seed 最大 fire 框置信度的等权平均），
输出负样本噪声分位数、冻结规则候选阈值，以及官方 OOF 召回代价对照。

用法：
  F:/AI/fire_yolo/Scripts/python.exe scripts/b6_calibration_measure.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from ultralytics import YOLO

PROJECT = Path(r"C:\Users\34756\Desktop\人工智能挑战赛")
CAL = Path(r"F:\AI\fire_project\calibration_20260830")
WEIGHTS = [PROJECT / "models" / "n3_final" / f"seed{s}.pt" for s in (20260721, 20260722, 20260723)]
N3_POOLED = Path(r"F:/AI/fire_project/c_drive_archive_20260830/runs/n3_20260820/recovered/extracted/n3_runs_20260820/calibration/pooled_oof_predictions.csv")
CURRENT_THRESHOLD = 0.03267567345
IMGSZ = 640
CONF = 0.001

SOURCES = [
    ("lamp_frames", CAL / "frames_raw"),
    ("smokefree_everyday", CAL / "frames_smokefree"),
    ("user_everyday", CAL / "everyday_user"),
]


def max_fire_conf(model, path: Path) -> float:
    r = model.predict(source=str(path), imgsz=IMGSZ, conf=CONF, verbose=False, stream=True).__next__()
    if r.boxes is None or len(r.boxes) == 0:
        return 0.0
    return max((float(c) for c, cls in zip(r.boxes.conf.tolist(), r.boxes.cls.tolist()) if int(cls) == 0),
               default=0.0)


def quantiles(values):
    v = sorted(values)
    n = len(v)

    def q(p):
        return v[min(n - 1, int(p * n))]

    return {"n": n, "p50": round(q(0.50), 4), "p90": round(q(0.90), 4), "p95": round(q(0.95), 4),
            "p99": round(q(0.99), 4), "max": round(v[-1], 4),
            "above_0.0327": sum(1 for x in v if x >= CURRENT_THRESHOLD)}


def main() -> int:
    models = [YOLO(str(w)) for w in WEIGHTS]
    rows = []
    for name, folder in SOURCES:
        for f in sorted(folder.iterdir()):
            if f.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            per = [max_fire_conf(m, f) for m in models]
            rows.append({"source": name, "file_name": f.name,
                         "seed21": round(per[0], 6), "seed22": round(per[1], 6),
                         "seed23": round(per[2], 6),
                         "ensemble": round(sum(per) / 3, 6)})
    with (CAL / "calibration_scores.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    ens = [r["ensemble"] for r in rows]
    overall = quantiles(ens)
    p99 = overall["p99"]
    t_candidate = max(p99 * 1.5, 0.05)

    per_source = {name: quantiles([r["ensemble"] for r in rows if r["source"] == name])
                  for name, _ in SOURCES}

    # 官方 OOF 召回代价（既有数据，不重搜）
    n3 = list(csv.DictReader(open(N3_POOLED, encoding="utf-8-sig")))
    npos = sum(int(r["true_label"]) for r in n3)
    ens_official = [sum(float(r[f"seed{s}"]) for s in (20260721, 20260722, 20260723)) / 3 for r in n3]
    tradeoff = []
    for t in sorted({0.03267567345, 0.05, 0.08, 0.1, 0.15, 0.2, round(t_candidate, 4), 0.3}):
        tp = sum(1 for s, r in zip(ens_official, n3) if s >= t and int(r["true_label"]) == 1)
        fp = sum(1 for s, r in zip(ens_official, n3) if s >= t and int(r["true_label"]) == 0)
        fn = npos - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / npos
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        alarm_rate_everyday = sum(1 for x in ens if x >= t) / len(ens)
        tradeoff.append({"threshold": round(t, 4), "official_recall": round(rec, 4),
                         "official_fp": fp, "official_f1": round(f1, 4),
                         "calibration_alarm_rate": round(alarm_rate_everyday, 4)})

    report = {
        "protocol": "b6_deployment_threshold_calibration_20260830",
        "n_calibration_images": len(rows),
        "current_threshold": CURRENT_THRESHOLD,
        "negative_quantiles_overall": overall,
        "negative_quantiles_per_source": per_source,
        "frozen_rule": "T_candidate = max(P99(neg)*1.5, 0.05)",
        "T_candidate": round(t_candidate, 4),
        "tradeoff_table": tradeoff,
    }
    (CAL / "calibration_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    main()
