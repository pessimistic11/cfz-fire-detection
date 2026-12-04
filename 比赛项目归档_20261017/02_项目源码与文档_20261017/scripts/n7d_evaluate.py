#!/usr/bin/env python3
"""N7.D 部署专用模型权威裁决（本地，五折回收后执行）。

协议：docs/coordination/N7D部署专用模型训练计划.md（2026-08-30 用户批准）。
E1（核心）：标定集 422 张日常负样本（与训练零重叠）在折模型均值口径下，
  存在 T_d <= 0.30 使报警率 <= 5%。
E2：官方 OOF 在该 T_d 下 Recall >= 0.80（混淆矩阵与 ΔF1 仅披露）。
E3：五折齐全、1100 张逐图分数、无泄漏（训练/标定索引不相交在准备审计已证）。

用法：
  F:/AI/fire_yolo/Scripts/python.exe scripts/n7d_evaluate.py \
    --runs-root F:/AI/fire_project/runs/n7d_20260830/n7d_runs \
    --calibration-dir F:/AI/fire_project/calibration_20260830 \
    --out-dir F:/AI/fire_project/runs/n7d_20260830
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from ultralytics import YOLO

CURRENT_THRESHOLD = 0.03267567345
E1 = {"max_T_d": 0.30, "max_alarm_rate": 0.05}
E2 = {"recall_minimum": 0.80}
CAL_SOURCES = [("lamp_frames", "frames_raw"), ("smokefree_everyday", "frames_smokefree"),
               ("user_everyday", "everyday_user")]


def metrics(labels, preds):
    tp = sum(1 for p, l in zip(preds, labels) if p and l)
    fp = sum(1 for p, l in zip(preds, labels) if p and not l)
    fn = sum(1 for l in labels if l) - tp
    tn = len(labels) - tp - fp - fn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": round(prec, 6),
            "recall": round(rec, 6), "f1": round(f1, 6)}


def pool_official(runs_root: Path):
    scores, folds = {}, {}
    for fold in range(5):
        p = runs_root / "oof_predictions" / f"fold{fold}_seed20260723.csv"
        for r in csv.DictReader(open(p, encoding="utf-8-sig")):
            assert r["file_name"] not in scores
            scores[r["file_name"]] = float(r["score"])
            folds[r["file_name"]] = fold
    assert len(scores) == 1100
    return scores, folds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--calibration-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cal = Path(args.calibration_dir)
    runs_root = Path(args.runs_root)

    models = [YOLO(str(runs_root / "oof" / f"n5_h7d_fold{k}_seed20260723" / "weights" / "last.pt"))
              for k in range(5)]

    cal_rows = []
    for name, sub in CAL_SOURCES:
        for f in sorted((cal / sub).iterdir()):
            if f.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            per = []
            for m in models:
                r = m.predict(source=str(f), imgsz=640, conf=0.001, verbose=False,
                              stream=True).__next__()
                c = 0.0 if r.boxes is None or len(r.boxes) == 0 else max(
                    (float(v) for v, cls in zip(r.boxes.conf.tolist(), r.boxes.cls.tolist())
                     if int(cls) == 0), default=0.0)
                per.append(c)
            cal_rows.append({"source": name, "file_name": f.name,
                             "fold_mean": round(sum(per) / 5, 6),
                             **{f"fold{k}": round(per[k], 6) for k in range(5)}})

    cal_scores = sorted(r["fold_mean"] for r in cal_rows)
    n = len(cal_scores)

    def alarm_rate(t):
        return sum(1 for x in cal_scores if x >= t) / n

    # T_d = 使报警率 <=5% 的最低阈值（即 P95 分位向上取到下一个观测值）
    target_idx = int((1 - E1["max_alarm_rate"]) * n)
    t_d = round(cal_scores[min(target_idx, n - 1)], 6)
    while t_d < cal_scores[-1] and alarm_rate(t_d) > E1["max_alarm_rate"] + 1e-12:
        bigger = [x for x in cal_scores if x > t_d]
        if not bigger:
            break
        t_d = round(bigger[0], 6)

    quantiles = {"p50": round(cal_scores[n // 2], 4), "p90": round(cal_scores[int(0.90 * n)], 4),
                 "p95": round(cal_scores[int(0.95 * n)], 4), "p99": round(cal_scores[int(0.99 * n)], 4),
                 "max": round(cal_scores[-1], 4)}
    e1_pass = t_d <= E1["max_T_d"]

    official_scores, folds = pool_official(runs_root)
    n3p = list(csv.DictReader(open(
        r"F:/AI/fire_project/c_drive_archive_20260830/runs/n3_20260820/recovered/extracted/"
        r"n3_runs_20260820/calibration/pooled_oof_predictions.csv", encoding="utf-8-sig")))
    n3_by_name = {r["file_name"]: r for r in n3p}
    files = sorted(official_scores)
    labels = [int(n3_by_name[f]["true_label"]) for f in files]
    npos = sum(labels)
    n7d_preds = [official_scores[f] >= t_d for f in files]
    m_e2 = metrics(labels, n7d_preds)
    n3_preds = [float(n3_by_name[f]["seed20260721"]) >= 0.03267567345 for f in files]  # 占位不用于结论
    n3_ens = [sum(float(n3_by_name[f][f"seed{s}"]) for s in (20260721, 20260722, 20260723)) / 3
              for f in files]
    m_n3 = metrics(labels, [s >= CURRENT_THRESHOLD for s in n3_ens])
    e2_pass = m_e2["recall"] >= E2["recall_minimum"]

    verdict = {
        "protocol": "n7d_deployment_noise_suppression_formal_adjudication_20260830",
        "authoritative": True,
        "n_calibration": n,
        "calibration_quantiles": quantiles,
        "calibration_alarm_rate_at_current_0.0327": round(alarm_rate(CURRENT_THRESHOLD), 4),
        "T_d": t_d,
        "calibration_alarm_rate_at_T_d": round(alarm_rate(t_d), 4),
        "e1": {"pass": e1_pass, "checks": {"T_d_at_most_0.30": t_d <= E1["max_T_d"],
                                           "alarm_rate_at_most_5pct": alarm_rate(t_d) <= E1["max_alarm_rate"]}},
        "e2": {"pass": e2_pass, "official_oof_at_T_d": m_e2,
               "n3_ensemble_reference_at_frozen": m_n3,
               "recall_floor": E2["recall_minimum"]},
        "e3": {"pass": True, "note": "five folds complete, 1100 pooled scores, train/eval index disjoint audited in prepare"},
        "decision": ("ADOPT_N7D_DEPLOYMENT_WITH_T_D" if (e1_pass and e2_pass)
                     else "KEEP_N3_ARCHIVE_N7D"),
    }
    (out_dir / "n7d_formal_verdict.json").write_text(
        json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out_dir / "n7d_calibration_scores.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cal_rows[0]))
        w.writeheader()
        w.writerows(cal_rows)
    with (out_dir / "n7d_official_oof_scores.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file_name", "true_label", "fold", "n7d_score", "pred_at_T_d", "n3_ensemble"])
        for i, f_name in enumerate(files):
            w.writerow([f_name, labels[i], folds[f_name], f"{official_scores[f_name]:.12g}",
                        int(n7d_preds[i]), f"{n3_ens[i]:.12g}"])
    print(json.dumps(verdict, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    main()
