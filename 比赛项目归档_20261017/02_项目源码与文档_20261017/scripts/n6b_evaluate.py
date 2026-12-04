#!/usr/bin/env python3
"""N6.B 权威双门槛裁决（本地一次性执行）。

协议：docs/coordination/N6B平衡负样本双模式训练计划.md §5（2026-08-29 冻结）。
云端评估器的 screening/decision 对 N6.B 不具权威性；本脚本是唯一裁决入口。

Gate R（排名筛选，pooled 官方 OOF）：
  - 按 N5 校准规则选 T_rank：max F1 → 平局取高 Recall → 宽平台 → 近 0.11
  - F1 >= 0.884799；Recall >= 0.92；FP <= 175
Gate D（部署资格）：
  - T_deploy = 官方 OOF 上满足 FP <= 47（Specificity>=0.80）的阈值中 Recall 最高者，平局取更高阈值
  - 官方 OOF 在 T_deploy 下 Recall >= 0.90
  - 压力集（本地五折 last.pt 分数）：总误报率均值 <= 45%、纯烟 <= 45%、最差折 <= 60%
裁决动作按协议 §5.3 表。

用法：
  python scripts/n6b_evaluate.py --pooled-csv <云端回收 pooled_oof_predictions.csv> \
    [--stress-scores-csv <本地 stress_scores.csv>] --out-dir <目录>
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

BASELINE = {"threshold": 0.0061644616, "tp": 843, "fp": 205, "fn": 21, "tn": 31,
            "f1": 0.881799, "recall": 0.975694}
N3_THREE_SEED = {"threshold": 0.03267567345, "f1": 0.889130, "recall": 0.946759}
GATE_R = {"f1_minimum": 0.884799, "recall_minimum": 0.92, "fp_maximum": 175}
GATE_D = {"specificity_minimum": 0.80, "official_recall_minimum": 0.90,
          "stress_total_fpr_mean_maximum": 0.45, "stress_smoke_fpr_mean_maximum": 0.45,
          "stress_total_fpr_worst_fold_maximum": 0.60}


def metrics(labels, preds):
    tp = sum(1 for p, l in zip(preds, labels) if p and l)
    fp = sum(1 for p, l in zip(preds, labels) if p and not l)
    fn = sum(1 for l in labels if l) - tp
    tn = len(labels) - tp - fp - fn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec, "f1": f1}


def unique_thresholds(scores):
    return sorted({0.0, *{round(s, 12) for s in scores}})


def select_threshold(scores, labels, rule):
    """rule='rank': max F1 → 高 Recall → 宽平台 → 近 0.11
       rule='deploy': FP<=47 中最高 Recall → 平局取更高阈值"""
    npos = sum(labels)
    cands = []
    uniq = unique_thresholds(scores)
    for t in uniq:
        m = metrics(labels, [s >= t for s in scores])
        cands.append((t, m))
    if rule == "rank":
        best_f1 = max(m["f1"] for _, m in cands)
        tied = [(t, m) for t, m in cands if m["f1"] >= best_f1 - 1e-12]
        best_rec = max(m["recall"] for _, m in tied)
        tied = [(t, m) for t, m in tied if m["recall"] >= best_rec - 1e-12]
        # 平台宽度：uniq 上达到 best_f1 的阈值全局跨度（对平局集合相同）
        f1s = {t: m["f1"] for t, m in cands}
        plateau_ts = [t for t, fv in f1s.items() if fv >= best_f1 - 1e-12]
        plateau_width = (max(plateau_ts) - min(plateau_ts)) if len(plateau_ts) > 1 else 0.0
        tied.sort(key=lambda tm: (abs(tm[0] - 0.11), -tm[0]))
        return tied[0][0], {"best_f1": best_f1, "best_recall": best_rec,
                            "tied_candidates": len(tied), "plateau_width": plateau_width}
    max_fp = 236 - round(GATE_D["specificity_minimum"] * 236)  # FP<=47 ↔ specificity>=0.80
    qualifying = [(t, m) for t, m in cands if m["fp"] <= max_fp]
    if not qualifying:
        return None
    best_rec = max(m["recall"] for _, m in qualifying)
    qualifying = [(t, m) for t, m in qualifying if m["recall"] >= best_rec - 1e-12]
    return max(t for t, _ in qualifying)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pooled-csv", required=True)
    ap.add_argument("--stress-scores-csv")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.pooled_csv, encoding="utf-8-sig")))
    if len(rows) != 1100:
        raise SystemExit(f"pooled rows {len(rows)} != 1100")
    files = [r["file_name"] for r in rows]
    labels = [int(r["true_label"]) for r in rows]
    cand = [float(r["candidate_score"]) for r in rows]
    base = [float(r["baseline_score"]) for r in rows]

    t_rank, rank_info = select_threshold(cand, labels, "rank")
    m_rank = metrics(labels, [s >= t_rank for s in cand])
    m_base = metrics(labels, [s >= BASELINE["threshold"] for s in base])
    flows = {
        "TP->FN": sum(1 for cb, bc, l in zip([s >= t_rank for s in cand],
                                             [s >= BASELINE["threshold"] for s in base], labels)
                      if bc and l and not cb),
        "FP->TN": sum(1 for cb, bc, l in zip([s >= t_rank for s in cand],
                                             [s >= BASELINE["threshold"] for s in base], labels)
                       if bc and not l and not cb),
        "FN->TP": sum(1 for cb, bc, l in zip([s >= t_rank for s in cand],
                                             [s >= BASELINE["threshold"] for s in base], labels)
                       if not bc and l and cb),
        "TN->FP": sum(1 for cb, bc, l in zip([s >= t_rank for s in cand],
                                             [s >= BASELINE["threshold"] for s in base], labels)
                       if not bc and not l and cb),
    }
    gate_r = {
        "T_rank": t_rank,
        "calibration_info": rank_info,
        "metrics": {k: round(v, 6) if isinstance(v, float) else v for k, v in m_rank.items()},
        "checks": {
            "f1_at_least_0_884799": m_rank["f1"] >= GATE_R["f1_minimum"],
            "recall_at_least_0_92": m_rank["recall"] >= GATE_R["recall_minimum"],
            "fp_at_most_175": m_rank["fp"] <= GATE_R["fp_maximum"],
        },
        "baseline_at_frozen_threshold": {k: round(v, 6) if isinstance(v, float) else v
                                         for k, v in m_base.items()},
        "flows_vs_baseline": flows,
    }
    gate_r["pass"] = all(gate_r["checks"].values())

    t_deploy = select_threshold(cand, labels, "deploy")
    gate_d = {"T_deploy_rule": "highest recall with FP<=47 (specificity>=0.80) on pooled official OOF"}
    if t_deploy is None:
        gate_d.update({"T_deploy": None, "pass": False, "reason": "no threshold reaches specificity 0.80"})
    else:
        m_dep = metrics(labels, [s >= t_deploy for s in cand])
        gate_d.update({
            "T_deploy": t_deploy,
            "official_oof_metrics": {k: round(v, 6) if isinstance(v, float) else v for k, v in m_dep.items()},
            "checks": {"official_recall_at_least_0_90": m_dep["recall"] >= GATE_D["official_recall_minimum"]},
        })
        if args.stress_scores_csv:
            srows = list(csv.DictReader(open(args.stress_scores_csv, encoding="utf-8-sig")))
            fold_fpr, smoke_fpr = {}, {}
            for k in range(5):
                sub = [float(r[f"score_fold{k}"]) >= t_deploy for r in srows]
                fold_fpr[k] = sum(sub) / len(sub)
                smoke = [(float(r[f"score_fold{k}"]) >= t_deploy) for r in srows
                         if r["negative_subtype"] == "smoke-only"]
                smoke_fpr[k] = sum(smoke) / len(smoke) if smoke else 0.0
            mean_fpr = sum(fold_fpr.values()) / 5
            worst = max(fold_fpr.values())
            mean_smoke = sum(smoke_fpr.values()) / 5
            gate_d["checks"].update({
                "stress_total_fpr_mean_at_most_0_45": mean_fpr <= GATE_D["stress_total_fpr_mean_maximum"],
                "stress_smoke_only_fpr_mean_at_most_0_45": mean_smoke <= GATE_D["stress_smoke_fpr_mean_maximum"],
                "stress_total_fpr_worst_fold_at_most_0_60": worst <= GATE_D["stress_total_fpr_worst_fold_maximum"],
            })
            gate_d["stress"] = {
                "n_images": len(srows),
                "fold_total_fpr": {k: round(v, 6) for k, v in fold_fpr.items()},
                "fold_smoke_only_fpr": {k: round(v, 6) for k, v in smoke_fpr.items()},
                "mean_total_fpr": round(mean_fpr, 6), "worst_total_fpr": round(worst, 6),
                "mean_smoke_only_fpr": round(mean_smoke, 6),
                "mean_score_fpr_secondary": round(
                    sum(1 for r in srows if float(r["score_mean"]) >= t_deploy) / len(srows), 6),
                "n3_seed23_reference_fpr_at_0_0061644616": 0.926829,
            }
        else:
            gate_d["stress"] = "pending local inference (scripts/n6b_stress_infer.py)"
    gate_d["pass"] = bool(gate_d.get("checks")) and all(gate_d["checks"].values())

    if gate_r["pass"] and gate_d.get("pass"):
        action = "EXPAND_THREE_SEED_AND_TRAIN_DEPLOYMENT_MODEL"
    elif gate_d.get("pass"):
        action = "TRAIN_DEPLOYMENT_MODEL_ONLY_KEEP_N3_FOR_RANKING"
    elif gate_r["pass"]:
        action = "EXPAND_THREE_SEED_FOR_RANKING_KEEP_N3_FOR_DEPLOYMENT"
    else:
        action = "STOP_KEEP_N3_FOR_BOTH_MODES"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "protocol": "n6b_dual_gate_adjudication_20260829",
        "authoritative": True,
        "cloud_evaluator_decision_non_authoritative": True,
        "n3_three_seed_reference": N3_THREE_SEED,
        "gate_r": gate_r, "gate_d": gate_d, "action": action,
    }
    (out_dir / "n6b_dual_gate_verdict.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out_dir / "n6b_pooled_with_preds.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file_name", "true_label", "fold", "source_family", "candidate_score",
                    "baseline_score", "pred_rank", "pred_deploy"])
        for i, r in enumerate(rows):
            w.writerow([r["file_name"], labels[i], r.get("fold", ""), r.get("source_family", ""),
                        cand[i], base[i], int(cand[i] >= t_rank),
                        int(cand[i] >= (t_deploy if t_deploy is not None else 1.0))])
    print(json.dumps({"T_rank": t_rank, "gate_R": gate_r["pass"], "gate_R_checks": gate_r["checks"],
                      "T_deploy": gate_d.get("T_deploy"), "gate_D": gate_d.get("pass"),
                      "action": action}, ensure_ascii=False, indent=1))
    print(f"saved: {out_dir / 'n6b_dual_gate_verdict.json'}")
    return 0


if __name__ == "__main__":
    main()
