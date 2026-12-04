#!/usr/bin/env python3
"""N6.F 九模型等权融合正式裁决（本地，20 折回收后执行）。

协议：docs/coordination/N6F多模型融合训练计划.md（2026-08-30 用户批准）。
九成员 = {N3, N5.H, N5.R} × seed {20260721, 20260722, 20260723} 的五折留出逐图分数，
等权算术平均 → 按 N5 校准规则选一次阈值 → 正式门槛裁决。

正式门槛（任一失败即保留 N3）：
  - F1 >= 0.894130
  - Recall >= 0.940000
  - Specificity >= 0.330508（不低于 N3 三 seed）
  - fold 稳定性：>= 3/5 折融合 F1 不低于 N3 对应折
  - 证据完整性：1100 张逐图分数、2000 次配对 bootstrap

用法：
  python scripts/n6f_evaluate.py \
    --n3-pooled <N3 pooled_oof_predictions.csv（含 seed20260721/22/23 列）> \
    --h23-pooled <N5.H seed23 结果包内 pooled CSV> \
    --r23-pooled <N5.R seed23 结果包内 pooled CSV> \
    --new-runs-root <回收目录，含 h21/h22/r21/r22 子目录（各含 oof_predictions/fold*_seed*.csv）> \
    --out-dir <输出目录>
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

N3_REF = {"threshold": 0.03267567345, "f1": 0.889130, "recall": 0.946759, "specificity": 0.330508}
GATES = {"f1_minimum": 0.894130, "recall_minimum": 0.940000, "specificity_minimum": 0.330508,
         "fold_stability_minimum": 3}


def metrics(labels, preds):
    tp = sum(1 for p, l in zip(preds, labels) if p and l)
    fp = sum(1 for p, l in zip(preds, labels) if p and not l)
    fn = sum(1 for l in labels if l) - tp
    tn = len(labels) - tp - fp - fn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec,
            "recall": rec, "specificity": spec, "f1": f1}


def best_threshold(scores, labels):
    uniq = sorted({0.0, *{round(s, 12) for s in scores}})
    npos = sum(labels)
    best = (-1.0, -1.0, 0.0)
    for t in uniq:
        tp = sum(1 for s, l in zip(scores, labels) if s >= t and l == 1)
        fp = sum(1 for s, l in zip(scores, labels) if s >= t and l == 0)
        fn = npos - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / npos
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        if (f1, rec, t) > best:
            best = (f1, rec, t)
    return best[2]


def read_pooled(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    assert len(rows) == 1100, f"{path}: {len(rows)} rows"
    return {r["file_name"]: r for r in rows}


def pool_new_member(run_dir: Path, seed: int):
    """聚合某候选的 5 个 fold 预测 CSV → {file_name: score}，每张图恰好一次。"""
    scores = {}
    pred_dir = run_dir / "oof_predictions"
    for fold in range(5):
        matches = list(pred_dir.glob(f"fold{fold}_seed{seed}.csv"))
        assert len(matches) == 1, f"fold{fold} seed{seed}: expected 1 file, got {matches}"
        for r in csv.DictReader(open(matches[0], encoding="utf-8-sig")):
            assert r["file_name"] not in scores, f"duplicate member {r['file_name']}"
            scores[r["file_name"]] = float(r["score"])
    assert len(scores) == 1100, f"{run_dir}: {len(scores)} scores"
    return scores


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n3-pooled", required=True)
    ap.add_argument("--h23-pooled", required=True)
    ap.add_argument("--r23-pooled", required=True)
    ap.add_argument("--new-runs-root", required=True,
                    help="含 h21/h22/r21/r22 子目录的回收根目录")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n3 = read_pooled(args.n3_pooled)
    h23 = read_pooled(args.h23_pooled)
    r23 = read_pooled(args.r23_pooled)
    files = sorted(n3)
    assert files == sorted(h23) == sorted(r23), "member file sets differ"
    labels = [int(n3[f]["true_label"]) for f in files]
    n = len(files)
    npos = sum(labels)

    members = {}
    for k in ("20260721", "20260722", "20260723"):
        members[f"N3_s{k}"] = [float(n3[f][f"seed{k}"]) for f in files]
    members["H_s20260723"] = [float(h23[f]["candidate_score"]) for f in files]
    members["R_s20260723"] = [float(r23[f]["candidate_score"]) for f in files]
    root = Path(args.new_runs_root)
    for cand, seed in (("h21", 20260721), ("h22", 20260722), ("r21", 20260721), ("r22", 20260722)):
        members[f"{cand.upper()}_s{seed}"] = [
            pool_new_member(root / cand, seed)[f] for f in files]
    assert len(members) == 9, f"expected 9 members, got {len(members)}"

    fused = [sum(col) / len(members) for col in zip(*members.values())]
    t_fused = best_threshold(fused, labels)
    m_fused = metrics(labels, [s >= t_fused for s in fused])
    # N3 参照用三 seed 等权 + 其冻结阈值
    n3_ens = [sum(col) / 3 for col in zip(members["N3_s20260721"],
                                          members["N3_s20260722"], members["N3_s20260723"])]
    m_n3 = metrics(labels, [s >= N3_REF["threshold"] for s in n3_ens])
    flows = {"TP->FN": 0, "FP->TN": 0, "FN->TP": 0, "TN->FP": 0}
    pf = [s >= t_fused for s in fused]
    for p_new, p_old, l in zip(pf, [s >= N3_REF["threshold"] for s in n3_ens], labels):
        if p_old and l and not p_new:
            flows["TP->FN"] += 1
        if p_old and not l and not p_new:
            flows["FP->TN"] += 1
        if not p_old and l and p_new:
            flows["FN->TP"] += 1
        if not p_old and not l and p_new:
            flows["TN->FP"] += 1

    folds = sorted({int(r["fold"]) for r in n3.values()})
    fold_rows = []
    stable_folds = 0
    for fold in folds:
        idx = [i for i, f in enumerate(files) if int(n3[f]["fold"]) == fold]
        m_f = metrics([labels[i] for i in idx], [pf[i] for i in idx])
        m_n = metrics([labels[i] for i in idx], [n3_ens[i] >= N3_REF["threshold"] for i in idx])
        ok = m_f["f1"] >= m_n["f1"] - 1e-12
        stable_folds += int(ok)
        fold_rows.append({"fold": fold, "n": len(idx), "fusion_f1": round(m_f["f1"], 6),
                          "n3_f1": round(m_n["f1"], 6), "not_worse": ok})

    import random
    rng = random.Random(20260830)
    deltas = []
    for _ in range(2000):
        samp = [rng.randrange(n) for _ in range(n)]

        def f1_at(sc, t):
            tp = sum(1 for i in samp if sc[i] >= t and labels[i] == 1)
            fp = sum(1 for i in samp if sc[i] >= t and labels[i] == 0)
            fn = sum(1 for i in samp if labels[i] == 1) - tp
            pr = tp / (tp + fp) if tp + fp else 0.0
            rc = tp / npos
            return 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        deltas.append(f1_at(fused, t_fused) - f1_at(n3_ens, N3_REF["threshold"]))
    deltas.sort()

    checks = {
        "f1_at_least_0_894130": m_fused["f1"] >= GATES["f1_minimum"],
        "recall_at_least_0_940000": m_fused["recall"] >= GATES["recall_minimum"],
        "specificity_at_least_0_330508": m_fused["specificity"] >= GATES["specificity_minimum"],
        "fold_stability_at_least_3_of_5": stable_folds >= GATES["fold_stability_minimum"],
    }
    verdict = {
        "protocol": "n6f_nine_model_equal_weight_fusion_formal_adjudication_20260830",
        "authoritative": True,
        "members": sorted(members),
        "T_fused": t_fused,
        "fusion_metrics": {k: round(v, 6) if isinstance(v, float) else v for k, v in m_fused.items()},
        "n3_three_seed_reference": {k: round(v, 6) if isinstance(v, float) else v for k, v in m_n3.items()},
        "flows_vs_n3": flows,
        "fold_stability": {"stable_folds": stable_folds, "rows": fold_rows},
        "bootstrap_delta_f1_95ci": [round(deltas[49], 6), round(deltas[1949], 6)],
        "checks": checks,
        "decision": "PROMOTE_N6F_REPLACE_N3_PENDING_FULL_TRAIN" if all(checks.values()) else "KEEP_N3_N6F_TO_ABLATION",
    }
    (out_dir / "n6f_formal_verdict.json").write_text(
        json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out_dir / "n6f_pooled_member_scores.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file_name", "true_label", "fold", "fused_score", "pred_fused"] + sorted(members))
        for i, f in enumerate(files):
            w.writerow([f, labels[i], n3[f].get("fold", ""), f"{fused[i]:.12g}", int(pf[i])]
                       + [members[k][i] for k in sorted(members)])
    print(json.dumps({k: verdict[k] for k in
                      ["T_fused", "fusion_metrics", "checks", "decision"]},
                     ensure_ascii=False, indent=1))
    print(f"saved: {out_dir / 'n6f_formal_verdict.json'}")
    return 0


if __name__ == "__main__":
    main()
