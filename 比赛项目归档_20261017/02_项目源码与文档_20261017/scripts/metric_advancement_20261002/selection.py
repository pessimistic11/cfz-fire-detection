"""P4/P5 内层选择、外层评估与裁决（交接版第9.4、10节）。

每外层：合并四来源内层OOF（每图恰好一次）→ 各分支穷举阈值 → 分支比较
（内层F1 → Recall → 固定优先序 YN→YS→S8→S16）→ decision seal → 外层评估。
五个decision seal完成后统一评价；不从消融最高分补晋级。
隔离自检：置换外层标签重算decision，必须逐字段一致（模型/阈值/分支不读外层标签）。
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np

from . import metrics as M
from . import protocol, splits
from .protocol import (
    AcceptanceError,
    ProtocolError,
    StageDependencyError,
    dump_json,
    sha256_text,
    write_status,
)


def _load_all_labels(run_root: Path) -> tuple[dict[str, int], dict[str, int], list[str]]:
    resolved = protocol.load_json(run_root / "input" / "resolved_paths.json")
    raw = protocol.load_json_strict(Path(resolved["labels_json_resolved"]))
    labels = {k: int(v) for k, v in raw.items()}
    rows = list(csv.DictReader(open(protocol.PROJECT_ROOT / protocol.SOURCE_CSV, encoding="utf-8")))
    fold_of = {r["file_name"]: int(r["fold"]) for r in rows}
    fam_of = {r["file_name"]: r["source_family"] for r in rows}
    if set(labels) != set(fold_of):
        raise ProtocolError("labels 与来源CSV成员不一致")
    return labels, fold_of, fam_of


def _branch_inner_scores(run_root: Path, branch: str, outer: int, inner: int) -> dict[str, float]:
    """内层角色 (outer, inner) 的分数：文件名→分数。"""
    if branch in ("S8", "S16"):
        p = run_root / "heads" / branch / f"{branch}_inner_o{outer}_i{inner}_scores.npy"
        if not p.exists():
            raise StageDependencyError(f"缺少内层头分数: {p}")
        arr = np.load(p, allow_pickle=True)
        return {str(r[0]): float(r[1]) for r in arr}
    else:
        p = run_root / "tasks" / "scores" / f"{branch}_inner_o{outer}_i{inner}.csv"
        if not p.exists():
            raise StageDependencyError(f"缺少检测内层角色评分: {p}")
        rows = list(csv.DictReader(open(p, encoding="utf-8")))
        return {r["file_name"]: float(r["score"]) for r in rows}


def _branch_outer_scores(run_root: Path, branch: str, outer: int) -> dict[str, float]:
    if branch in ("S8", "S16"):
        p = run_root / "heads" / branch / f"{branch}_outer_o{outer}_scores.npy"
        if not p.exists():
            raise StageDependencyError(f"缺少外层头分数: {p}")
        arr = np.load(p, allow_pickle=True)
        return {str(r[0]): float(r[1]) for r in arr}
    else:
        p = run_root / "tasks" / "scores" / f"{branch}_outer_o{outer}.csv"
        if not p.exists():
            raise StageDependencyError(f"缺少检测外层评分: {p}")
        rows = list(csv.DictReader(open(p, encoding="utf-8")))
        return {r["file_name"]: float(r["score"]) for r in rows}


def _branch_model_sha(run_root: Path, branch: str, outer: int, kind: str) -> str:
    """决策依赖的模型身份哈希（R5：选择绑定完整依赖，逐文件SHA）。"""
    if branch in ("S8", "S16"):
        items = {}
        if kind == "inner":
            for i in range(5):
                if i == outer:
                    continue
                base = run_root / "heads" / branch / f"{branch}_inner_o{outer}_i{i}.json"
                items[f"i{i}"] = {
                    "json": protocol.sha256_file(base),
                    "scores": protocol.sha256_file(base.with_name(base.stem + "_scores.npy")),
                }
        else:
            base = run_root / "heads" / branch / f"{branch}_outer_o{outer}.json"
            items["outer"] = {
                "json": protocol.sha256_file(base),
                "scores": protocol.sha256_file(base.with_name(base.stem + "_scores.npy")),
            }
        return json.dumps(items, sort_keys=True)
    shas = []
    for seed in protocol.SEEDS:
        tid = f"{branch}_E{outer}_seed{seed}"
        t = protocol.task_last_pt(run_root, tid)
        comp = protocol.load_json(run_root / "tasks" / tid / "completion.json")
        if comp.get("last_pt_sha256") != protocol.sha256_file(t):
            raise ProtocolError(f"{tid} last.pt哈希不一致")
        shas.append(comp["last_pt_sha256"])
    return json.dumps(shas)


def _inner_selection(run_root: Path, outer: int, labels_override: dict[str, int] | None = None) -> dict:
    """对单个外层执行分支内阈值选择与跨分支比较（不读取外层标签，除 override 自检外）。"""
    labels, fold_of, _ = _load_all_labels(run_root)
    if labels_override is not None:
        labels = labels_override

    branch_results = {}
    for branch in ("S8", "S16", "YN", "YS"):
        pool_names, pool_scores, pool_labels = [], [], []
        for i in range(5):
            if i == outer:
                continue
            scores = _branch_inner_scores(run_root, branch, outer, i)
            for fn, s in scores.items():
                if fold_of[fn] != i:
                    raise ProtocolError(f"{branch} outer{outer} inner{i} 评分名单混入fold{fold_of[fn]}")
                pool_names.append(fn)
                pool_scores.append(s)
                pool_labels.append(labels[fn])
        # 每图恰好一次：池应恰为除outer外四来源全部成员
        expected_n = sum(int(r["total"]) for r in protocol.EXPECTED_FOLD_TABLE if r["fold"] != outer)
        if len(pool_names) != expected_n or len(set(pool_names)) != len(pool_names):
            raise ProtocolError(f"{branch} outer{outer} 内层池覆盖错误: {len(pool_names)} vs {expected_n}")
        sel = __import__("scripts.metric_advancement_20261002.threshold", fromlist=["select_threshold"]) \
            .select_threshold(pool_scores, pool_labels)
        c = sel["confusion"]
        branch_results[branch] = {
            "threshold": sel["threshold"],
            "confusion": c,
            "f1": M.derived_counts(c)["f1"],
            "recall": M.derived_counts(c)["recall"],
            "n_inner_pool": len(pool_names),
            "n_candidates": sel["n_candidates"],
            "kind": sel["kind"],
            "plateau_width": sel["plateau_width"],
        }

    # 分支比较：F1 → Recall → 固定优先序
    order = ["YN", "YS", "S8", "S16"]
    winner = order[0]
    for b in order[1:]:
        cw, cb = branch_results[winner]["confusion"], branch_results[b]["confusion"]
        cf = M.compare_f1_int(cb, cw)
        if cf == 1:
            winner = b
        elif cf == 0 and M.compare_recall_int(cb, cw) == 1:
            winner = b
    return {
        "outer": outer,
        "branches": branch_results,
        "winner": winner,
        "priority": protocol.BRANCH_PRIORITY,
    }


def _decision_sha(decision: dict) -> str:
    payload = {k: v for k, v in decision.items() if k != "decision_sha"}
    return sha256_text(json.dumps(payload, ensure_ascii=False, sort_keys=True))


def run_select(run_root: Path) -> int:
    run_root = Path(run_root)
    protocol.require_stage(run_root, "freeze")
    protocol.require_stage(run_root, "extract-semantic")
    protocol.require_stage(run_root, "fit-heads")
    protocol.require_stage(run_root, "train-detectors")
    frozen_sha = protocol.sha256_file(run_root / "protocol" / "frozen_protocol.json")

    for outer in range(5):
        decision = _inner_selection(run_root, outer)
        # 隔离自检：置换外层标签（翻转 fold outer 全部标签）后重算，必须一致
        labels, fold_of, _ = _load_all_labels(run_root)
        flipped = {fn: (1 - y) if fold_of[fn] == outer else y for fn, y in labels.items()}
        shadow = _inner_selection(run_root, outer, labels_override=flipped)
        if shadow["winner"] != decision["winner"] or \
           shadow["branches"] != decision["branches"]:
            raise ProtocolError(f"outer{outer} 外层标签置换改变了选择：隔离失败")
        decision["isolation_check"] = {"permuted_outer_labels": "flipped", "unchanged": True}

        decision["model_sha"] = _branch_model_sha(run_root, decision["winner"], outer, "inner")
        decision["branch_model_sha"] = {
            b: _branch_model_sha(run_root, b, outer, "inner") for b in ("S8", "S16", "YN", "YS")
        }
        decision["frozen_protocol_sha256"] = frozen_sha
        decision["code_hashes"] = protocol.module_source_hashes()
        decision["threshold_rule"] = protocol.THRESHOLD_RULE
        decision["priority"] = protocol.BRANCH_PRIORITY
        decision["decision_sha"] = _decision_sha(decision)
        ddir = run_root / "selection" / f"outer{outer}"
        ddir.mkdir(parents=True, exist_ok=True)
        dump_json(decision, ddir / "decision.json")
        print(f"[select] outer{outer}: winner={decision['winner']} "
              f"thr={decision['branches'][decision['winner']]['threshold']:.6g} "
              f"innerF1={decision['branches'][decision['winner']]['f1']:.6f}")

    write_status(run_root, "select", "COMPLETE", {"n_decisions": 5})
    return 0


# ---------------------------------------------------------------------------
# 外层评估与裁决
# ---------------------------------------------------------------------------


def _load_n3_oof() -> list[dict]:
    p = protocol.N3_ANCHOR["authoritative_oof"]
    protocol.assert_path_allowed(p)
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    if len(rows) != 1100:
        raise ProtocolError("N3 权威OOF行数不是1100")
    return rows


def _ai_review_cross() -> dict:
    """与AI复审清单交叉统计；不可得则写未知。"""
    base = Path("F:/AI/fire_project/reviews/ai_visual_review_20261001")
    p = base / "复审清单_已完成.csv"
    if not p.exists():
        return {"available": False, "note": "AI复审清单不可读，相关行记为未知"}
    try:
        rows = list(csv.DictReader(open(p, encoding="utf-8")))
        cat = {}
        for r in rows:
            fn = r.get("file_name") or r.get("文件名") or ""
            c = r.get("复审分类") or r.get("category") or ""
            if fn:
                cat[fn] = c
        return {"available": True, "n": len(cat), "categories": cat}
    except Exception as e:  # noqa: BLE001
        return {"available": False, "note": f"AI复审清单读取失败: {e!r}"}


def _disputed_samples() -> list[str]:
    p = protocol.PROJECT_ROOT / protocol.DISPUTED_SAMPLES_SOURCE
    d = protocol.load_json(p)
    return list(d["label_disputes"])


def run_evaluate(run_root: Path) -> int:
    run_root = Path(run_root)
    protocol.require_stage(run_root, "select")

    labels, fold_of, fam_of = _load_all_labels(run_root)
    decisions = {o: protocol.load_json(run_root / "selection" / f"outer{o}" / "decision.json") for o in range(5)}

    # ---- 正式外层预测（1100行，每图一次） ----
    rows_out = []
    for o in range(5):
        d = decisions[o]
        winner = d["winner"]
        thr = d["branches"][winner]["threshold"]
        scores = _branch_outer_scores(run_root, winner, o)
        model_sha = _branch_model_sha(run_root, winner, o, "outer")
        for fn, s in scores.items():
            if fold_of[fn] != o:
                raise ProtocolError(f"outer{o} 评分名单混入fold{fold_of[fn]}: {fn}")
            rows_out.append({
                "file_name": fn, "source_family": fam_of[fn], "fold": o,
                "true_label": labels[fn], "selected_branch": winner,
                "score": repr(float(s)), "threshold": repr(float(thr)),
                "pred": 1 if float(s) >= float(thr) else 0,
                "decision_sha": d["decision_sha"], "model_sha": model_sha,
            })
    if len(rows_out) != 1100 or len({r["file_name"] for r in rows_out}) != 1100:
        raise ProtocolError(f"正式预测行数/唯一性错误: {len(rows_out)}")

    eval_dir = run_root / "evaluation"
    eval_dir.mkdir(exist_ok=True)
    with open(eval_dir / "outer_predictions.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)

    # ---- 分支消融（各分支自身inner阈值；禁止替代正式选择） ----
    for branch in ("S8", "S16", "YN", "YS"):
        arows = []
        for o in range(5):
            thr = decisions[o]["branches"][branch]["threshold"]
            scores = _branch_outer_scores(run_root, branch, o)
            for fn, s in scores.items():
                arows.append({"file_name": fn, "fold": o, "true_label": labels[fn],
                              "score": repr(float(s)), "threshold": repr(float(thr)),
                              "pred": 1 if float(s) >= float(thr) else 0})
        with open(eval_dir / f"ablation_{branch}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(arows[0].keys()))
            w.writeheader()
            w.writerows(arows)

    # ---- 总体与逐来源指标 ----
    c_all = M.confusion_int([(r["true_label"], r["pred"]) for r in rows_out])
    overall = {**c_all, **M.derived_counts(c_all)}
    per_source = {}
    for o in range(5):
        src_rows = [r for r in rows_out if r["fold"] == o]
        cs = M.confusion_int([(r["true_label"], r["pred"]) for r in src_rows])
        ds = M.derived_counts(cs)
        per_source[str(o)] = {**cs, **ds,
                              "f1_applicable": ds["positives"] > 0 and ds["positives"] < ds["n"],
                              "note": "全负来源F1/Recall不适用，报告FP/TN/Specificity"}

    branch_freq = {}
    for o in range(5):
        b = decisions[o]["winner"]
        branch_freq[b] = branch_freq.get(b, 0) + 1

    # ---- N3锚点核验与错误迁移 ----
    n3_rows = _load_n3_oof()
    thr_n3 = protocol.N3_ANCHOR["threshold"]
    c_n3 = M.confusion_int([(int(r["true_label"]), 1 if float(r["ensemble_score"]) >= thr_n3 else 0)
                            for r in n3_rows])
    if c_n3 != {"tp": 818, "fp": 158, "fn": 46, "tn": 78}:
        raise ProtocolError(f"N3锚点复算不符: {c_n3}")
    pred_by_name = {r["file_name"]: r["pred"] for r in rows_out}
    n3_by_name = {r["file_name"]: (1 if float(r["ensemble_score"]) >= thr_n3 else 0) for r in n3_rows}
    migration = {"FP_to_TN": 0, "TN_to_FP": 0, "FN_to_TP": 0, "TP_to_FN": 0, "unchanged": 0}
    ai = _ai_review_cross()
    ai_cat = ai.get("categories", {}) if ai.get("available") else {}
    migration_by_review = {}
    for fn, new_p in pred_by_name.items():
        old_p = n3_by_name[fn]
        y = labels[fn]
        if old_p == 1 and y == 0 and new_p == 0:
            k = "FP_to_TN"
        elif old_p == 0 and y == 0 and new_p == 1:
            k = "TN_to_FP"
        elif old_p == 0 and y == 1 and new_p == 1:
            k = "FN_to_TP"
        elif old_p == 1 and y == 1 and new_p == 0:
            k = "TP_to_FN"
        else:
            k = "unchanged"
        migration[k] += 1
        cat = ai_cat.get(fn, "未知")
        migration_by_review.setdefault(k, {})
        migration_by_review[k][cat] = migration_by_review[k].get(cat, 0) + 1

    # ---- 争议样本敏感性（仅排除评分，不重选模型/阈值） ----
    disputed = _disputed_samples()
    sensitivity = {}
    for tag, excl in (("exclude", set(disputed)), ("all", set())):
        pairs = [(r["true_label"], r["pred"]) for r in rows_out if r["file_name"] not in excl]
        cs = M.confusion_int(pairs)
        sensitivity[tag] = {**cs, **M.derived_counts(cs)}
    sensitivity["disputed_files"] = disputed
    sensitivity["note"] = "仅在已完成预测上排除对应行；不重选模型或阈值，不重训"

    # ---- bootstrap 2000（同draw配对N3） ----
    fams = [e["source_family"] for e in protocol.EXPECTED_FOLD_TABLE]
    rows_new = [{"source_family": fam_of[fn], "true_label": labels[fn], "pred": pred_by_name[fn]}
                for fn in pred_by_name]
    rows_n3 = [{"source_family": r["source_family"], "true_label": int(r["true_label"]),
                "pred": n3_by_name[r["file_name"]]} for r in n3_rows]
    boot = M.source_bootstrap(rows_new, rows_n3, draws=protocol.BOOTSTRAP_DRAWS,
                              seed=protocol.BOOTSTRAP_SEED, families=fams)

    # ---- 门槛与裁决 ----
    qualified = M.f1_ge_gate(c_all)
    gm = M.gate_margin(c_all)
    d_all = M.derived_counts(c_all)
    verdict_json = {
        "verdict": "QUALIFIED_FOR_FINAL_FIT" if qualified else "KEEP_N3",
        "scope_claim": "来源隔离内部验证；非独立盲测；非官方测试成绩",
        "overall": overall,
        "per_source": per_source,
        "branch_selection_frequency": branch_freq,
        "n3_anchor": {"threshold": thr_n3, **c_n3,
                      "f1": M.derived_counts(c_n3)["f1"], "recall": M.derived_counts(c_n3)["recall"],
                      "protocol_note": protocol.N3_ANCHOR["protocol_note"]},
        "error_migration_vs_n3": migration,
        "error_migration_by_ai_review_category": migration_by_review,
        "ai_review": {"available": ai.get("available"), "note": ai.get("note", "见封存清单")},
        "disputed_sensitivity": sensitivity,
        "bootstrap": boot,
        "gate_check": {"rule": protocol.GATE["exact_check"], **gm, "pass": qualified},
        "notes": [
            "Recall为并列参考与披露项，不设独立下限",
            "混合来源F1均值明确排除全负来源",
            "正式选择流程混合异尺度分数，不将混合raw池化AUC作为主要论证",
        ],
    }
    dump_json(verdict_json, eval_dir / "verdict.json")

    write_status(run_root, "evaluate", "COMPLETE", {"verdict": verdict_json["verdict"]})
    print(f"[evaluate] {verdict_json['verdict']} F1={overall['f1']:.6f} Recall={overall['recall']:.6f} "
          f"TP={c_all['tp']} FP={c_all['fp']} FN={c_all['fn']} TN={c_all['tn']}")
    return 0
