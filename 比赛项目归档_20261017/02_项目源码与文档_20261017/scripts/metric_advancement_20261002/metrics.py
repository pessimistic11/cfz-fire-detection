"""整数指标、精确晋级门槛、ROC-AUC/AP 与来源族 bootstrap。

交接版第10节：主指标为1100行整数混淆 F1=2TP/(2TP+FP+FN)；
门槛精确检验 2TP*1000000 >= 894130*(2TP+FP+FN)；空分母写 null。
本实现不依赖 sklearn；验收模块独立重算并在测试中与 sklearn 交叉核对。
"""

from __future__ import annotations

from math import log, sqrt

from . import protocol


def confusion_int(pairs) -> dict:
    """pairs: iterable of (true_label_int, pred_int)。返回整数混淆。拒绝 bool。"""
    tp = fp = fn = tn = 0
    for y, p in pairs:
        if isinstance(y, bool) or isinstance(p, bool):
            raise protocol.ProtocolError("混淆矩阵拒绝 bool（必须严格整数0/1）")
        y = int(y)
        p = int(p)
        if y not in (0, 1) or p not in (0, 1):
            raise protocol.ProtocolError(f"非法标签/预测: y={y}, p={p}")
        if y == 1 and p == 1:
            tp += 1
        elif y == 0 and p == 1:
            fp += 1
        elif y == 1 and p == 0:
            fn += 1
        else:
            tn += 1
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def _ratio_or_none(num: int, den: int):
    if den == 0:
        return None
    return num / den


def derived_counts(c: dict) -> dict:
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    f1_den = 2 * tp + fp + fn
    return {
        "n": tp + fp + fn + tn,
        "positives": tp + fn,
        "negatives": fp + tn,
        "predicted_positives": tp + fp,
        "f1": _ratio_or_none(2 * tp, f1_den),
        "precision": _ratio_or_none(tp, tp + fp),
        "recall": _ratio_or_none(tp, tp + fn),
        "specificity": _ratio_or_none(tn, tn + fp),
        "f1_num": 2 * tp,
        "f1_den": f1_den,
    }


def f1_ge_gate(c: dict) -> bool:
    """精确门槛：2TP*1000000 >= 894130*(2TP+FP+FN)。"""
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    return 2 * tp * 1_000_000 >= 894_130 * (2 * tp + fp + fn)


def gate_margin(c: dict) -> dict:
    """返回以 1e-6 为单位的门槛富余量（正数=达标），用于报告而非判定。"""
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    lhs = 2 * tp * 1_000_000
    rhs = 894_130 * (2 * tp + fp + fn)
    den = 2 * tp + fp + fn
    return {"lhs": lhs, "rhs": rhs, "margin_scaled": lhs - rhs, "f1_scaled_den": den}


def compare_f1_int(c1: dict, c2: dict) -> int:
    """整数交叉相乘比较 F1：返回 1/0/-1（c1 更大/相等/更小）。

    F1 = 2TP/(2TP+FP+FN)，分母恒正（池内至少一个正样本 => FN>0 或 TP>0）。
    """
    a = 2 * c1["tp"] * (2 * c2["tp"] + c2["fp"] + c2["fn"])
    b = 2 * c2["tp"] * (2 * c1["tp"] + c1["fp"] + c1["fn"])
    if a > b:
        return 1
    if a < b:
        return -1
    return 0


def compare_recall_int(c1: dict, c2: dict) -> int:
    """整数交叉相乘比较 Recall：返回 1/0/-1。"""
    a = c1["tp"] * (c2["tp"] + c2["fn"])
    b = c2["tp"] * (c1["tp"] + c1["fn"])
    if a > b:
        return 1
    if a < b:
        return -1
    return 0


# ---------------------------------------------------------------------------
# ROC-AUC（Mann-Whitney U，tie 修正）与 AP（逐步精度）
# ---------------------------------------------------------------------------


def roc_auc(scores, labels) -> float | None:
    """正类得分大于负类得分的概率；并列计 0.5。

    全正或全负返回 None（不适用）。
    """
    pos = [s for s, y in zip(scores, labels) if int(y) == 1]
    neg = [s for s, y in zip(scores, labels) if int(y) == 0]
    if not pos or not neg:
        return None
    neg_sorted = sorted(neg)
    total = 0.0
    for s in pos:
        lo = 0
        hi = len(neg_sorted)
        while lo < hi:  # bisect_left: 严格小于 s 的个数
            mid = (lo + hi) // 2
            if neg_sorted[mid] < s:
                lo = mid + 1
            else:
                hi = mid
        less = lo
        lo2 = lo
        hi = len(neg_sorted)
        while lo2 < hi:  # bisect_right: 小于等于 s 的个数
            mid = (lo2 + hi) // 2
            if neg_sorted[mid] <= s:
                lo2 = mid + 1
            else:
                hi = mid
        equal = lo2 - less
        total += less + 0.5 * equal
    return total / (len(pos) * len(neg))


def average_precision(scores, labels) -> float | None:
    """AP：与 sklearn average_precision_score 一致的逐步精度实现。

    按分数降序，在每个不同分数块的末尾计算 precision 和 recall 增量。
    全正或全负返回 None。
    """
    pos_total = sum(1 for y in labels if int(y) == 1)
    if pos_total == 0 or pos_total == len(labels):
        return None
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    ap = 0.0
    tp = 0
    prev_rec = 0.0
    i = 0
    n = len(order)
    while i < n:
        j = i
        while j < n and scores[order[j]] == scores[order[i]]:
            j += 1
        for k in range(i, j):
            if int(labels[order[k]]) == 1:
                tp += 1
        rec = tp / pos_total
        prec = tp / j
        ap += prec * (rec - prev_rec)
        prev_rec = rec
        i = j
    return ap


# ---------------------------------------------------------------------------
# 来源族 bootstrap（第10.1节）
# ---------------------------------------------------------------------------


def source_bootstrap(rows_new, rows_n3, *, draws: int, seed: int, families: list[str]) -> dict:
    """2000次来源族有放回重采样；同一 draw 用于新流程与 N3。

    rows_new/rows_n3: iterable of dict(file_name, fold/source, true_label, pred, score)
    重复抽中的来源必须重复计数（同一来源图片进入多次）。
    每 draw 按重采样后真实 TP+FN 算 Recall 分母；全负 draw 跳过 F1 差。
    """
    import random

    by_family_new: dict[str, list[dict]] = {f: [] for f in families}
    by_family_n3: dict[str, list[dict]] = {f: [] for f in families}
    for r in rows_new:
        by_family_new[r["source_family"]].append(r)
    for r in rows_n3:
        by_family_n3[r["source_family"]].append(r)

    rng = random.Random(seed)
    f1_diffs = []
    recall_new_list = []
    recall_n3_list = []
    draw_indices = []
    skipped_all_negative = 0

    for d in range(draws):
        picks = [rng.randrange(len(families)) for _ in range(len(families))]
        draw_indices.append(picks)
        new_pairs = []
        n3_pairs = []
        for fi in picks:
            fam = families[fi]
            for r in by_family_new[fam]:
                new_pairs.append((r["true_label"], r["pred"]))
            for r in by_family_n3[fam]:
                n3_pairs.append((r["true_label"], r["pred"]))
        c_new = confusion_int(new_pairs)
        c_n3 = confusion_int(n3_pairs)
        d_new = derived_counts(c_new)
        d_n3 = derived_counts(c_n3)
        pos = d_new["positives"]
        if pos == 0:
            skipped_all_negative += 1
            continue
        # 每 draw 重算 Recall 分母 = 重采样后 TP+FN
        recall_new_list.append(d_new["recall"])
        recall_n3_list.append(d_n3["recall"])
        f1_diffs.append(d_new["f1"] - d_n3["f1"])

    def pct(sorted_vals, q):
        if not sorted_vals:
            return None
        idx = (len(sorted_vals) - 1) * q
        lo = int(idx)
        hi = min(lo + 1, len(sorted_vals) - 1)
        frac = idx - lo
        return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac

    sv = sorted(f1_diffs)
    return {
        "draws": draws,
        "seed": seed,
        "valid_draws": len(sv),
        "skipped_all_negative": skipped_all_negative,
        "f1_diff_p2_5": pct(sv, 0.025),
        "f1_diff_p97_5": pct(sv, 0.975),
        "f1_diff_mean": (sum(sv) / len(sv)) if sv else None,
        "recall_new_mean": (sum(recall_new_list) / len(recall_new_list)) if recall_new_list else None,
        "recall_n3_mean": (sum(recall_n3_list) / len(recall_n3_list)) if recall_n3_list else None,
        "note": "只有五个族，区间仅辅助证据；不宣称新独立盲测",
        "draw_indices_head": draw_indices[:20],
    }
