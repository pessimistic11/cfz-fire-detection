"""阈值扫描唯一规则（交接版第9.3节）。

评分值范围[0,1]，判正 score >= threshold。
- 枚举池内精确去重分数决定的全部不同二值决策集合（含全判正/全判负/重复分数整组）。
- 代表阈值：全判正 u_min/2（u_min=0 则 0）；中间平台 (uL,uR] 代表中点（浮点舍入到 uL 时用 uR）；
  全判负 u_max<1 用中点，u_max=1 用 np.nextafter(1.0,+inf) 且平台宽度记 0。
- 比较：F1 整数分子分母交叉相乘 → 平局比 Recall → 再比平台宽度 → 再选较低代表阈值。
- 禁止 epsilon/isclose 合并、四舍五入、recall_floor、历史阈值 tie-break。
池内无正标签 → 数据错误停止。
"""

from __future__ import annotations

import numpy as np

from . import metrics as _metrics
from . import protocol


def _build_candidates(scores: np.ndarray) -> list[dict]:
    """按去重分数生成全部候选平台（不计算混淆）。"""
    u = np.unique(scores)  # 升序、精确相等去重
    k = len(u)
    cands = []
    # 全判正：区间 [0, u_min]，代表 u_min/2；u_min=0 则阈值 0
    u_min = float(u[0])
    rep = 0.0 if u_min == 0.0 else u_min / 2.0
    if rep > 0.0 and rep > u_min:  # 不可能，防御
        rep = u_min
    cands.append({
        "kind": "all_positive",
        "interval": "[0, u_min]",
        "rep_threshold": rep,
        "plateau_lo": 0.0,
        "plateau_hi": u_min,
        "plateau_width": u_min,
    })
    # 中间平台：区间 (uL, uR] 代表二者中点，舍入到 uL 时用 uR
    for j in range(1, k):
        ul = float(u[j - 1])
        ur = float(u[j])
        mid = (ul + ur) / 2.0
        if mid <= ul:  # 浮点舍入到 uL：用 uR
            mid = ur
        cands.append({
            "kind": "middle",
            "interval": f"({ul!r}, {ur!r}]",
            "rep_threshold": mid,
            "plateau_lo": ul,
            "plateau_hi": ur,
            "plateau_width": ur - ul,
        })
    # 全判负：区间 (u_max, 1]；u_max=1 时用 nextafter 且宽度记 0
    u_max = float(u[-1])
    if u_max < 1.0:
        rep = (u_max + 1.0) / 2.0
        if rep <= u_max:
            rep = np.nextafter(u_max, 1.0)
        width = 1.0 - u_max
    else:
        rep = float(np.nextafter(1.0, np.inf))
        width = 0.0
    cands.append({
        "kind": "all_negative",
        "interval": f"({u_max!r}, 1]",
        "rep_threshold": rep,
        "plateau_lo": u_max,
        "plateau_hi": 1.0,
        "plateau_width": width,
    })
    return cands


def select_threshold(scores, labels) -> dict:
    """在一个 OOF 池上穷举阈值并按固定规则选择。返回 best 与全部候选。"""
    scores = np.asarray(scores, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int64)
    if scores.ndim != 1 or len(scores) != len(labels_arr):
        raise protocol.ProtocolError("阈值池 scores/labels 形状不一致")
    if len(scores) == 0:
        raise protocol.ProtocolError("阈值池为空")
    if not np.all(np.isfinite(scores)):
        raise protocol.NonFiniteError("阈值池存在非有限分数")
    if scores.min() < 0.0 or scores.max() > 1.0:
        raise protocol.ProtocolError(f"分数超出[0,1]: min={scores.min()!r}, max={scores.max()!r}")
    if not np.any(labels_arr == 1):
        raise protocol.ProtocolError("阈值池无正标签：本轮校准不适用于单类池，按数据错误停止")
    if not np.any(labels_arr == 0):
        raise protocol.ProtocolError("阈值池无负标签：按数据错误停止")

    cands = _build_candidates(scores)
    evaluated = []
    for cand in cands:
        t = float(cand["rep_threshold"])
        preds = (scores >= t).astype(np.int64)
        c = _metrics.confusion_int(zip(labels_arr.tolist(), preds.tolist()))
        evaluated.append({**cand, "confusion": c, "threshold_used": t})

    best = evaluated[0]
    for cand in evaluated[1:]:
        cmp_f1 = _metrics.compare_f1_int(cand["confusion"], best["confusion"])
        if cmp_f1 == 1:
            best = cand
            continue
        if cmp_f1 == 0:
            cmp_rec = _metrics.compare_recall_int(cand["confusion"], best["confusion"])
            if cmp_rec == 1:
                best = cand
                continue
            if cmp_rec == 0:
                # 平台宽度更者优先
                if cand["plateau_width"] > best["plateau_width"]:
                    best = cand
                    continue
                if cand["plateau_width"] == best["plateau_width"]:
                    # 较低代表阈值优先
                    if cand["rep_threshold"] < best["rep_threshold"]:
                        best = cand

    return {
        "threshold": best["rep_threshold"],
        "confusion": best["confusion"],
        "kind": best["kind"],
        "interval": best["interval"],
        "plateau_lo": best["plateau_lo"],
        "plateau_hi": best["plateau_hi"],
        "plateau_width": best["plateau_width"],
        "candidates": evaluated,
        "n_candidates": len(evaluated),
        "n_unique_scores": int(len(np.unique(scores))),
        "n_images": int(len(scores)),
    }


def predictions_at(scores, threshold: float) -> list[int]:
    s = np.asarray(scores, dtype=np.float64)
    return (s >= threshold).astype(np.int64).tolist()
