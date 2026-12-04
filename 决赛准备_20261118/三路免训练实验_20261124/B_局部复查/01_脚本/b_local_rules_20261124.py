"""B: 光源引导的局部复查（冻结规则）。

起点：纯 0.55=1 且 只查光源=0 的图。用已匹配显著亮斑的合并外接矩形，在工作区
（最高分视图 1.5 倍上下文；只跑整图时取整图）内取矩形外侧四块原色裁剪，
用同一冻结 V_official 的 21 视图评分。任一局部 p>=0.55 恢复原告警。

本模块只做几何与决策，模型评分由调用方注入。
"""
import json
import math
import pathlib

SIDE_MIN_PIXELS = 48
AREA_MIN_WORKSPACE_RATIO = (1, 20)  # 5%
ORDER = ("left", "right", "top", "bottom")
FIRE_P_MIN = 0.55


def merge_boxes(boxes):
    """合并外接矩形，半开 XYXY。"""
    if not boxes:
        raise ValueError("没有可合并的亮斑框")
    return [
        int(min(box[0] for box in boxes)),
        int(min(box[1] for box in boxes)),
        int(max(box[2] for box in boxes)),
        int(max(box[3] for box in boxes)),
    ]


def workspace_of(highest_box, context_crop, width, height):
    """工作区：有上下文取上下文，只跑整图时取整图。"""
    if context_crop is not None:
        return [int(v) for v in context_crop]
    return [0, 0, int(width), int(height)]


def _clip(box, width, height):
    left, top, right, bottom = box
    return [max(0, min(int(left), width)), max(0, min(int(top), height)),
            max(0, min(int(right), width)), max(0, min(int(bottom), height))]


def peripheral_crops(rect, workspace, width, height):
    """矩形外侧四块裁剪，裁回原图后按规则丢弃并去重。

    返回 (kept, dropped)，均为 [{"side","box","reason"}]。
    """
    left, top, right, bottom = rect
    wl, wt, wr, wb = workspace
    candidates = [
        ("left", [wl, wt, left, wb]),
        ("right", [right, wt, wr, wb]),
        ("top", [wl, wt, wr, top]),
        ("bottom", [wl, bottom, wr, wb]),
    ]
    num, den = AREA_MIN_WORKSPACE_RATIO
    workspace_area = max(0, wr - wl) * max(0, wb - wt)
    kept, dropped, seen = [], [], set()
    for side, raw in candidates:
        box = _clip(raw, width, height)
        width_px = box[2] - box[0]
        height_px = box[3] - box[1]
        if width_px < SIDE_MIN_PIXELS or height_px < SIDE_MIN_PIXELS:
            dropped.append({"side": side, "box": box, "reason": "side_below_48"})
            continue
        area = width_px * height_px
        if area * den < workspace_area * num:
            dropped.append({"side": side, "box": box, "reason": "area_below_5pct_workspace"})
            continue
        key = tuple(box)
        if key in seen:
            dropped.append({"side": side, "box": box, "reason": "duplicate"})
            continue
        seen.add(key)
        kept.append({"side": side, "box": box})
    return kept, dropped


def probability(logit):
    if logit >= 0:
        return 1 / (1 + math.exp(-logit))
    exponent = math.exp(logit)
    return exponent / (1 + exponent)


def decide(scores):
    """scores: [{"side","box","p_local"}]。返回 (candidate, stage_status, reason)。"""
    if not scores:
        return 1, "local_insufficient", "no_valid_crop_keep_original_alarm"
    best = max(scores, key=lambda item: item["p_local"])
    if best["p_local"] >= FIRE_P_MIN:
        return 1, "rescued_by_local", f"local_view_ge_0.55:{best['side']}"
    return 0, "kept_retracted", f"all_local_views_below_0.55:max={best['p_local']:.6f}"


def protocol_record():
    return {
        "protocol_id": "CFZ_local_recheck_20261124",
        "revision": 1,
        "start_set": "纯0.55=1 且 只查光源=0",
        "matched_component_rect": "已匹配显著亮斑包围框的合并外接矩形",
        "workspace": "最高分视图 1.5 倍上下文；只跑整图时取整图",
        "crops": {
            "order": list(ORDER),
            "left": "[L,T,l,B]",
            "right": "[r,T,R,B]",
            "top": "[L,T,R,t]",
            "bottom": "[L,b,R,B]",
            "side_min_pixels_inclusive": SIDE_MIN_PIXELS,
            "area_min_workspace_ratio": list(AREA_MIN_WORKSPACE_RATIO),
            "dedupe": "按左、右、上、下顺序对裁剪几何去重",
            "max_crops": 4,
            "resample": "原图 RGB，保留原色",
        },
        "local_scoring": {
            "model": "V_official 冻结权重",
            "views": 21,
            "preprocess": "384 letterbox pad=128，BF16 autocast，8+8+5",
            "fire_p_min_inclusive": FIRE_P_MIN,
        },
        "decision": {
            "any_local_ge": "恢复原主模型告警",
            "otherwise": "维持上轮撤回",
            "no_valid_crop": "保留原主模型告警，单列 local_insufficient，不计入定位找回真火",
        },
    }
