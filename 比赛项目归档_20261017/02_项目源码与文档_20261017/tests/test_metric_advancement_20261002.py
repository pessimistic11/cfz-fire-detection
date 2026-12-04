"""P0 方法验收测试：阈值规则、整数指标、精确门槛、任务图、输入映射拒绝。

不读取正式测试图片/标签；不进入 blind/lockbox。运行于无GPU环境。
"""

from __future__ import annotations

import numpy as np
import pytest

from scripts.metric_advancement_20261002 import metrics as M
from scripts.metric_advancement_20261002 import protocol as P
from scripts.metric_advancement_20261002 import splits as S
from scripts.metric_advancement_20261002 import threshold as T
from scripts.metric_advancement_20261002.prepare import _load_labels_strict, _load_source_csv

try:
    from sklearn.metrics import average_precision_score, roc_auc_score

    HAVE_SKLEARN = True
except ImportError:  # pragma: no cover
    HAVE_SKLEARN = False


# ---------------------------------------------------------------------------
# 阈值枚举与代表阈值
# ---------------------------------------------------------------------------


def _pool(scores, labels):
    return list(map(float, scores)), list(map(int, labels))


def test_threshold_basic_middle_plateau():
    scores, labels = _pool([0.1, 0.2, 0.3], [0, 1, 0])
    r = T.select_threshold(scores, labels)
    assert r["n_candidates"] == 4  # k=3 → k+1
    assert r["n_unique_scores"] == 3
    # 最优: (0.1,0.2] 集合 {0.2,0.3}: TP=1 FP=1 FN=0 → F1 0.667 高于其余
    assert r["threshold"] == pytest.approx(0.15)
    assert r["confusion"] == {"tp": 1, "fp": 1, "fn": 0, "tn": 1}
    assert r["kind"] == "middle"


def test_threshold_duplicate_scores_stay_grouped():
    scores, labels = _pool([0.5, 0.5, 0.7], [1, 0, 1])
    r = T.select_threshold(scores, labels)
    assert r["n_unique_scores"] == 2
    assert r["n_candidates"] == 3
    # 最优: 全判正 TP=2 FP=1 FN=0 F1=0.8
    assert r["kind"] == "all_positive"
    assert r["threshold"] == pytest.approx(0.25)
    assert r["confusion"] == {"tp": 2, "fp": 1, "fn": 0, "tn": 0}


def test_threshold_zero_min_rep_is_zero():
    scores, labels = _pool([0.0, 0.4], [0, 1])
    r = T.select_threshold(scores, labels)
    ap = [c for c in r["candidates"] if c["kind"] == "all_positive"][0]
    assert ap["rep_threshold"] == 0.0
    assert ap["plateau_width"] == 0.0
    # 最优应为中间平台 (0,0.4] → TP=1 FP=0
    assert r["kind"] == "middle"
    assert r["confusion"] == {"tp": 1, "fp": 0, "fn": 0, "tn": 1}


def test_threshold_one_max_uses_nextafter():
    scores, labels = _pool([0.3, 1.0], [1, 0])
    r = T.select_threshold(scores, labels)
    an = [c for c in r["candidates"] if c["kind"] == "all_negative"][0]
    assert an["rep_threshold"] == float(np.nextafter(1.0, np.inf))
    assert an["plateau_width"] == 0.0
    assert 1.0 < an["rep_threshold"] < 1.0000000001


def test_threshold_midpoint_rounding_to_ul_uses_ur():
    ur = float(np.nextafter(0.5, 1.0))
    scores, labels = _pool([0.5, ur], [0, 1])
    r = T.select_threshold(scores, labels)
    assert r["kind"] == "middle"
    # 中点 (0.5+ur)/2 浮点舍入到 0.5(=uL, 偶数尾数) → 必须改用 uR
    assert r["threshold"] == ur
    # 判正只含正样本：阈值若落到 0.5 会把负样本 0.5 误判正
    preds = T.predictions_at(scores, r["threshold"])
    assert preds == [0, 1]


def test_threshold_no_epsilon_merging():
    a = 0.1
    b = 0.1 + 1e-15
    assert a != b
    scores, labels = _pool([a, b], [0, 1])
    r = T.select_threshold(scores, labels)
    assert r["n_unique_scores"] == 2
    assert r["n_candidates"] == 3


def test_threshold_best_is_all_positive_when_top_set_has_tp():
    # scores [0.2,0.3,0.4], labels [1,0,0]: 全判正 TP=1 FP=2 F1=0.5 为唯一最优。
    # 注：单池内 Recall 平局 ⇔ TP 相同；F1 平局+TP 相同 ⇒ FP 相同 ⇒ 决策集合相同，
    # 故平台宽度/较低阈值 tie-break 在跨候选比较中不可达，仅作为冻结规则的确定性兜底保留。
    scores, labels = _pool([0.2, 0.3, 0.4], [1, 0, 0])
    r = T.select_threshold(scores, labels)
    assert r["kind"] == "all_positive"
    assert r["threshold"] == pytest.approx(0.1)
    assert r["confusion"] == {"tp": 1, "fp": 2, "fn": 0, "tn": 0}


def test_threshold_single_class_rejected():
    with pytest.raises(P.ProtocolError):
        T.select_threshold([0.1, 0.2], [0, 0])
    with pytest.raises(P.ProtocolError):
        T.select_threshold([0.1, 0.2], [1, 1])


def test_threshold_nonfinite_rejected():
    with pytest.raises(P.NonFiniteError):
        T.select_threshold([0.1, float("nan")], [0, 1])


def test_threshold_out_of_range_rejected():
    with pytest.raises(P.ProtocolError):
        T.select_threshold([0.1, 1.5], [0, 1])


# ---------------------------------------------------------------------------
# 整数指标与精确门槛
# ---------------------------------------------------------------------------


def test_confusion_int_and_derived():
    c = M.confusion_int([(1, 1), (1, 0), (0, 1), (0, 0), (1, 1)])
    assert c == {"tp": 2, "fp": 1, "fn": 1, "tn": 1}
    d = M.derived_counts(c)
    assert d["f1"] == pytest.approx(2 * 2 / (4 + 1 + 1))
    assert d["recall"] == pytest.approx(2 / 3)
    assert d["precision"] == pytest.approx(2 / 3)
    assert d["specificity"] == pytest.approx(0.5)


def test_confusion_rejects_bool_and_out_of_domain():
    with pytest.raises(P.ProtocolError):
        M.confusion_int([(True, 1)])
    with pytest.raises(P.ProtocolError):
        M.confusion_int([(2, 1)])


def test_gate_n3_anchor_fails_exact():
    c = {"tp": 818, "fp": 158, "fn": 46, "tn": 78}
    assert M.f1_ge_gate(c) is False
    assert M.compare_f1_int(c, c) == 0


def test_gate_constructed_pass_and_margin():
    c = {"tp": 830, "fp": 150, "fn": 34, "tn": 86}
    assert M.f1_ge_gate(c) is True
    m = M.gate_margin(c)
    assert m["margin_scaled"] > 0


def test_compare_f1_int_direction():
    c_big = {"tp": 830, "fp": 150, "fn": 34, "tn": 86}
    c_small = {"tp": 818, "fp": 158, "fn": 46, "tn": 78}
    assert M.compare_f1_int(c_big, c_small) == 1
    assert M.compare_f1_int(c_small, c_big) == -1


def test_compare_recall_int():
    c1 = {"tp": 800, "fp": 10, "fn": 64, "tn": 226}
    c2 = {"tp": 790, "fp": 10, "fn": 74, "tn": 226}
    assert M.compare_recall_int(c1, c2) == 1
    assert M.compare_recall_int(c2, c1) == -1
    assert M.compare_recall_int(c1, c1) == 0


@pytest.mark.skipif(not HAVE_SKLEARN, reason="sklearn 不可用")
def test_roc_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(20261002)
    for _trial in range(20):
        n = 120
        scores = np.round(rng.random(n), 2)  # 制造并列
        labels = rng.integers(0, 2, n)
        if labels.sum() in (0, n):
            continue
        mine = M.roc_auc(scores.tolist(), labels.tolist())
        ref = roc_auc_score(labels, scores)
        assert mine == pytest.approx(ref, abs=1e-12)


@pytest.mark.skipif(not HAVE_SKLEARN, reason="sklearn 不可用")
def test_average_precision_matches_sklearn_with_ties():
    rng = np.random.default_rng(20261003)
    for _trial in range(20):
        n = 100
        scores = np.round(rng.random(n), 2)
        labels = rng.integers(0, 2, n)
        if labels.sum() in (0, n):
            continue
        mine = M.average_precision(scores.tolist(), labels.tolist())
        ref = average_precision_score(labels, scores)
        assert mine == pytest.approx(ref, abs=1e-12)


def test_auc_none_on_single_class():
    assert M.roc_auc([0.1, 0.2], [1, 1]) is None
    assert M.average_precision([0.1, 0.2], [0, 0]) is None


# ---------------------------------------------------------------------------
# bootstrap
# ---------------------------------------------------------------------------


def test_bootstrap_multiplicity_and_all_negative_skip():
    families = ["A", "B"]
    rows_new = [
        {"source_family": "A", "true_label": 1, "pred": 1},
        {"source_family": "B", "true_label": 0, "pred": 0},
    ]
    rows_n3 = [
        {"source_family": "A", "true_label": 1, "pred": 0},
        {"source_family": "B", "true_label": 0, "pred": 0},
    ]
    out = M.source_bootstrap(rows_new, rows_n3, draws=200, seed=7, families=families)
    assert out["valid_draws"] + out["skipped_all_negative"] == 200
    assert out["seed"] == 7


def test_bootstrap_paired_same_draw_and_recall_denominator():
    # 每draw Recall 分母 = 重采样后 TP+FN，不保留原始864
    families = ["A"]
    rows_new = [{"source_family": "A", "true_label": 1, "pred": 1}]
    rows_n3 = [{"source_family": "A", "true_label": 1, "pred": 1}]
    out = M.source_bootstrap(rows_new, rows_n3, draws=50, seed=1, families=families)
    assert out["valid_draws"] == 50
    assert out["recall_new_mean"] == 1.0
    assert out["f1_diff_p2_5"] == 0.0 and out["f1_diff_p97_5"] == 0.0


def test_bootstrap_all_negative_skipped():
    families = ["Z"]
    rows = [{"source_family": "Z", "true_label": 0, "pred": 0}]
    out = M.source_bootstrap(rows, rows, draws=10, seed=3, families=families)
    assert out["valid_draws"] == 0
    assert out["skipped_all_negative"] == 10
    assert out["f1_diff_p2_5"] is None


# ---------------------------------------------------------------------------
# 任务图
# ---------------------------------------------------------------------------


def test_task_graph_contract():
    tg = S.verify_task_graph()
    assert tg["ok"], tg["problems"]
    assert tg["semantic"] == {"inner": 40, "outer": 10, "total": 50}
    assert tg["detector_total"] == 90
    assert tg["detector_by_arch"] == {"yolo11n": 45, "yolo11s": 45}
    assert tg["directed_inner_roles"] == 20
    assert tg["dij_tasks"] == 10
    assert tg["eo_tasks"] == 5


def test_dij_expected_counts():
    for t in S.dij_tasks():
        key = t["task_id"].replace("D", "")
        assert t["expected_train_images"] == P.EXPECTED_DIJ_TRAIN_COUNTS[key]


def test_member_member_counts_match_anchor():
    counts = {0: 8, 1: 82, 2: 486, 3: 187, 4: 337}
    assert S.member_member_counts(counts) == {}


def test_member_member_counts_detect_mismatch():
    counts = {0: 8, 1: 82, 2: 486, 3: 187, 4: 336}
    mism = S.member_member_counts(counts)
    # fold4 减少1张只影响成员含 fold4 的任务（E3: 913→914）；E4 不含 fold4 不受影响
    assert "E3" in mism and mism["E3"]["actual"] == 912
    assert "E4" not in mism


# ---------------------------------------------------------------------------
# 输入映射严格加载
# ---------------------------------------------------------------------------


def test_labels_loader_rejects_bool(tmp_path):
    p = tmp_path / "labels.json"
    p.write_text('{"a.jpg": true, "b.jpg": 0}', encoding="utf-8")
    with pytest.raises(P.ProtocolError):
        _load_labels_strict(p)


def test_labels_loader_rejects_non01(tmp_path):
    p = tmp_path / "labels.json"
    p.write_text('{"a.jpg": 2}', encoding="utf-8")
    with pytest.raises(P.ProtocolError):
        _load_labels_strict(p)


def test_labels_loader_rejects_duplicate_key(tmp_path):
    p = tmp_path / "labels.json"
    p.write_text('{"a.jpg": 1, "a.jpg": 0}', encoding="utf-8")
    with pytest.raises(P.ProtocolError):
        _load_labels_strict(p)


def test_source_csv_rejects_missing_column(tmp_path):
    p = tmp_path / "src.csv"
    p.write_text("file_name,label\na.jpg,1\n", encoding="utf-8")
    with pytest.raises(P.ProtocolError):
        _load_source_csv(p)


# ---------------------------------------------------------------------------
# 协议常量锚点
# ---------------------------------------------------------------------------


def test_prompts_frozen_verbatim():
    expected = [
        "a photo of visible flames from a fire.",
        "a photo of a small distant fire with visible flames.",
        "a photo of smoke or steam without visible flames.",
        "a photo of lamps or vehicle lights without visible flames.",
        "a photo of sunlight, glare, or overexposure without visible flames.",
        "a photo of red or orange objects without visible flames.",
        "a photo of clouds or fog without visible flames.",
        "a photo of warm-colored reflections without visible flames.",
    ]
    assert P.PROMPTS == expected
    assert len(P.PROMPTS) == 8


def test_gate_constant_exact():
    assert P.GATE["f1_min"] == 0.894130
    assert P.GATE["exact_check"] == "2TP*1000000 >= 894130*(2TP+FP+FN)"


def test_branch_priority_fixed():
    assert P.BRANCH_PRIORITY == ["YN", "YS", "S8", "S16"]


def test_protected_paths():
    with pytest.raises(P.ProtocolError):
        P.assert_path_allowed("data/blind/x.csv")
    with pytest.raises(P.ProtocolError):
        P.assert_path_allowed("C:/proj/private/keys.txt")
    with pytest.raises(P.ProtocolError):
        P.assert_path_allowed("repo/.git/config")
    P.assert_path_allowed("train/images/a.jpg")  # 允许路径不抛
