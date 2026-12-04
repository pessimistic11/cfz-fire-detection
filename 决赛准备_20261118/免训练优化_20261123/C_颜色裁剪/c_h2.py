"""H2 warm-colour crop reassessment: shared apply/metrics plus selection CLI.

Frozen rule (task book, C card items 3-4):
  final = H0 baseline label, except when the baseline is 0 and a candidate crop's
  max logit >= logit(t0) + kappa, which flips 0 -> 1.  Only 0 -> 1 is possible.

Selection uses the D (调参) split only.  The R (留出) split is evaluated
exclusively by the D agent after the configuration hash is frozen.
"""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

C_DIR = Path("F:/AI/决赛准备_20261118/免训练优化_20261123/C_颜色裁剪")
LABELS = (Path("F:/AI/离线火情规则研究_1200张_20261123/打榜策略对照_20261123")
          / "打榜研究合并标签_1200张_20261123.json")
T0 = 0.014730332884937525
LOGIT_T0 = math.log(T0) - math.log1p(-T0)
KAPPAS = (1.0, 2.0, 3.0, 4.0, None)  # None = 不补判
KAPPA_LABEL = {1.0: "1", 2.0: "2", 3.0: "3", 4.0: "4", None: "不补判"}

sys.path.insert(0, str(C_DIR))


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(
        encoding="utf-8").splitlines() if line.strip()]


def load_inputs():
    labels = {item["id"]: item for item in
              json.load(open(LABELS, encoding="utf-8"))["images"]}
    base = {item["id"]: item for item in
            read_jsonl(C_DIR / "C_共享基线分数_20261123.jsonl")}
    crops = {item["id"]: item for item in
             read_jsonl(C_DIR / "C_候选视图分数_打榜1200_20261123.jsonl")}
    if set(base) != set(labels):
        raise SystemExit("base score ids do not match the merged label manifest")
    return labels, base, crops


def apply_h2(base_record, crop_record, kappa):
    """Return (final_label, decision) under the frozen H2 rule."""
    if base_record["pred_label"] == 1:
        return 1, {"flipped": False, "reason": "baseline_fire"}
    if not crop_record or kappa is None:
        return 0, {"flipped": False, "reason": "no_candidate" if not crop_record
                   else "no_reassessment"}
    best = max(crop["logit"] for crop in crop_record["crops"])
    if best >= LOGIT_T0 + kappa:
        return 1, {"flipped": True, "reason": "crop_logit", "crop_max_logit": best,
                   "margin_over_logit_t0": best - LOGIT_T0}
    return 0, {"flipped": False, "reason": "crop_below_kappa", "crop_max_logit": best,
               "margin_over_logit_t0": best - LOGIT_T0}


def weighted_metrics(rows):
    """rows: iterable of (y_true, y_pred, weight) with binary entries only."""
    tp = fp = fn = tn = 0.0
    for truth, prediction, weight in rows:
        if truth == 1:
            if prediction == 1:
                tp += weight
            else:
                fn += weight
        else:
            if prediction == 1:
                fp += weight
            else:
                tn += weight
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "f1": f1,
            "recall": recall, "precision": precision}


def human_rows(records, predictions):
    rows_weighted, rows_plain = [], []
    for record in records:
        if record["label_source"] != "human" or record["fire_label"] not in (0, 1):
            continue
        ratio = record["human_sampling_weight_ratio"]
        if not ratio:
            continue
        weight = ratio[0] / ratio[1]
        truth = record["fire_label"]
        prediction = predictions[record["id"]]
        rows_weighted.append((truth, prediction, weight))
        rows_plain.append((truth, prediction, 1.0))
    return rows_weighted, rows_plain


def mixed_rows(records, predictions):
    return [(record["fire_label"], predictions[record["id"]], 1.0)
            for record in records if record["fire_label"] in (0, 1)]


def evaluate_split(split, kappa):
    labels, base, crops = load_inputs()
    records = [record for record in labels.values() if record["split"] == split]
    predictions, flips = {}, []
    for record in records:
        final, decision = apply_h2(base[record["id"]], crops.get(record["id"]), kappa)
        predictions[record["id"]] = final
        if decision["flipped"]:
            flips.append({
                "id": record["id"],
                "label_source": record["label_source"],
                "fire_label": record["fire_label"],
                "small_fire_label": record["small_fire_label"],
                "crop_max_logit": decision["crop_max_logit"],
                "margin_over_logit_t0": decision["margin_over_logit_t0"],
            })
    weighted, plain = human_rows(records, predictions)
    human_weighted = weighted_metrics(weighted)
    human_plain = weighted_metrics(plain)
    mixed = weighted_metrics(mixed_rows(records, predictions))
    small = [record for record in records if record["small_fire_label"] == 1]
    small_hits = sum(1 for record in small if predictions[record["id"]] == 1)
    ai_only = [record for record in records if record["label_source"] == "ai_only"]
    ai_flipped = [record for record in ai_only if predictions[record["id"]] !=
                  base[record["id"]]["pred_label"]]
    baseline_labels = {record["id"]: base[record["id"]]["pred_label"]
                       for record in records}
    baseline = {
        "human_weighted": weighted_metrics([
            (record["fire_label"], baseline_labels[record["id"]],
             record["human_sampling_weight_ratio"][0] / record["human_sampling_weight_ratio"][1])
            for record in records if record["label_source"] == "human"
            and record["fire_label"] in (0, 1) and record["human_sampling_weight_ratio"]]),
        "human_plain": weighted_metrics([
            (record["fire_label"], baseline_labels[record["id"]], 1.0)
            for record in records if record["label_source"] == "human"
            and record["fire_label"] in (0, 1) and record["human_sampling_weight_ratio"]]),
        "mixed": weighted_metrics([
            (record["fire_label"], baseline_labels[record["id"]], 1.0)
            for record in records if record["fire_label"] in (0, 1)]),
        "small_fire_hits": sum(1 for record in small
                               if baseline_labels[record["id"]] == 1),
    }
    only_zero_to_one = all(
        not (base[record["id"]]["pred_label"] == 1 and predictions[record["id"]] == 0)
        for record in records)
    assert only_zero_to_one, "H2 must only allow 0 -> 1"
    return {
        "split": split,
        "kappa": KAPPA_LABEL[kappa],
        "images": len(records),
        "binary_images": len(mixed_rows(records, predictions)),
        "human_binary_images": len(weighted),
        "human_weighted": human_weighted,
        "human_plain": human_plain,
        "mixed": mixed,
        "baseline": baseline,
        "delta_human_weighted_f1": human_weighted["f1"] - baseline["human_weighted"]["f1"],
        "delta_human_plain_f1": human_plain["f1"] - baseline["human_plain"]["f1"],
        "delta_mixed_f1": mixed["f1"] - baseline["mixed"]["f1"],
        "human_recall_drop_points": 100 * (baseline["human_weighted"]["recall"]
                                           - human_weighted["recall"]),
        "flips": flips,
        "flip_count": len(flips),
        "flip_by_source": {source: sum(1 for flip in flips
                                       if flip["label_source"] == source)
                           for source in ("human", "ai_only")},
        "ai_only_flips": [{"id": record["id"], "fire_label": record["fire_label"]}
                          for record in ai_flipped],
        "small_fire": {"total": len(small), "hits": small_hits,
                       "baseline_hits": baseline["small_fire_hits"]},
    }


def selection_key(metrics):
    """Task-book ordering: human-weighted F1, human recall, mixed F1, then the
    C-card tie-breaks: fewer false positives, then the stricter kappa."""
    kappa = None if metrics["kappa"] == "不补判" else float(metrics["kappa"])
    strictness = 0.0 if kappa is None else kappa
    return (round(metrics["human_weighted"]["f1"], 12),
            round(metrics["human_weighted"]["recall"], 12),
            round(metrics["mixed"]["f1"], 12),
            -round(metrics["human_weighted"]["fp"], 12),
            strictness)


def diagnostics(split):
    """Per-image evidence for missed human fires and the false-positive drivers."""
    labels, base, crops = load_inputs()
    records = [record for record in labels.values() if record["split"] == split]
    missed = []
    for record in records:
        if record["label_source"] != "human" or record["fire_label"] != 1:
            continue
        if base[record["id"]]["pred_label"] == 1:
            continue
        crop_record = crops.get(record["id"])
        missed.append({
            "id": record["id"],
            "small_fire_label": record["small_fire_label"],
            "base_max_logit": base[record["id"]]["max_logit"],
            "crop_max_logit": (max(crop["logit"] for crop in crop_record["crops"])
                               if crop_record else None),
            "candidate_count": len(crop_record["crops"]) if crop_record else 0,
        })
    groups = {"human_nofire": [], "ai_only": []}
    for record in records:
        crop_record = crops.get(record["id"])
        if not crop_record:
            continue
        best = max(crop["logit"] for crop in crop_record["crops"])
        if record["label_source"] == "ai_only":
            groups["ai_only"].append(best)
        elif record["fire_label"] == 0:
            groups["human_nofire"].append(best)
    distribution = {}
    for key, values in groups.items():
        ordered = sorted(values)
        distribution[key] = {
            "n": len(ordered),
            "median": median_value(ordered),
            "p90": ordered[int(round(0.9 * (len(ordered) - 1)))] if ordered else None,
            "max": ordered[-1] if ordered else None,
            "at_or_above_kappa_1": sum(1 for value in ordered
                                       if value >= LOGIT_T0 + 1.0),
        }
    return missed, distribution


def median_value(ordered):
    if not ordered:
        return None
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def render_markdown(frozen):
    results = [frozen["d_group"][KAPPA_LABEL[kappa]] for kappa in KAPPAS]
    picked = frozen["kappa_label"]
    lines = [
        "# C H2 暖色裁剪复判对照（打榜 D 组，研究 1,200 张中的调参 800 张）",
        "",
        "口径：同权重、同 21 视图、同 BF16 前向、同生产阈值 "
        f"`t0 = {T0}`。H2 只在基线判 0 时，用冻结暖色候选裁剪的真实前向把 "
        f"`0→1`，判据 `max crop logit ≥ logit(t0) + κ`，`logit(t0) = {LOGIT_T0:.15f}`。"
        "参数只在 D 组选择；**R 组标签与分数未参与本表**。",
        "",
        "人工主指标按 `human_sampling_weight_ratio` 加权，仅取人工二元标签；"
        "混合指标对全部二元标签等权；5 张火情不确定图排除于二元指标。",
        "",
        "## κ 网格（D 组）",
        "",
        "| κ | 人工加权 F1 | 人工加权召回 | 人工加权精确率 | 加权 TP/FP/FN | 混合 F1 | 翻转数 | 人工确认小火命中 |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for item in results:
        human = item["human_weighted"]
        lines.append(
            f"| {item['kappa']} | {human['f1']:.6f} | {human['recall']:.6f} | "
            f"{human['precision']:.6f} | {human['tp']:.2f}/{human['fp']:.2f}/"
            f"{human['fn']:.2f} | {item['mixed']['f1']:.6f} | {item['flip_count']} | "
            f"{item['small_fire']['hits']}/{item['small_fire']['total']} |")
    baseline = results[-1]["baseline"]
    lines += [
        "",
        "H0 基线（不补判）：人工加权 F1 "
        f"{baseline['human_weighted']['f1']:.6f}，人工未加权 F1 "
        f"{baseline['human_plain']['f1']:.6f}，混合 F1 {baseline['mixed']['f1']:.6f}，"
        f"人工确认小火命中 {baseline['small_fire_hits']}/{results[-1]['small_fire']['total']}。",
        "",
        f"## 选定：κ = {picked}",
        "",
        f"- 选择顺序：{frozen['selection_ordering']}。",
        f"- D 组人工加权 F1 是否严格优于 H0：**{'是' if frozen['d_group_improved_over_h0'] else '否'}**。",
        "",
    ]
    selected = frozen["d_group"][picked]
    if selected["flips"]:
        lines += ["### 逐图翻转（D 组）", "",
                  "| id | 来源 | 火情标签 | 小火标签 | 裁剪最大 logit | 超 logit(t0) |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"]
        for flip in selected["flips"]:
            lines.append(
                f"| {flip['id']} | {flip['label_source']} | {flip['fire_label']} | "
                f"{flip['small_fire_label']} | {flip['crop_max_logit']:.4f} | "
                f"{flip['margin_over_logit_t0']:.4f} |")
    else:
        lines.append("该 κ 下 D 组没有发生任何 0→1 翻转。")
    ai_flips = selected["ai_only_flips"]
    lines += ["", f"仅 AI 标注图的新判火（单列为潜在新分歧）：{len(ai_flips)} 张"
              + ("：" + "、".join(item["id"] for item in ai_flips) if ai_flips else "。"), ""]
    missed, distribution = diagnostics("调参")
    lines += ["", "## 关键逐图证据（D 组）", ""]
    if missed:
        lines += ["基线判 0 的人工有火图，是本候选全部的救回机会：", "",
                  "| id | 小火标签 | 基线 max logit | 裁剪最大 logit | 候选数 | κ=1 门槛 | 能否救回 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
        for item in missed:
            best = item["crop_max_logit"]
            can = best is not None and best >= LOGIT_T0 + 1.0
            lines.append(
                f"| {item['id']} | {item['small_fire_label']} | "
                f"{item['base_max_logit']:.4f} | "
                f"{'—' if best is None else format(best, '.4f')} | "
                f"{item['candidate_count']} | {LOGIT_T0 + 1.0:.4f} | "
                f"{'是' if can else '否'} |")
    else:
        lines.append("D 组没有基线漏掉的人工有火图。")
    lines += ["", "基线判 0 且有候选裁剪的图，最大裁剪 logit 分布（误报来源）：", "",
              "| 分组 | 图数 | 中位 | p90 | 最大 | 达到 κ=1 门槛 |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for key, label in (("human_nofire", "人工无火"), ("ai_only", "仅 AI 标注")):
        record = distribution[key]
        if record["n"] == 0:
            lines.append(f"| {label} | 0 | — | — | — | 0 |")
            continue
        lines.append(
            f"| {label} | {record['n']} | {record['median']:.3f} | {record['p90']:.3f} | "
            f"{record['max']:.3f} | {record['at_or_above_kappa_1']} |")
    lines += [
        "",
        "## 冻结哈希",
        "",
        "| 项 | SHA-256 |", "| --- | --- |",
    ]
    for name, value in frozen["hashes"].items():
        lines.append(f"| {name} | `{value}` |")
    if frozen["d_group_improved_over_h0"]:
        lines += [
            "",
            "## 结论：D 组达标，配置冻结",
            "",
            "留出 R 组评价由技术 D 在冻结后执行：`python -I c_h2.py holdout`。",
            "该命令先校验上表哈希，再只读 R 组，输出 `C_H2_留出评价_20261123.json`。",
            "",
        ]
    else:
        lines += [
            "",
            "## 结论：H2 不入围，保留 H0",
            "",
            "- 全部 κ 的 D 组人工加权 F1 都低于 H0，未达到「D 组人工主指标严格优于 H0」的门槛，"
            "该候选不入围，不进入留出评价，也不进入正式包。",
            "- 翻转只增加误报：被基线漏掉的人工有火图，其裁剪最大 logit 低于 κ=1 门槛，救不回来；"
            "而人工无火与仅 AI 标注的图上，暖色区域（灯光、皮肤、反光）的裁剪 logit 可到 +6 附近。",
            "- 留出 R 组标签未读、未评价；H0 已验收技术包保持不变。",
            "",
        ]
    (C_DIR / "C_复判对照_20261123.md").write_text("\n".join(lines) + "\n",
                                                  encoding="utf-8")


def select():
    labels, _, _ = load_inputs()
    d_records = [record for record in labels.values() if record["split"] == "调参"]
    if len(d_records) != 800:
        raise SystemExit(f"D split must be 800 images, got {len(d_records)}")
    results = [evaluate_split("调参", kappa) for kappa in KAPPAS]
    best = max(results, key=selection_key)
    baseline = results[-1]["baseline"]
    improved = (best["human_weighted"]["f1"] > baseline["human_weighted"]["f1"])
    frozen = {
        "candidate": "H2_warm_crop_reassessment",
        "frozen_utc": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc).isoformat(),
        "t0": T0,
        "logit_t0": LOGIT_T0,
        "kappa": None if best["kappa"] == "不补判" else float(best["kappa"]),
        "kappa_label": best["kappa"],
        "rule": "baseline 0 -> 1 iff max(candidate crop logit) >= logit(t0) + kappa; "
                "otherwise the H0 baseline label is kept",
        "crop_geometry": "C_H2_geometry_20261123 (see c_warm_crop.GEOMETRY)",
        "selection_ordering": "human_weighted_F1, human_weighted_recall, mixed_F1, "
                              "-human_weighted_FP, stricter kappa",
        "selection_split": "调参 (D, 800 images) only",
        "d_group_improved_over_h0": improved,
        "hashes": {
            "c_warm_crop_sha256": sha256_file(C_DIR / "c_warm_crop.py"),
            "c_h2_sha256": sha256_file(Path(__file__)),
            "base_scores_sha256": sha256_file(C_DIR / "C_共享基线分数_20261123.jsonl"),
            "crop_scores_sha256": sha256_file(
                C_DIR / "C_候选视图分数_打榜1200_20261123.jsonl"),
            "candidate_geometry_sha256": sha256_file(
                C_DIR / "C_候选裁剪_打榜1200_20261123.jsonl"),
            "labels_manifest_sha256": sha256_file(LABELS),
        },
        "d_group": {item["kappa"]: item for item in results},
    }
    if not improved:
        frozen["note"] = ("No kappa beats H0 on the D human-weighted F1; the H2 candidate "
                          "does not qualify for the hold-out stage.")
    (C_DIR / "C_H2_冻结配置_20261123.json").write_text(
        json.dumps(frozen, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    render_markdown(frozen)
    print(json.dumps({key: value for key, value in frozen.items()
                      if key != "d_group"}, ensure_ascii=False, indent=1))
    for item in results:
        print(f"kappa={item['kappa']:>4} human_w F1={item['human_weighted']['f1']:.6f} "
              f"recall={item['human_weighted']['recall']:.6f} "
              f"fp={item['human_weighted']['fp']:.3f} "
              f"mixed F1={item['mixed']['f1']:.6f} flips={item['flip_count']} "
              f"small {item['small_fire']['hits']}/{item['small_fire']['total']}")


def holdout():
    frozen = json.load(open(C_DIR / "C_H2_冻结配置_20261123.json", encoding="utf-8"))
    if not frozen.get("d_group_improved_over_h0"):
        raise SystemExit("frozen config does not beat H0 on D; hold-out is not allowed")
    for name, expected in frozen["hashes"].items():
        path = {
            "c_warm_crop_sha256": C_DIR / "c_warm_crop.py",
            "c_h2_sha256": Path(__file__),
            "base_scores_sha256": C_DIR / "C_共享基线分数_20261123.jsonl",
            "crop_scores_sha256": C_DIR / "C_候选视图分数_打榜1200_20261123.jsonl",
            "candidate_geometry_sha256": C_DIR / "C_候选裁剪_打榜1200_20261123.jsonl",
            "labels_manifest_sha256": LABELS,
        }[name]
        if sha256_file(path) != expected:
            raise SystemExit(f"hash mismatch for {name}; configuration is not frozen")
    kappa = frozen["kappa"]
    result = evaluate_split("留出", kappa)
    result["frozen_config"] = {key: frozen[key] for key in
                               ("kappa", "kappa_label", "t0", "logit_t0", "hashes")}
    (C_DIR / "C_H2_留出评价_20261123.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in
                      ("kappa", "images", "human_weighted", "human_plain", "mixed",
                       "baseline", "delta_human_weighted_f1", "delta_human_plain_f1",
                       "delta_mixed_f1", "human_recall_drop_points", "flip_count",
                       "flip_by_source", "small_fire")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["select", "holdout"])
    parsed = parser.parse_args()
    if parsed.command == "select":
        select()
    else:
        holdout()
