"""B: 局部复查评估。规则与运行已冻结，此处才合并火情标签。

比较：纯 0.55 / 最高版 / 只查光源 / B 的局部复查。
"""
import argparse
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
B_ROOT = HERE.parent

BASELINE = {
    "historical_D": B_ROOT / "02_基准重现" / "B_基准重现_historical_D_20261124.jsonl",
    "independent_49": B_ROOT / "02_基准重现" / "B_基准重现_independent_49_20261124.jsonl",
}
RESULT = {
    "historical_D": B_ROOT / "04_结果" / "D" / "B_局部配对结果_20261124.jsonl",
    "independent_49": B_ROOT / "04_结果" / "独立49" / "B_局部配对结果_20261124.jsonl",
}
LIGHT_ONLY_RESULT = pathlib.Path(
    "F:/AI/决赛准备_20261118/光源定位复判实施_20261124/D/只查光源实测_20261124_尝试2/"
    "只查光源结果_20261124.json")


def load_jsonl(path):
    rows = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            rows[record["image_id"]] = record
    return rows


def metrics(pairs):
    """pairs: [(truth, weight_ratio, prediction, small)]。返回含加权 F1。"""
    tp = sum(1 for truth, _w, pred, _s in pairs if truth == 1 and pred == 1)
    fn = sum(1 for truth, _w, pred, _s in pairs if truth == 1 and pred == 0)
    fp = sum(1 for truth, _w, pred, _s in pairs if truth == 0 and pred == 1)
    tn = sum(1 for truth, _w, pred, _s in pairs if truth == 0 and pred == 0)
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    # 人工抽样权重口径：每张图权重 = weight[0] / weight[1]，真火与无火同一口径。
    # 已用冻结结果反推校验：visual 的 tp52.0 / fp66.227 / fn5.0 / tn671.77。
    def weight_of(w0, w1):
        return w0 / w1

    weighted_tp = sum(weight_of(*w) for truth, w, pred, _s in pairs if truth == 1 and pred == 1)
    weighted_fn = sum(weight_of(*w) for truth, w, pred, _s in pairs if truth == 1 and pred == 0)
    weighted_fp = sum(weight_of(*w) for truth, w, pred, _s in pairs if truth == 0 and pred == 1)
    weighted_tn = sum(weight_of(*w) for truth, w, pred, _s in pairs if truth == 0 and pred == 0)
    weighted_f1 = (2 * weighted_tp / (2 * weighted_tp + weighted_fp + weighted_fn)
                   if (2 * weighted_tp + weighted_fp + weighted_fn) else 0.0)
    small_hits = sum(1 for truth, _w, pred, small in pairs if truth == 1 and pred == 1 and small in (1,))
    small_total = sum(1 for truth, _w, pred, small in pairs if truth == 1 and small in (1,))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "f1": round(f1, 6),
            "weighted_f1": round(weighted_f1, 6),
            "small_hits": small_hits, "small_total": small_total}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", required=True, choices=sorted(BASELINE))
    args = parser.parse_args()
    group = args.group

    baseline = load_jsonl(BASELINE[group])
    result = load_jsonl(RESULT[group])
    frozen = json.loads(LIGHT_ONLY_RESULT.read_text(encoding="utf-8"))["groups"][group]
    frozen_rows = frozen["rows"]

    pairs_visual, pairs_hsv, pairs_light, pairs_local = [], [], [], []
    flips = []
    for image_id, row in sorted(baseline.items()):
        truth = row["truth"]
        weight = tuple(row["weight"])
        small = row["small"]
        light_pred = row["light_only_reproduced"]
        local = result.get(image_id)
        local_pred = local["candidate_prediction"] if local else light_pred
        pairs_visual.append((truth, weight, row["baseline_visual"], small))
        pairs_hsv.append((truth, weight, frozen_rows[image_id]["hsv"], small))
        pairs_light.append((truth, weight, light_pred, small))
        pairs_local.append((truth, weight, local_pred, small))
        if local is not None and local_pred != light_pred:
            flips.append({
                "image_id": image_id,
                "truth": truth,
                "small": small,
                "stage_status": local["stage_status"],
                "reason": local["reason"],
                "max_local_p": local["max_local_p"],
                "triggering_side": max(local["crops_kept"], key=lambda c: c["p_local"])["side"]
                if local["crops_kept"] else None,
                "triggering_box": max(local["crops_kept"], key=lambda c: c["p_local"])["box"]
                if local["crops_kept"] else None,
                "rect": local["matched_component_rect"],
                "rect_workspace_area_ratio": local["rect_workspace_area_ratio"],
            })

    resc_tp = sum(1 for item in flips if item["truth"] == 1)
    resc_fp = sum(1 for item in flips if item["truth"] == 0)
    kept_tp = sum(1 for row in result.values()
                  if row["stage_status"] != "rescued_by_local" and baseline[row["image_id"]]["truth"] == 1)
    insufficient = [row["image_id"] for row in result.values()
                    if row["stage_status"] == "local_insufficient"]

    report = {
        "script": pathlib.Path(__file__).name,
        "group": group,
        "members": len(baseline),
        "start_set": len(result),
        "metrics": {
            "visual_0.55": metrics(pairs_visual),
            "hsv_best": metrics(pairs_hsv),
            "light_only": metrics(pairs_light),
            "local_recheck": metrics(pairs_local),
        },
        "rescue": {
            "true_fire_rescued": resc_tp,
            "false_alarm_readded": resc_fp,
            "true_fire_still_retracted": kept_tp,
            "local_insufficient": len(insufficient),
            "local_insufficient_ids": insufficient,
        },
        "flips": flips,
    }
    out_dir = RESULT[group].parent
    (out_dir / f"B_局部评估_{group}_20261124.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("group", "members", "start_set", "rescue")},
                     ensure_ascii=False, indent=2))
    print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
