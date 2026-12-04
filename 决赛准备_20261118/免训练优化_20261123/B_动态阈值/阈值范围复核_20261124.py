"""Development-only threshold range and five-fold sensitivity check."""
import argparse
import csv
import hashlib
import io
import json
import runpy
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parent
A = ROOT.parent / "A_证据恢复" / "out"
IMAGE_ROOT = Path("F:/AI/离线火情规则研究_1200张_20261123")
RED_RULE = Path("F:/AI/比赛项目归档_20261017/01_最终模型与复现_20261017/code/red_pixel_veto_20261017/run.py")
T0 = 0.014730332884937525
FAMILIES = ("fixed", "by_color", "red_veto")
BOARD_KEYS = ("human_tp", "human_fp", "weighted_tp", "weighted_fp", "mixed_fp", "small_hits")
COLOR_DELTAS = (0.0, 0.25, 0.5, 0.75, 1.0)
FULL_COLOR_SUPPORT = 0.0001


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_data():
    paths = {
        "d_labels": A / "A_共享输入_D组标签_20261123.json",
        "scores": A / "A_共享输入_全量基础分数_20261123.csv",
        "color": ROOT / "B_打榜原图色度_20261123.jsonl",
        "red_rule": RED_RULE,
    }
    raw = {k: p.read_bytes() for k, p in paths.items()}
    labels = json.loads(raw["d_labels"])["records"]
    ids = [r["id"] for r in labels]
    if len(ids) != 800 or len(set(ids)) != 800 or any(not sid.startswith("D") for sid in ids):
        raise ValueError("Expected exactly 800 development members")
    scores = {r["id"]: r for r in csv.DictReader(io.StringIO(raw["scores"].decode("utf-8-sig")))
              if r["id"].startswith("D")}
    features = {}
    for line in raw["color"].splitlines():
        row = json.loads(line)
        if row["id"].startswith("D"):
            features[row["id"]] = row
    if set(scores) != set(ids) or set(features) != set(ids):
        raise ValueError("Scores, color features and labels differ")
    red_count = runpy.run_path(str(RED_RULE))["red_pixels_rgb"]
    data = defaultdict(list)
    for row in labels:
        sid = row["id"]
        score, feature = scores[sid], features[sid]
        oriented_path = IMAGE_ROOT / feature["path"]
        contents = oriented_path.read_bytes()
        if not (sha(contents) == row["sha256"] == score["sha256"] == feature["image_sha256"]):
            raise ValueError(f"Identity mismatch for {sid}")
        with Image.open(io.BytesIO(contents)) as original:
            rgb = ImageOps.exif_transpose(original).convert("RGB")
            red_fraction = red_count(rgb) / (rgb.width * rgb.height)
        label = row["fire_label"]
        human = row["label_source"] == "human"
        weight = row["human_sampling_weight_ratio"]
        weight = weight[0] / weight[1] if weight is not None else 0
        data["id"].append(sid)
        data["score"].append(float(score["score"]))
        data["color"].append(feature["clearly_colorful"])
        data["red"].append(red_fraction > 0)
        data["red_fraction"].append(red_fraction)
        data["human_pos"].append(int(human and label == 1))
        data["human_neg"].append(int(human and label == 0))
        data["ai_neg"].append(int(not human and label == 0))
        data["weight"].append(weight)
        data["small"].append(int(human and label == 1 and row["small_fire_label"] == 1))
    data = {key: np.asarray(value) for key, value in data.items()}
    if not np.isfinite(data["score"]).all() or (data["score"] < 0).any() or (data["score"] > 1).any():
        raise ValueError("Invalid scores")
    return data, {key: sha(value) for key, value in raw.items()}


def f1(tp, fp, positives):
    return np.divide(2 * tp, tp + fp + positives,
                     out=np.zeros_like(np.asarray(tp, dtype=float)), where=(tp + fp + positives) > 0)


def board(d, members):
    hp, hn, w = d["human_pos"][members], d["human_neg"][members], d["weight"][members]
    return np.stack((hp, hn, hp * w, hn * w, hn + d["ai_neg"][members], d["small"][members]), axis=1)


def grid(scores):
    values = np.unique(scores)
    return np.unique(np.r_[0, values[1:] / 2 + values[:-1] / 2, 1, T0])


def curve(d, members, thresholds, mask=None):
    predicted = d["score"][members] >= thresholds[:, None]
    if mask is not None:
        predicted &= mask[members]
    return predicted @ board(d, members)


def totals(d, members):
    data = board(d, members)
    return data[:, 0].sum(), data[:, 2].sum()


def pick(d, members, family, keep_recall, recall_reference=None):
    thresholds = grid(d["score"][members])
    human_total, weighted_total = totals(d, members)
    if family == "by_color":
        low, high = (members[d["color"][members] == color] for color in (False, True))
        low_table = curve(d, low, thresholds)
        high_table = curve(d, high, thresholds)
        table = (low_table[:, None, :] + high_table[None, :, :]).reshape(-1, len(BOARD_KEYS))
        index = np.flatnonzero((thresholds[None, :] >= thresholds[:, None]).ravel())
        t_other = np.repeat(thresholds, len(thresholds))
        t_color = np.tile(thresholds, len(thresholds))
    else:
        table = curve(d, members, thresholds, d["red"] if family == "red_veto" else None)
        t_other = t_color = thresholds
        index = np.arange(len(table))
    if keep_recall:
        reference = d if recall_reference is None else recall_reference
        base_tp = curve(reference, members, np.array([T0]))[0, 0]
        index = index[table[index, 0] >= base_tp - 0.01 * human_total - 1e-8]
    if not len(index):
        return None
    tp, _, w_tp, w_fp, mixed_fp, small = table[index].T
    best_pos = np.lexsort((t_color[index], t_other[index], -np.round(f1(tp, mixed_fp, human_total), 12),
                           -small, -tp, -np.round(f1(w_tp, w_fp, weighted_total), 12)))[0]
    best = index[best_pos]
    return [float(t_other[best]), float(t_color[best])]


def predict(d, family, threshold):
    if threshold is None:
        return None
    pred = d["score"] >= np.where(d["color"], threshold[1], threshold[0])
    return pred & d["red"] if family == "red_veto" else pred


def metrics(d, members, pred):
    human_total, weighted_total = totals(d, members)
    tp, fp, w_tp, w_fp, mixed_fp, small = pred[members] @ board(d, members)
    return {
        "human_tp": int(tp), "human_fp": int(fp), "human_fn": int(human_total - tp),
        "human_recall": float(tp / human_total), "human_f1": float(f1(tp, fp, human_total)),
        "human_weighted_f1": float(f1(w_tp, w_fp, weighted_total)),
        "mixed_f1": float(f1(tp, mixed_fp, human_total)), "small_hits": int(small),
        "small_total": int(d["small"][members].sum()),
    }


def split_folds(d):
    groups = defaultdict(list)
    for i in range(len(d["id"])):
        groups[tuple(d[k][i] for k in ("color", "human_pos", "human_neg", "small", "ai_neg"))].append(i)
    folds = np.zeros(len(d["id"]), dtype=int)
    offset = 0
    for group in groups.values():
        ordered = sorted(group, key=lambda i: sha(("20261124/" + d["id"][i]).encode()))
        for index, member in enumerate(ordered):
            folds[member] = (index + offset) % 5
        offset += len(group)
    return folds


def summarize(d, family, keep_recall, members, folds):
    threshold = pick(d, members, family, keep_recall)
    result = {"thresholds_other_color": threshold}
    if threshold is not None:
        result["d_fit"] = metrics(d, members, predict(d, family, threshold))
    out = np.zeros(len(members), dtype=bool)
    used = []
    for fold in range(5):
        chosen = pick(d, members[folds != fold], family, keep_recall)
        used.append(chosen)
        if chosen is not None:
            holdout = members[folds == fold]
            out[holdout] = predict(d, family, chosen)[holdout]
    result["fold_thresholds"] = used
    if all(chosen is not None for chosen in used):
        result["d_cross_validation"] = metrics(d, members, out)
    return result


def calibrated_data(d, delta):
    strength = np.minimum(d["red_fraction"] / FULL_COLOR_SUPPORT, 1.0)
    penalty = delta * d["color"] * (1.0 - strength)
    score = d["score"]
    adjusted = score / (score + (1.0 - score) * np.exp(penalty))
    return {**d, "score": adjusted}


def pick_calibration(d, members, keep_recall):
    choices = []
    for delta in COLOR_DELTAS:
        adjusted = calibrated_data(d, delta)
        limits = pick(adjusted, members, "fixed", keep_recall, recall_reference=d)
        if limits is None:
            continue
        result = metrics(d, members, predict(adjusted, "fixed", limits))
        rank = (round(result["human_weighted_f1"], 12), result["human_tp"], result["small_hits"],
                round(result["mixed_f1"], 12), -delta)
        choices.append((rank, {"threshold": limits[0], "delta": delta}, result))
    _, config, result = max(choices, key=lambda candidate: candidate[0])
    return config, result


def summarize_calibration(d, members, folds, keep_recall):
    config, fit = pick_calibration(d, members, keep_recall)
    out = np.zeros(len(members), dtype=bool)
    used = []
    for fold in range(5):
        chosen, _ = pick_calibration(d, members[folds != fold], keep_recall)
        used.append(chosen)
        held = members[folds == fold]
        adjusted = calibrated_data(d, chosen["delta"])
        out[held] = adjusted["score"][held] >= chosen["threshold"]
    return {
        "config": config, "d_fit": fit, "fold_configs": used,
        "d_cross_validation": metrics(d, members, out),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    d, hashes = load_data()
    members, folds = np.arange(len(d["id"])), split_folds(d)
    result = {
        "scope": "D only; five-fold stratified sensitivity check, camera groups unknown; retrospective",
        "inputs_sha256": hashes,
        "comparison": {
            name: metrics(d, members, predict(d, family, [t, t]))
            for name, family, t in (("H0", "fixed", T0), ("T055", "fixed", .55), ("T055_RED", "red_veto", .55))
        },
        "search": {
            family: {name: summarize(d, family, constraint, members, folds)
                     for name, constraint in (("best_f1", False), ("keep_recall", True))}
            for family in FAMILIES
        },
        "bounded_color_calibration": {
            "support_fraction": FULL_COLOR_SUPPORT, "delta_grid": COLOR_DELTAS,
            **{name: summarize_calibration(d, members, folds, constraint)
               for name, constraint in (("best_f1", False), ("keep_recall", True))},
        },
    }
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
