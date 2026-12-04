"""Independent, two-stage review of the fixed D/R experiment. Writes only beside this script."""
import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
B = HERE.parent / "B_动态阈值"
C = HERE.parent / "C_颜色裁剪"
A = HERE.parent / "A_证据恢复"
STUDY = HERE.parents[2] / "离线火情规则研究_1200张_20261123"
MERGED = STUDY / "打榜策略对照_20261123/打榜研究合并标签_1200张_20261123.json"
SOURCE = STUDY / "标注样本清单_1200张_20261123.json"
FREEZE = HERE / "D_候选冻结与调参复算_20261123.json"
PAIRS = HERE / "D_未揭盲逐图判定_20261123.jsonl"
SUMMARY = HERE / "D_R组复核_20261123.json"
R_ROWS = HERE / "D_R组逐图配对_20261123.jsonl"
FLIPS = HERE / "D_R组翻转_20261123.jsonl"
T0 = 0.014730332884937525
GRID = (0, .25, .5, .75, 1)
SCHEMES = ("H0", "H1", "BU")
B_FREEZE_SHA = "e5612daa4c414661a39d2673dd6dee64b3e3ff7eb9bae13f6b016020f2717d14"


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]


def index(records, count):
    result = {row["id"]: row for row in records}
    check(len(result) == len(records) == count, f"Missing or duplicate IDs, expected {count}")
    return result


def write(path, value, *, jsonl=False):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        if jsonl:
            for row in value:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        else:
            json.dump(value, out, indent=2, ensure_ascii=False)
            out.write("\n")


def shifted(delta):
    if delta == 0:
        return T0
    odds_multiplier = math.exp(delta)
    return T0 * odds_multiplier / (1 - T0 + T0 * odds_multiplier)


def sigmoid(logit):
    return 1 / (1 + math.exp(-logit))


def prediction(row, scheme, threshold):
    use_raised = scheme == "BU" or (scheme == "H1" and row["clearly_colorful"])
    return int(row["score"] >= (threshold if use_raised else T0))


def joined(label, score):
    check((label["id"], label["path"], label["sha256"]) ==
          (score["id"], score["path"], score["sha256"]), f"Label identity mismatch {score['id']}")
    return {**score, **{field: label[field] for field in
                       ("fire_label", "small_fire_label", "label_source", "human_sampling_weight_ratio")}}


def distribution(data, split):
    counts = Counter((row["label_source"], row["fire_label"]) for row in data)
    expected = (57, 227, 5, 511, 27, 66, [577, 66]) if split == "D" else (29, 77, 5, 289, 13, 34, [323, 34])
    positives, negatives, uncertain, ai_only, small_fire, weighted_n, ratio = expected
    check(counts == {("human", 1): positives, ("human", 0): negatives,
                     ("human", "uncertain"): uncertain, ("ai_only", 0): ai_only}, (split, counts))
    check(sum(row["fire_label"] == 1 and row["small_fire_label"] == 1 for row in data) == small_fire, split)
    check(sum(row["human_sampling_weight_ratio"] == ratio for row in data) == weighted_n, split)
    check(all(row["human_sampling_weight_ratio"] in ([1, 1], ratio) for row in data
              if row["label_source"] == "human" and row["fire_label"] in (0, 1)), "Unexpected human sampling weight")
    return {f"{source}:{label}": n for (source, label), n in sorted(counts.items(), key=str)}


def confusion(data, preds, human, weighted):
    cells = {(1, 1): Fraction(0), (0, 1): Fraction(0),
             (1, 0): Fraction(0), (0, 0): Fraction(0)}
    n = 0
    for row, pred in zip(data, preds, strict=True):
        label = row["fire_label"]
        if type(label) is not int or (human and row["label_source"] != "human"):
            continue
        weight = Fraction(*row["human_sampling_weight_ratio"]) if weighted else 1
        cells[(label, pred)] += weight
        n += 1
    tp, fp, fn, tn = cells.values()
    return {
        "n": n, "exact": {name: str(v) for name, v in zip(("tp", "fp", "fn", "tn"), cells.values())},
        "tp": float(tp), "fp": float(fp), "fn": float(fn), "tn": float(tn),
        "f1": float(2 * tp / (2 * tp + fp + fn)),
        "precision": float(tp / (tp + fp)), "recall": float(tp / (tp + fn)),
    }


def counts_for(data, preds):
    small = [p for r, p in zip(data, preds, strict=True) if r["label_source"] == "human"
             and r["fire_label"] == 1 and r["small_fire_label"] == 1]
    ai = [p for r, p in zip(data, preds, strict=True) if r["label_source"] == "ai_only"]
    size_unknown = [{"id": r["id"], "size_label": r["small_fire_label"], "prediction": p}
                    for r, p in zip(data, preds, strict=True) if r["label_source"] == "human"
                    and r["fire_label"] == 1 and r["small_fire_label"] not in (0, 1)]
    fire_unknown = [{"id": r["id"], "prediction": p} for r, p in zip(data, preds, strict=True)
                    if r["fire_label"] == "uncertain"]
    return {"human_weighted": confusion(data, preds, True, True),
            "human_unweighted": confusion(data, preds, True, False),
            "mixed": confusion(data, preds, False, False),
            "small_fire": {"hits": sum(small), "total": len(small)},
            "ai_only": {"predicted_fire": sum(ai), "total": len(ai)},
            "human_size_uncertain": size_unknown, "human_fire_uncertain": fire_unknown}


def verified_scores(b_freeze):
    source = read(SOURCE)
    check(Path(source["source_zip"]).is_file(), "Source ZIP is missing")
    source_index = index(source["images"], 1200)
    score = read(Path(b_freeze["inputs"]["scores"]["path"]))
    check(score["threshold"] == T0, "H0 threshold differs")
    all_scores = index(score["per_image"], 1200)
    features = index(rows(Path(b_freeze["inputs"]["features"]["path"])), 1200)
    check(all_scores.keys() == features.keys() == source_index.keys(), "Input ID sets differ")
    check(len({r["sha256"] for r in all_scores.values()}) == 1200, "Image hashes repeat")
    check(Counter(r["split"] for r in all_scores.values()) == {"调参": 800, "留出": 400}, "Unexpected split sizes")
    output = {}
    for name, row in all_scores.items():
        feature = features[name]
        origin = source_index[name]
        split = {"调参": "D", "留出": "R"}[row["split"]]
        check((row["split"], row["path"], row["sha256"]) ==
              (origin["split"], origin["path"], origin["sha256"]), f"Source identity {name}")
        check((split, row["path"], row["sha256"]) ==
              (feature["split"], feature["path"], feature["image_sha256"]), f"Feature identity {name}")
        path = STUDY / row["path"]
        check(sha(path) == row["sha256"], f"Image hash {name}")
        with Image.open(path, formats=["JPEG", "PNG"]) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
        step = max(1, math.ceil(max(rgb.size) / 160))
        grid = np.array(rgb)[::step, ::step]
        colorful = int((np.ptp(grid, axis=-1) >= 24).sum())
        sampled = grid.shape[0] * grid.shape[1]
        clearly_colorful = colorful * 10 >= sampled
        check((rgb.width, rgb.height, step, colorful, sampled, clearly_colorful) ==
              tuple(feature[k] for k in ("width", "height", "stride", "colorful_pixels",
                                         "sampled_pixels", "clearly_colorful")), f"Independent chroma {name}")
        check(math.isclose(sigmoid(row["max_logit"]), row["score"], rel_tol=1e-14) and
              row["prediction_at_t0"] == int(row["score"] >= T0), f"H0 score semantics {name}")
        output[name] = {**row, "clearly_colorful": clearly_colorful,
                        "color_fraction": colorful / sampled, "source_dhash": origin["dhash"]}
    return score, source["source_zip"], output


def independent_c_grid(d, all_scores, frozen):
    geometry = index(rows(C / "C_候选裁剪_打榜1200_20261123.jsonl"), 1200)
    crops = index(rows(C / "C_候选视图分数_打榜1200_20261123.jsonl"), 545)
    check(set(crops) == {k for k, r in all_scores.items()
                         if not r["prediction_at_t0"] and geometry[k]["candidates"]}, "C crop gating")
    maxima = {}
    for row in d:
        name = row["id"]
        geo = geometry[name]
        check((geo["path"], geo["sha256"]) == (row["path"], row["sha256"]), f"C geometry identity {name}")
        if name not in crops:
            continue
        crop = crops[name]
        check((crop["path"], crop["base_max_logit"], crop["base_score"], crop["base_pred_label"]) ==
              (row["path"], row["max_logit"], row["score"], 0), f"C matched forward {name}")
        check([r["box"] for r in crop["crops"]] == [r["box"] for r in geo["candidates"]],
              f"C crop boxes {name}")
        maxima[name] = max(c["logit"] for c in crop["crops"])
    logit_t0 = math.log(T0 / (1 - T0))
    result = {}
    for kappa in (1, 2, 3, 4):
        labels = [int(row["prediction_at_t0"] or maxima.get(row["id"], -math.inf) >= logit_t0 + kappa)
                  for row in d]
        result[str(kappa)] = counts_for(d, labels)
        check(math.isclose(result[str(kappa)]["human_weighted"]["f1"],
                           frozen["d_group"][str(kappa)]["human_weighted"]["f1"]), "C F1 mismatch")
    return result


def freeze():
    start = perf_counter()
    check(not any(p.exists() for p in (FREEZE, PAIRS, SUMMARY)), "Freeze or outputs already exist")
    a_manifest = A / "out/A_共享资产交接清单_20261123.txt"
    a_hashes = {}
    for line in a_manifest.read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        check(sha(A / relative) == digest, f"A shared hash {relative}")
        a_hashes[str(A / relative)] = digest
    check(len(a_hashes) == 13, "A shared manifest count")
    b_file = B / "B_打榜参数冻结_20261123.json"
    check(sha(b_file) == B_FREEZE_SHA, "B freeze receipt SHA")
    b = read(b_file)
    refs = [b[k] for k in ("d_group_summary", "d_group_pairs", "d_group_flips")]
    refs += list(b["inputs"].values()) + b["model"]["weights"]
    refs += [v for v in b["model"].values() if isinstance(v, dict)]
    check(all(sha(ref["path"]) == ref["sha256"] for ref in refs), "B dependency SHA")
    check(b["scope"] == "D only" and b["model"]["t0"] == T0 and b["model"]["views"] == 21
          and b["model"]["autocast"] == "bfloat16" and b["chroma"] ==
          {"long_side_stride_divisor": 160, "min_channel_range": 24,
           "color_fraction_numerator": 1, "color_fraction_denominator": 10}, "B frozen method")
    c_file = C / "C_H2_冻结配置_20261123.json"
    c = read(c_file)
    for key, filename in {
        "c_warm_crop_sha256": "c_warm_crop.py", "c_h2_sha256": "c_h2.py",
        "base_scores_sha256": "C_共享基线分数_20261123.jsonl",
        "crop_scores_sha256": "C_候选视图分数_打榜1200_20261123.jsonl",
        "candidate_geometry_sha256": "C_候选裁剪_打榜1200_20261123.jsonl",
    }.items():
        check(sha(C / filename) == c["hashes"][key], f"C dependency {filename}")
    score_receipt, source_zip, all_scores = verified_scores(b)
    check(score_receipt["manifest"]["sha256"] == c["hashes"]["labels_manifest_sha256"],
          "A/C label manifest receipts differ")
    d_labels = index(read(Path(b["inputs"]["labels"]["path"]))["records"], 800)
    check(set(d_labels) == {k for k, r in all_scores.items() if r["split"] == "调参"}, "D label coverage")
    d = [joined(label, all_scores[name]) for name, label in d_labels.items()]
    d_counts = distribution(d, "D")
    h0 = counts_for(d, [int(r["score"] >= T0) for r in d])
    b_summary = read(Path(b["d_group_summary"]["path"]))
    d_grid = {}
    selected = {}
    for scheme in ("H1", "BU"):
        d_grid[scheme] = {}
        for delta, upstream in zip(GRID, b_summary["selection"][scheme]["grid"], strict=True):
            threshold = shifted(delta)
            check(delta == upstream["delta"] and math.isclose(threshold, upstream["raised_threshold"], rel_tol=1e-14),
                  f"B grid threshold {scheme} {delta}")
            metrics = counts_for(d, [prediction(r, scheme, threshold) for r in d])
            for subset in ("human_weighted", "human_unweighted", "mixed"):
                for field in ("tp", "fp", "fn", "tn", "f1", "recall"):
                    check(math.isclose(metrics[subset][field], upstream["metrics"][subset][field]),
                          f"B grid metric {scheme} {delta} {subset} {field}")
            d_grid[scheme][delta] = metrics
        best = max(GRID, key=lambda x: (Fraction(d_grid[scheme][x]["human_weighted"]["f1"]),
                                         Fraction(d_grid[scheme][x]["human_weighted"]["recall"]),
                                         Fraction(d_grid[scheme][x]["mixed"]["f1"]), -x))
        selected[scheme] = b["policy"][scheme]
        check(best == selected[scheme]["delta"] and
              math.isclose(shifted(best), selected[scheme]["raised_threshold"], rel_tol=1e-14), "B selection")
    check(d_grid["H1"][selected["H1"]["delta"]]["human_weighted"]["f1"] >
          h0["human_weighted"]["f1"], "H1 did not qualify")
    c_grid = independent_c_grid(d, all_scores, c)
    check(not c["d_group_improved_over_h0"] and c["kappa"] is None and
          all(v["human_weighted"]["f1"] < h0["human_weighted"]["f1"] for v in c_grid.values()), "H2 eligibility")
    b_pairs = index(rows(Path(b["d_group_pairs"]["path"])), 800)
    paired = []
    for row in all_scores.values():
        pred = {"H0": int(row["score"] >= T0)}
        for scheme, policy in selected.items():
            pred[scheme] = prediction(row, scheme, policy["raised_threshold"])
        check(pred["BU"] <= pred["H0"] and pred["H1"] <= pred["H0"]
              and (pred["H1"] == pred["H0"] or row["clearly_colorful"]), "Invalid flip direction")
        if row["id"] in b_pairs:
            check(all(b_pairs[row["id"]][s] == pred[s] for s in SCHEMES), f"B pairs {row['id']}")
        paired.append({**row, **pred})
    write(PAIRS, paired, jsonl=True)
    write(FREEZE, {
        "frozen_at_bjt": now(), "scope": "internal historical-leaderboard research",
        "r_label_rows_read_before_freeze": 0, "r_labels_sha256_expected": score_receipt["manifest"]["sha256"],
        "route": "H1", "route_selection": "only H1 improved on D; BU comparator; H2 eliminated on D",
        "policy": selected, "t0": T0, "chroma": b["chroma"],
        "r_gates": {"min_weighted_f1_gain": .005, "unweighted_f1_gain_positive": True,
                    "max_unweighted_recall_drop": .01, "h1_vs_bu_required": True},
        "input_hashes": {**a_hashes, **{ref["path"]: ref["sha256"] for ref in refs},
                         **{str(p): sha(p) for p in (SOURCE, b_file, c_file, PAIRS, Path(__file__))}},
        "h0_forward_seconds": score_receipt["forward_seconds_sum"],
        "D_distribution": d_counts, "D_H0": h0, "D_H1_BU_grid": d_grid,
        "D_H2_grid": c_grid, "original_source_zip": source_zip,
        "image_hashes_and_independent_chroma_checked": len(paired),
        "seconds": round(perf_counter() - start, 3),
    })
    print(f"Frozen {sha(FREEZE)}; H1 {selected['H1']['delta']}, BU {selected['BU']['delta']}; 1200 images checked")


def evaluate():
    start = perf_counter()
    check(not any(p.exists() for p in (SUMMARY, R_ROWS, FLIPS)), "Holdout already evaluated or outputs exist")
    frozen = read(FREEZE)
    check(frozen["route"] == "H1", "Unexpected frozen route")
    check(all(sha(path) == digest for path, digest in frozen["input_hashes"].items()), "Frozen input changed")
    check(sha(MERGED) == frozen["r_labels_sha256_expected"], "Merged label input changed")
    paired = index(rows(PAIRS), 1200)
    merged = read(MERGED)
    records = merged["records"]
    labels = index(records, 1200)
    check(labels.keys() == paired.keys(), "Merged and paired IDs differ")
    for name, row in labels.items():
        check(row["split"] == paired[name]["split"], f"Merged split identity {name}")
    d_path = A / "out/A_共享输入_D组标签_20261123.json"
    for row in read(d_path)["records"]:
        full = labels[row["id"]]
        check(all(row[key] == full[key] for key in ("id", "path", "sha256", "fire_label",
                                                   "label_source", "small_fire_label", "human_sampling_weight_ratio")),
              f"D export differs from merged labels {row['id']}")
    r = [joined(labels[k], v) for k, v in paired.items() if v["split"] == "留出"]
    dist = distribution(r, "R")
    metrics = {scheme: counts_for(r, [row[scheme] for row in r]) for scheme in SCHEMES}
    h0, h1, bu = (metrics[key] for key in SCHEMES)
    controls = frozen["r_gates"]
    weighted_gain = h1["human_weighted"]["f1"] - h0["human_weighted"]["f1"]
    unweighted_gain = h1["human_unweighted"]["f1"] - h0["human_unweighted"]["f1"]
    recall_drop = h0["human_unweighted"]["recall"] - h1["human_unweighted"]["recall"]
    h1_w, bu_w = h1["human_weighted"], bu["human_weighted"]
    gates = {
        "weighted_f1": weighted_gain >= controls["min_weighted_f1_gain"],
        "unweighted_f1_same_direction": unweighted_gain > 0,
        "unweighted_recall": recall_drop <= controls["max_unweighted_recall_drop"],
        "h1_vs_bu": h1_w["f1"] > bu_w["f1"] or
        (h1_w["f1"] == bu_w["f1"] and h1["human_unweighted"]["fn"] < bu["human_unweighted"]["fn"]),
    }
    flips = []
    for scheme in ("H1", "BU"):
        flips.extend({**row, "scheme": scheme, "before": row["H0"], "after": row[scheme]}
                     for row in r if row[scheme] != row["H0"])
    gains = [row for row in flips if row["scheme"] == "H1" and row["label_source"] == "human"
             and row["fire_label"] == 0]
    distances = [{"first": x["id"], "second": y["id"],
                  "dhash_distance": (int(x["source_dhash"], 16) ^ int(y["source_dhash"], 16)).bit_count()}
                 for i, x in enumerate(gains) for y in gains[i + 1:]]
    write(R_ROWS, r, jsonl=True)
    write(FLIPS, flips, jsonl=True)
    write(SUMMARY, {
        "evaluated_at_bjt": now(), "candidate_freeze_sha256": sha(FREEZE),
        "merged_labels_sha256": sha(MERGED), "R_distribution": dist, "metrics": metrics,
        "h1_minus_h0_human_weighted_f1": weighted_gain, "h1_minus_h0_human_unweighted_f1": unweighted_gain,
        "h0_minus_h1_human_unweighted_recall": recall_drop, "numeric_gates": gates,
        "flip_by_scheme_source_truth": {f"{s}:{src}:{truth}": n for (s, src, truth), n in
                                      Counter((r["scheme"], r["label_source"], r["fire_label"]) for r in flips).items()},
        "h1_human_false_alarm_removal_pair_distances": distances,
        "per_image_scores_sha256": sha(R_ROWS), "flips_sha256": sha(FLIPS),
        "h0_forward_seconds_R": sum(row["seconds"] for row in r), "extra_forward_passes_H1": 0,
        "seconds": round(perf_counter() - start, 3),
    })
    print(json.dumps({"metrics": metrics, "numeric_gates": gates, "flips": len(flips)}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "evaluate"))
    {"freeze": freeze, "evaluate": evaluate}[parser.parse_args().stage]()
