"""A22: merge the two groups, join labels, compute the three-scheme comparison.

Schemes on the same rows:
    pure_055     p_original >= 0.55
    highest_055  0.55 plus the frozen whole-image HSV red screen
    A_highlight  the fixed highlight-compression rule (this round)

Labels live only in this evaluation file; the published per-image JSONL carries
no label fields. D metrics use the original human sampling weights
(577/66 for the sampled AI-initial-no-fire stratum, 1 elsewhere); the external
group is unweighted and reported per dataset because it was not sampled.

Writes:
    A_压光逐图_20261124.jsonl     merged, label-free, unified keys
    A_压光评估_20261124.json       labels joined, metrics, flips, subgroups
    pairs/*.png                    original vs compressed pairs
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

A_ROOT = Path("F:/AI/决赛准备_20261118/三路免训练实验_20261124/A_高光压缩")
OUT = A_ROOT / "out"
PAIRS = A_ROOT / "pairs"
MANIFEST = Path("F:/AI/离线火情规则研究_1200张_20261123/打榜策略对照_20261123/"
                "打榜研究合并标签_1200张_20261123.json")
C49_LABELS = Path("F:/AI/决赛准备_20261118/光源定位复判实施_20261124/C/independent_01/"
                  "private_labels/labels.jsonl")
ROOT_D284 = Path("F:/AI/离线火情规则研究_1200张_20261123")
ROOT_C49 = Path("F:/AI/决赛准备_20261118/光源定位复判实施_20261124/C/independent_01")
T_PURE = 0.55


def read_jsonl(path):
    return [json.loads(line) for line in
            Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def prf(tp, fp, fn, tn, suffix=""):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {f"tp{suffix}": tp, f"fp{suffix}": fp, f"fn{suffix}": fn, f"tn{suffix}": tn,
            f"precision{suffix}": precision, f"recall{suffix}": recall, f"f1{suffix}": f1}


def weighted_counts(rows, key, weight_of):
    tp = fp = fn = tn = 0.0
    for row in rows:
        w = weight_of(row)
        truth = row["truth"]
        pred = row[key]
        if truth == 1 and pred == 1:
            tp += w
        elif truth == 1 and pred == 0:
            fn += w
        elif truth == 0 and pred == 1:
            fp += w
        else:
            tn += w
    return tp, fp, fn, tn


def save_pair(image_id, original_path, original_p, compressed, compressed_p, truth, note):
    PAIRS.mkdir(parents=True, exist_ok=True)
    with Image.open(original_path, formats=["JPEG", "PNG"]) as handle:
        original = ImageOps.exif_transpose(handle).convert("RGB")
    target_width = 720
    def fit(image):
        scale = target_width / image.width
        return image.resize((target_width, max(1, round(image.height * scale))),
                            Image.Resampling.BILINEAR)
    left, right = fit(original), fit(compressed)
    height = max(left.height, right.height)
    canvas = Image.new("RGB", (target_width * 2 + 12, height + 34), (16, 16, 16))
    canvas.paste(left, (0, 34))
    canvas.paste(right, (target_width + 12, 34))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 10), f"{image_id} original p={original_p:.4f}", fill=(255, 255, 255))
    draw.text((target_width + 18, 10), f"compressed p={compressed_p:.4f}", fill=(255, 255, 255))
    draw.text((6, height + 38 - 16), note, fill=(200, 200, 200))
    canvas.save(PAIRS / f"{image_id}_pair.png")


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    by_id = {item["id"]: item for item in manifest["images"]}

    d_rows = read_jsonl(OUT / "A_压光逐图_20261124.jsonl")
    c_rows = read_jsonl(OUT / "A_压光逐图_ind49_20261124.jsonl")
    d_hsv = {r["image_id"]: r for r in json.loads(
        (OUT / "A_HSV基线_d284_20261124.json").read_text(encoding="utf-8"))["records"]}
    c_hsv = {r["image_id"]: r for r in json.loads(
        (OUT / "A_HSV基线_ind49_20261124.json").read_text(encoding="utf-8"))["records"]}
    c_labels = {r["image_id"]: r for r in read_jsonl(C49_LABELS)}

    merged, evaluated = [], []
    for row in d_rows:
        item = by_id[row["image_id"]]
        weight = None
        if item["human_sampling_weight_ratio"]:
            weight = item["human_sampling_weight_ratio"][0] / item["human_sampling_weight_ratio"][1]
        entry = dict(row)
        entry["source_group"] = "historical_D"
        entry["source_component"] = item.get("label_source")
        merged.append(entry)
        evaluated.append({
            "image_id": row["image_id"], "source_group": "historical_D",
            "truth": int(item["fire_label"]),
            "small_fire": item["small_fire_label"],
            "weight": weight if weight is not None else 1.0,
            "dataset": "historical_D",
            "label_source": item.get("label_source"),
            "p_original": row["p_original"],
            "p_compressed": row["p_compressed"],
            "pure_055": int(row["p_original"] >= T_PURE),
            "highest_055": d_hsv[row["image_id"]]["joint_round_trunc"],
            "a_highlight": row["candidate_prediction"],
            "stage_status": row["stage_status"],
            "reason": row["reason"],
        })
    for row in c_rows:
        label = c_labels[row["image_id"]]
        entry = dict(row)
        entry["source_group"] = "independent_49"
        entry["source_component"] = label["source_group"]
        merged.append(entry)
        evaluated.append({
            "image_id": row["image_id"], "source_group": "independent_49",
            "truth": int(label["fire_label"]),
            "small_fire": label["small_fire_label"],
            "weight": 1.0,
            "dataset": label["dataset"],
            "natural_bw_or_ir": label.get("natural_bw_or_ir"),
            "fire_with_light": label.get("fire_with_light"),
            "p_original": row["p_original"],
            "p_compressed": row["p_compressed"],
            "pure_055": int(row["p_original"] >= T_PURE),
            "highest_055": c_hsv[row["image_id"]]["joint_round_trunc"],
            "a_highlight": row["candidate_prediction"],
            "stage_status": row["stage_status"],
            "reason": row["reason"],
        })

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "A_压光逐图_20261124.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for entry in merged:
            handle.write(json.dumps({k: entry[k] for k in
                                     ("image_id", "image_sha256", "source_group",
                                      "source_component", "p_original", "p_compressed",
                                      "triggered", "low_chroma_fraction", "bright_fraction",
                                      "stage_status", "baseline_prediction",
                                      "candidate_prediction", "reason")},
                                    ensure_ascii=False) + "\n")

    schemes = ("pure_055", "highest_055", "a_highlight")
    report = {}
    for group in ("historical_D", "independent_49"):
        rows = [row for row in evaluated if row["source_group"] == group]
        block = {}
        for scheme in schemes:
            tp, fp, fn, tn = weighted_counts(rows, scheme, lambda row: row["weight"])
            entry = prf(tp, fp, fn, tn)
            tp_u, fp_u, fn_u, tn_u = weighted_counts(rows, scheme, lambda row: 1.0)
            entry.update(prf(tp_u, fp_u, fn_u, tn_u, suffix="_unweighted"))
            small_total = sum(1 for row in rows if row["small_fire"] == 1)
            entry["small_fire_hits"] = f"{sum(1 for row in rows if row['small_fire'] == 1 and row[scheme] == 1)}/{small_total}"
            entry["predicted_fire"] = sum(row[scheme] for row in rows)
            block[scheme] = entry
        block["rows"] = len(rows)
        block["positives"] = sum(1 for row in rows if row["truth"] == 1)
        report[group] = block

    # flips and their label provenance
    flips = []
    for row in evaluated:
        if row["a_highlight"] != row["pure_055"]:
            flips.append({"image_id": row["image_id"], "source_group": row["source_group"],
                          "from": row["pure_055"], "to": row["a_highlight"],
                          "truth": row["truth"], "small_fire": row["small_fire"],
                          "p_original": row["p_original"], "p_compressed": row["p_compressed"]})
    trigger_summary = {}
    for group in ("historical_D", "independent_49"):
        rows = [row for row in evaluated if row["source_group"] == group]
        trigger_summary[group] = {
            "triggered": sum(1 for row in rows if row["stage_status"] == "triggered_compressed"),
            "not_triggered_low_score": sum(1 for row in rows if row["stage_status"] == "not_triggered_low_score"),
            "not_triggered_chroma": sum(1 for row in rows if row["stage_status"] == "not_triggered_chroma"),
        }

    payload = {
        "script": "a22_evaluate_20261124.py",
        "rule": {"trigger_p_min": 0.90, "low_chroma_spread_max": 8,
                 "low_chroma_fraction_min": 0.98, "output_threshold": 0.55},
        "merged_jsonl": {"path": str(OUT / "A_压光逐图_20261124.jsonl"),
                         "sha256": hashlib.sha256(
                             (OUT / "A_压光逐图_20261124.jsonl").read_bytes()).hexdigest(),
                         "rows": len(merged)},
        "evaluation_note": "labels live only in this file; the published JSONL is label-free",
        "weight_note": "historical_D uses human_sampling_weight_ratio (577/66 layer, 1 elsewhere); "
                       "independent_49 is unweighted and reported per dataset",
        "metrics": report,
        "trigger_summary": trigger_summary,
        "flips": flips,
        "records": evaluated,
    }
    (OUT / "A_压光评估_20261124.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # image pairs: the flipped rows plus one kept true fire
    for flip in flips:
        row = next(r for r in merged if r["image_id"] == flip["image_id"])
        root = ROOT_D284 if flip["source_group"] == "historical_D" else ROOT_C49
        item = by_id.get(flip["image_id"])
        relative = item["path"] if item else f"images/{flip['image_id']}.png"
        source = root / relative
        import sys
        sys.path.insert(0, str(A_ROOT / "scripts"))
        from a20_highlight_rule_20261124 import tonemap
        with Image.open(source, formats=["JPEG", "PNG"]) as handle:
            compressed, _ = tonemap(ImageOps.exif_transpose(handle).convert("RGB"))
        save_pair(flip["image_id"], source, flip["p_original"], compressed,
                  flip["p_compressed"], flip["truth"],
                  f"truth={flip['truth']} small={flip['small_fire']}")

    for group in ("historical_D", "independent_49"):
        for scheme in schemes:
            block = report[group][scheme]
            print(f"{group:16s} {scheme:14s} TP={block['tp']:>5} FP={block['fp']:>6} "
                  f"FN={block['fn']:>4} TN={block['tn']:>7} F1w={block['f1']:.6f} "
                  f"R={block['recall']:.4f} F1u={block['f1_unweighted']:.6f} "
                  f"small={block['small_fire_hits']}")
    print("flips:", [(f["image_id"], f["truth"]) for f in flips])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
