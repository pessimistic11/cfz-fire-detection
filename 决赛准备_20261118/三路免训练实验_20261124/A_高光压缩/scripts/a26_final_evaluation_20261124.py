"""A26: final combined evaluation for the highlight-compression route.

Reads the three per-image result files, joins labels, applies the three schemes
(pure 0.55, highest version, this round's rule) and reports per group:
TP/FP/FN/TN, weighted and unweighted F1, recall, small-fire hits, flips, and the
trigger breakdown. Also writes the original/compressed image pairs required by the
task book (the four flipped historical FPs plus one untouched new colour fire).

Weighted metrics use the original human sampling weights for historical D
(577/66 stratum, 1 elsewhere); the external and new groups were not sampled and
are reported unweighted, per source.
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageOps

A_ROOT = Path("F:/AI/决赛准备_20261118/三路免训练实验_20261124/A_高光压缩")
sys.path.insert(0, str(A_ROOT / "scripts"))

from a20_highlight_rule_20261124 import tonemap  # noqa: E402
from a21_hsv_baseline_20261124 import hsv_opencv  # noqa: E402

OUT = A_ROOT / "out"
PAIRS = A_ROOT / "pairs"
MANIFEST = Path("F:/AI/离线火情规则研究_1200张_20261123/打榜策略对照_20261123/"
                "打榜研究合并标签_1200张_20261123.json")
C49 = Path("F:/AI/决赛准备_20261118/光源定位复判实施_20261124/C/independent_01/"
           "private_labels/labels.jsonl")
NEW_LABELS = A_ROOT / "new_source/private_labels.jsonl"
ROOT_D = Path("F:/AI/离线火情规则研究_1200张_20261123")
ROOT_C = Path("F:/AI/决赛准备_20261118/光源定位复判实施_20261124/C/independent_01")
NEW_ROOT = A_ROOT / "new_source"
T = 0.55


def read_jsonl(path):
    return [json.loads(line) for line in
            Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def counts(rows, key, weight_of):
    tp = fp = fn = tn = 0.0
    for row in rows:
        w = weight_of(row)
        if row["truth"] == 1 and row[key] == 1:
            tp += w
        elif row["truth"] == 1 and row[key] == 0:
            fn += w
        elif row["truth"] == 0 and row[key] == 1:
            fp += w
        else:
            tn += w
    return tp, fp, fn, tn


def scores(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": round(tp, 6), "fp": round(fp, 6), "fn": round(fn, 6),
            "precision": round(precision, 6), "recall": round(recall, 6), "f1": round(f1, 6)}


def evaluate(rows, label):
    block = {"label": label, "rows": len(rows),
             "positives": sum(1 for row in rows if row["truth"] == 1)}
    for scheme in ("pure_055", "highest_055", "a_highlight"):
        tp, fp, fn, tn = counts(rows, scheme, lambda row: row.get("weight", 1.0))
        tp_u, fp_u, fn_u, tn_u = counts(rows, scheme, lambda row: 1.0)
        entry = scores(tp, fp, fn, )
        entry["tn"] = round(tn, 6)
        entry.update({f"{k}_unweighted": v for k, v in scores(tp_u, fp_u, fn_u).items()})
        entry["tn_unweighted"] = fn_u * 0 + round(tn_u, 6)
        small_total = sum(1 for row in rows if row.get("small_fire") == 1)
        entry["small_fire_total"] = small_total
        entry["small_fire_hits"] = sum(1 for row in rows
                                       if row.get("small_fire") == 1 and row[scheme] == 1)
        entry["predicted_fire"] = sum(row[scheme] for row in rows)
        block[scheme] = entry
    return block


def pair_image(image_id, source, p_original, p_compressed, note):
    PAIRS.mkdir(parents=True, exist_ok=True)
    with Image.open(source, formats=["JPEG", "PNG"]) as handle:
        original = ImageOps.exif_transpose(handle).convert("RGB")
    compressed, _ = tonemap(original)
    width = 720

    def fit(image):
        scale = width / image.width
        return image.resize((width, max(1, round(image.height * scale))),
                            Image.Resampling.BILINEAR)

    left, right = fit(original), fit(compressed)
    height = max(left.height, right.height)
    canvas = Image.new("RGB", (width * 2 + 12, height + 30), (16, 16, 16))
    canvas.paste(left, (0, 30))
    canvas.paste(right, (width + 12, 30))
    from PIL import ImageDraw
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 8), f"{image_id} original p={p_original:.4f}", fill=(255, 255, 255))
    draw.text((width + 18, 8), f"compressed p={p_compressed:.4f}", fill=(255, 255, 255))
    draw.text((6, height + 14), note, fill=(200, 200, 200))
    canvas.save(PAIRS / f"{image_id}_pair.png")


def main():
    manifest = {item["id"]: item for item in
                json.loads(MANIFEST.read_text(encoding="utf-8"))["images"]}
    c49 = {row["image_id"]: row for row in read_jsonl(C49)}
    new_labels = {row["image_id"]: row for row in read_jsonl(NEW_LABELS)}

    merged_rows = read_jsonl(OUT / "A_压光逐图_20261124.jsonl")
    d_rows = [row for row in merged_rows if row["source_group"] == "historical_D"]
    c_rows = [row for row in merged_rows if row["source_group"] == "independent_49"]
    n_rows = read_jsonl(OUT / "A_压光逐图_new_20261124.jsonl")

    d_hsv = {r["image_id"]: r for r in json.loads(
        (OUT / "A_HSV基线_d284_20261124.json").read_text(encoding="utf-8"))["records"]}
    c_hsv = {r["image_id"]: r for r in json.loads(
        (OUT / "A_HSV基线_ind49_20261124.json").read_text(encoding="utf-8"))["records"]}

    evaluated = []
    for row in d_rows:
        item = manifest[row["image_id"]]
        ratio = item["human_sampling_weight_ratio"]
        evaluated.append({
            "image_id": row["image_id"], "group": "historical_D",
            "truth": int(item["fire_label"]), "small_fire": item["small_fire_label"],
            "weight": (ratio[0] / ratio[1]) if ratio else 1.0,
            "dataset": "historical_D", "source_component": item["label_source"],
            "p_original": row["p_original"], "p_compressed": row["p_compressed"],
            "pure_055": int(row["p_original"] >= T),
            "highest_055": d_hsv[row["image_id"]]["joint_round_trunc"],
            "a_highlight": row["candidate_prediction"],
            "stage_status": row["stage_status"], "reason": row["reason"],
            "triggered": row["triggered"],
        })
    for row in c_rows:
        label = c49[row["image_id"]]
        evaluated.append({
            "image_id": row["image_id"], "group": "independent_49",
            "truth": int(label["fire_label"]), "small_fire": label["small_fire_label"],
            "weight": 1.0, "dataset": label["dataset"],
            "source_component": label["source_group"],
            "natural_bw_or_ir": label.get("natural_bw_or_ir"),
            "p_original": row["p_original"], "p_compressed": row["p_compressed"],
            "pure_055": int(row["p_original"] >= T),
            "highest_055": c_hsv[row["image_id"]]["joint_round_trunc"],
            "a_highlight": row["candidate_prediction"],
            "stage_status": row["stage_status"], "reason": row["reason"],
            "triggered": row["triggered"],
        })
    for row in n_rows:
        label = new_labels[row["image_id"]]
        source = NEW_ROOT / "images" / f"{row['image_id']}.png"
        if not source.exists():
            source = next((NEW_ROOT / "images").glob(f"{row['image_id']}.*"))
        with Image.open(source, formats=["JPEG", "PNG"]) as handle:
            image = ImageOps.exif_transpose(handle).convert("RGB")
        import numpy as np
        rgb = np.asarray(image, dtype=np.uint8)
        spread = rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2).astype(np.int16)
        low = float((spread <= 8).mean())
        red = hsv_opencv(rgb, "round", "trunc")
        evaluated.append({
            "image_id": row["image_id"], "group": "new_independent",
            "truth": int(label["fire_label"]), "small_fire": label["small_fire_label"],
            "weight": 1.0, "dataset": label["dataset"],
            "source_component": label["source_group"],
            "natural_bw_or_ir": label["natural_bw_or_ir"],
            "p_original": row["p_original"], "p_compressed": row["p_compressed"],
            "pure_055": int(row["p_original"] >= T),
            "highest_055": int(row["p_original"] >= T and red == 1),
            "a_highlight": row["candidate_prediction"],
            "stage_status": row["stage_status"], "reason": row["reason"],
            "triggered": row["triggered"], "low_chroma_fraction": low,
        })

    groups = {}
    for group in ("historical_D", "independent_49", "new_independent"):
        rows = [row for row in evaluated if row["group"] == group]
        groups[group] = evaluate(rows, group)

    # per-dataset breakdown for the two external groups
    breakdown = {}
    for dataset in sorted({row["dataset"] for row in evaluated
                           if row["group"] in ("independent_49", "new_independent")}):
        rows = [row for row in evaluated
                if row["dataset"] == dataset and row["group"] != "historical_D"]
        breakdown[dataset] = evaluate(rows, dataset)

    flips = [{"image_id": row["image_id"], "group": row["group"],
              "from": row["pure_055"], "to": row["a_highlight"],
              "truth": row["truth"], "small_fire": row["small_fire"],
              "p_original": row["p_original"], "p_compressed": row["p_compressed"],
              "reason": row["reason"]}
             for row in evaluated if row["a_highlight"] != row["pure_055"]]
    illegal = [row["image_id"] for row in evaluated
               if row["pure_055"] == 0 and row["a_highlight"] == 1]

    triggers = {}
    for group in ("historical_D", "independent_49", "new_independent"):
        rows = [row for row in evaluated if row["group"] == group]
        triggers[group] = {
            "triggered": sum(1 for row in rows if row["triggered"]),
            "not_triggered_low_score": sum(1 for row in rows
                                           if row["stage_status"] == "not_triggered_low_score"),
            "not_triggered_chroma": sum(1 for row in rows
                                        if row["stage_status"] == "not_triggered_chroma"),
            "positives_with_p_below_trigger": sum(1 for row in rows
                                                  if row["pure_055"] == 1
                                                  and row["p_original"] < 0.90),
        }

    payload = {
        "script": "a26_final_evaluation_20261124.py",
        "rule": {"trigger_p_min": 0.90, "low_chroma_spread_max": 8,
                 "low_chroma_fraction_min": 0.98, "output_threshold": 0.55,
                 "tone_map": "Y>200: Y'=200+0.4*(Y-200), RGB scaled by Y'/Y, rint uint8"},
        "schemes": {"pure_055": "p_original >= 0.55",
                    "highest_055": "0.55 and frozen whole-image HSV red screen",
                    "a_highlight": "this round's fixed rule"},
        "weights": "historical_D weighted by human_sampling_weight_ratio; external and new "
                   "groups unweighted",
        "groups": groups,
        "by_dataset": breakdown,
        "triggers": triggers,
        "flips": flips,
        "illegal_0_to_1": illegal,
        "records": evaluated,
    }
    (OUT / "A_压光评估_20261124.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # unified, label-free per-image file covering all three groups
    keys = ("image_id", "image_sha256", "source_group", "source_component",
            "p_original", "p_compressed", "triggered", "low_chroma_fraction",
            "bright_fraction", "stage_status", "baseline_prediction",
            "candidate_prediction", "reason")
    unified = [row for row in merged_rows] + [
        {key: row.get(key) for key in keys} for row in n_rows]
    with (OUT / "A_压光逐图_20261124.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in unified:
            handle.write(json.dumps({key: row.get(key) for key in keys},
                                    ensure_ascii=False) + "\n")
    payload["unified_jsonl"] = {
        "path": str(OUT / "A_压光逐图_20261124.jsonl"),
        "rows": len(unified),
        "sha256": __import__("hashlib").sha256(
            (OUT / "A_压光逐图_20261124.jsonl").read_bytes()).hexdigest(),
    }
    (OUT / "A_压光评估_20261124.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for flip in flips:
        row = next(r for r in evaluated if r["image_id"] == flip["image_id"])
        if flip["group"] == "historical_D":
            source = ROOT_D / manifest[flip["image_id"]]["path"]
        else:
            source = next((ROOT_C / "images").glob(f"{flip['image_id']}.*"))
        pair_image(flip["image_id"], source, row["p_original"], row["p_compressed"],
                   f"truth={flip['truth']} small={flip['small_fire']} reason={flip['reason']}")
    # one untouched new colour fire, to show the rule leaves it alone
    sample = next(row for row in evaluated
                  if row["group"] == "new_independent" and row["truth"] == 1)
    source = next((NEW_ROOT / "images").glob(f"{sample['image_id']}.*"))
    pair_image(sample["image_id"], source, sample["p_original"],
               sample["p_compressed"] if sample["p_compressed"] else sample["p_original"],
               "not triggered: colour fire, unchanged")

    for group in ("historical_D", "independent_49", "new_independent"):
        for scheme in ("pure_055", "highest_055", "a_highlight"):
            block = groups[group][scheme]
            print(f"{group:15s} {scheme:13s} TP={block['tp']:>5} FP={block['fp']:>7} "
                  f"FN={block['fn']:>4} F1w={block['f1']:.6f} F1u={block['f1_unweighted']:.6f} "
                  f"R={block['recall']:.4f} small={block['small_fire_hits']}/"
                  f"{block['small_fire_total']} pred={block['predicted_fire']}")
    print("flips:", [(f["image_id"], f["group"], f["truth"]) for f in flips])
    print("illegal:", illegal)
    print("triggers:", json.dumps(triggers, ensure_ascii=False))
    return 0 if not illegal else 1


if __name__ == "__main__":
    raise SystemExit(main())
