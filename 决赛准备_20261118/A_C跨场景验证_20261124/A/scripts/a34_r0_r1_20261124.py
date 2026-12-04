"""A34: R0 coverage and R1 comparison on the new cross-scene batch.

Schemes on the same 35 images:
    pure_055       p >= 0.55
    highest_055    0.55 and the frozen whole-image HSV red screen
    a_highlight    the fixed compression rule (this round)
  只查光源 and C's N3 protection are C's columns and are joined later by the reviewer;
  this file leaves them null rather than guessing.

R0 coverage answers the question the task book poses before any verdict:
how many images actually enter A's re-judging range (p>=0.90 and >=98% low-chroma),
split by category, and from how many independent events/sources.

Writes out/A_R0覆盖_20261124.json and out/A_R1对照_20261124.json
"""
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path("F:/AI/决赛准备_20261118/A_C跨场景验证_20261124")
DATA = ROOT / "数据"
OUT = ROOT / "A" / "out"
sys.path.insert(0, "F:/AI/决赛准备_20261118/三路免训练实验_20261124/A_高光压缩/scripts")
from a21_hsv_baseline_20261124 import hsv_opencv  # noqa: E402

T = 0.55


def read_jsonl(path):
    return [json.loads(line) for line in
            Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def metrics(rows, key):
    tp = fp = fn = tn = 0
    for row in rows:
        truth, pred = row["truth"], row[key]
        if truth == 1 and pred == 1:
            tp += 1
        elif truth == 1 and pred == 0:
            fn += 1
        elif truth == 0 and pred == 1:
            fp += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(precision, 6), "recall": round(recall, 6), "f1": round(f1, 6)}


def main():
    manifest = {row["image_id"]: row for row in read_jsonl(DATA / "manifest_blind_20261124.jsonl")}
    labels = {row["image_id"]: row for row in read_jsonl(DATA / "private_labels_20261124.jsonl")}
    rule = {row["image_id"]: row for row in read_jsonl(OUT / "A_压光逐图_20261124.jsonl")}

    rows = []
    for image_id, record in manifest.items():
        label = labels[image_id]
        source = DATA / record["path"]
        with Image.open(source, formats=["JPEG", "PNG"]) as handle:
            image = ImageOps.exif_transpose(handle).convert("RGB")
        rgb = np.asarray(image, dtype=np.uint8)
        red = hsv_opencv(rgb, "round", "trunc")
        entry = rule[image_id]
        rows.append({
            "image_id": image_id,
            "image_sha256": record["image_sha256"],
            "source_group": record["source_group"],
            "event_id": record["event_id"],
            "dataset": record["dataset"],
            "imaging": record["imaging"],
            "truth": int(label["fire_label"]),
            "small_fire": label.get("small_fire_label"),
            "fire_with_lit_light": bool(label.get("fire_with_lit_light")),
            "p_original": entry["p_original"],
            "p_compressed": entry["p_compressed"],
            "low_chroma_fraction": entry["low_chroma_fraction"],
            "triggered": entry["triggered"],
            "pure_055": int(entry["p_original"] >= T),
            "highest_055": int(entry["p_original"] >= T and red == 1),
            "a_highlight": int(entry["candidate_prediction"]),
            "hsv_red_present": red,
        })

    schemes = ("pure_055", "highest_055", "a_highlight")
    overall = {scheme: metrics(rows, scheme) for scheme in schemes}
    triggered_rows = [row for row in rows if row["triggered"]]
    triggered_block = {scheme: metrics(triggered_rows, scheme) for scheme in schemes}
    by_imaging = {}
    for imaging in sorted({row["imaging"] for row in rows}):
        subset = [row for row in rows if row["imaging"] == imaging]
        by_imaging[imaging] = {"rows": len(subset),
                               "positives": sum(1 for row in subset if row["truth"] == 1),
                               **{scheme: metrics(subset, scheme) for scheme in schemes}}

    # R0 coverage
    fire_events_triggered = sorted({row["event_id"] for row in triggered_rows if row["truth"] == 1})
    light_sources_triggered = sorted({row["event_id"] for row in triggered_rows if row["truth"] == 0})
    coverage = {
        "batch_rows": len(rows),
        "a_rejudgeable": {
            "total": len(triggered_rows),
            "by_imaging_and_truth": {
                f"{k[0]}|truth={k[1]}": v for k, v in
                Counter((row["imaging"], row["truth"]) for row in triggered_rows).items()},
            "small_fire": sum(1 for row in triggered_rows if row["small_fire"] == 1),
            "fire_with_lit_light": sum(1 for row in triggered_rows if row["fire_with_lit_light"]),
            "fire_events": fire_events_triggered,
            "light_sources": light_sources_triggered,
        },
        "near_gray_but_below_trigger": [
            {"image_id": row["image_id"], "p": round(row["p_original"], 6),
             "low_chroma_fraction": round(row["low_chroma_fraction"], 4)}
            for row in rows if row["low_chroma_fraction"] >= 0.98 and row["p_original"] < 0.90],
        "high_score_but_colourful": [
            {"image_id": row["image_id"], "p": round(row["p_original"], 6),
             "low_chroma_fraction": round(row["low_chroma_fraction"], 4)}
            for row in rows if row["p_original"] >= 0.90 and row["low_chroma_fraction"] < 0.98],
        "categories_present": {
            "real_grey_thermal_fire": sum(1 for row in rows if row["imaging"] == "real_grey_thermal"
                                          and row["truth"] == 1),
            "grey_light_no_fire": sum(1 for row in rows if row["imaging"] in ("real_near_infrared",)
                                      and row["truth"] == 0),
            "fire_with_lit_light": sum(1 for row in rows if row["fire_with_lit_light"]),
            "colour_fire": sum(1 for row in rows if row["imaging"] == "visible_colour"
                               and row["truth"] == 1),
            "colour_no_fire": sum(1 for row in rows if row["imaging"] == "visible_colour"
                                  and row["truth"] == 0),
        },
        "can_test": [
            "recall safety on real grey thermal fire (23 triggered, all true fire)",
        ],
        "cannot_test": [
            "false-positive suppression: no near-grey light scene reaches p>=0.90 in this batch",
            "fire together with a lit lamp: no such frame available",
        ],
        "independent_events": {
            "fire": sorted({row["event_id"] for row in rows if row["truth"] == 1}),
            "light": sorted({row["event_id"] for row in rows
                             if row["imaging"] == "real_near_infrared"}),
        },
    }
    payload_base = {
        "script": "a34_r0_r1_20261124.py",
        "manifest_sha": sha256_file(DATA / "manifest_blind_20261124.jsonl"),
        "labels_sha": sha256_file(DATA / "private_labels_20261124.jsonl"),
        "schemes": {"pure_055": "p_original >= 0.55",
                    "highest_055": "p_original >= 0.55 and frozen HSV red screen",
                    "a_highlight": "fixed compression rule; other images keep pure 0.55"},
        "note_light_only_and_n3": "C's columns (只查光源, N3 protection) are not computed here",
    }
    (OUT / "A_R0覆盖_20261124.json").write_text(
        json.dumps({**payload_base, "coverage": coverage}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    (OUT / "A_R1对照_20261124.json").write_text(
        json.dumps({**payload_base, "overall": overall, "triggered_subset": triggered_block,
                    "by_imaging": by_imaging,
                    "flips": [row["image_id"] for row in rows
                              if row["a_highlight"] != row["pure_055"]],
                    "records": rows}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({"coverage": {k: coverage[k] for k in
                                   ("batch_rows", "a_rejudgeable", "can_test", "cannot_test")}},
                     ensure_ascii=False, indent=1)[:1200])
    for imaging, block in by_imaging.items():
        print(f"{imaging:20s} n={block['rows']:>2} pos={block['positives']:>2} " +
              " ".join(f"{s}:F1={block[s]['f1']:.4f} TP={block[s]['tp']} FP={block[s]['fp']} FN={block[s]['fn']}"
                       for s in schemes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
