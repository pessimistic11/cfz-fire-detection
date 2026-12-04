"""C / N3 protection: evaluation against the private labels (runs only after freeze).

Compares four schemes on each group:
  visual   : pure-0.55 alarm (frozen V_official max probability >= 0.55)
  hsv      : 最高版 (pure 0.55 plus the whole-image HSV red screen)
  light    : 只查光源 (Grounding DINO light-only replay, frozen)
  n3       : light branch, but a withdrawn image is restored when the frozen
             two-of-three-seed N3 box rule fires

Reports TP/FP/FN/TN, F1, weighted F1, confirmed-small hits, and for the N3 road
the separated counts of restored true fires and re-admitted false positives.
"""
import hashlib
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

BASE = Path("F:/AI/决赛准备_20261118")
OUT = BASE / "三路免训练实验_20261124/C_N3保护/out"
OVERLAYS = BASE / "三路免训练实验_20261124/C_N3保护/overlays"
LIGHT = BASE / "光源定位复判实施_20261124/D/只查光源实测_20261124_尝试2/只查光源结果_20261124.json"
A_CACHE = BASE / "光源定位复判实施_20261124/A/R1_b_handoff_01"
LABELS = {
    "historical_D": BASE / "光源定位复判实施_20261124/C/historical_D/private_labels/labels.jsonl",
    "independent_49": BASE / "光源定位复判实施_20261124/C/independent_01/private_labels/labels.jsonl",
}
FREEZE = OUT / "C_N3规则冻结_20261124.json"
SCHEMES = ("visual", "hsv", "light", "n3")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def metrics(pairs):
    tp = fp = fn = tn = 0.0
    for truth, prediction, weight in pairs:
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


def draw_overlay(record, boxes_row, decision, destination):
    with Image.open(record["absolute_path"]) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    handle = ImageDraw.Draw(image)
    colours = {20260721: (255, 64, 64), 20260722: (64, 160, 255), 20260723: (255, 200, 0)}
    for entry in boxes_row["seeds"]:
        for box in entry["boxes"]:
            if box["conf"] < 0.25:
                continue
            x0, y0, x1, y1 = box["xyxy"]
            handle.rectangle([x0, y0, x1, y1], outline=colours[entry["seed"]],
                             width=max(2, image.width // 500))
            handle.text((x0 + 4, y0 + 4), f"{entry['seed'] % 1000}:{box['conf']:.2f}",
                        fill=colours[entry["seed"]])
    view = record["highest_view_box"]
    handle.rectangle([view[0], view[1], view[2], view[3]], outline=(0, 255, 0),
                     width=max(3, image.width // 350))
    handle.text((view[0] + 6, view[1] + 6),
                f"{record['image_id']} p={record['p_original']:.3f} n3={decision}",
                fill=(0, 255, 0))
    scale = min(1.0, 1280 / max(image.size))
    if scale < 1.0:
        image = image.resize((round(image.width * scale), round(image.height * scale)),
                             Image.Resampling.LANCZOS)
    OVERLAYS.mkdir(parents=True, exist_ok=True)
    image.save(destination, quality=90)


def main():
    frozen = json.load(open(FREEZE, encoding="utf-8"))
    for name, expected in frozen["hashes"].items():
        if sha256_file(Path(frozen["paths"][name])) != expected:
            raise SystemExit(f"frozen hash mismatch: {name}")

    light = json.load(open(LIGHT, encoding="utf-8"))
    n3_rows = {row["image_id"]: row for row in
               read_jsonl(OUT / "C_N3保护配对_20261124.jsonl")}
    manifest = {row["image_id"]: row for row in
                read_jsonl(OUT / "C_N3输入清单_20261124.jsonl")}
    result = {"schemes": {}, "validation": {}, "restored": {}}
    all_pass = True

    for group in ("historical_D", "independent_49"):
        labels = {row["image_id"]: row for row in read_jsonl(LABELS[group])}
        light_rows = light["groups"][group]["rows"]
        cache = {row["image_id"]: row for row in
                 read_jsonl(A_CACHE / ("A_D284_recheck.jsonl" if group == "historical_D"
                                        else "A_C49_recheck.jsonl"))}
        if not (set(labels) == set(light_rows) == set(cache)):
            raise SystemExit(f"{group}: id sets differ")
        scheme_predictions = {scheme: {} for scheme in SCHEMES}
        for image_id, label in labels.items():
            visual = int(light_rows[image_id]["visual"])
            hsv = int(light_rows[image_id]["hsv"])
            light_only = int(light_rows[image_id]["light_only_prompt"])
            joint = int(light_rows[image_id]["joint"])
            if visual != int(cache[image_id]["baseline_visual"]):
                raise SystemExit(f"{image_id}: visual cross-check failed")
            if joint != int(cache[image_id]["prediction"]):
                raise SystemExit(f"{image_id}: A cache is not the joint scheme")
            n3 = light_only
            if image_id in n3_rows:
                n3 = int(n3_rows[image_id]["candidate_prediction"])
            elif visual == 1 and light_only == 0:
                raise SystemExit(f"{image_id}: protectable image missing from N3 rows")
            scheme_predictions["visual"][image_id] = visual
            scheme_predictions["hsv"][image_id] = hsv
            scheme_predictions["light"][image_id] = light_only
            scheme_predictions["n3"][image_id] = n3

        def weighted(image_id):
            ratio = labels[image_id]["weight_ratio"]
            return ratio[0] / ratio[1]

        group_result = {}
        for scheme in SCHEMES:
            pairs = [(labels[i]["fire_label"], scheme_predictions[scheme][i],
                      weighted(i)) for i in labels]
            plain = metrics([(truth, prediction, 1.0) for truth, prediction, _ in pairs])
            weighted_metrics = metrics(pairs)
            small = [i for i in labels if labels[i]["small_fire_label"] == 1]
            group_result[scheme] = {
                "unweighted": plain, "weighted": weighted_metrics,
                "small_hits": sum(1 for i in small if scheme_predictions[scheme][i] == 1),
                "small_total": len(small),
            }
        # N3 restored cases, split by label kind.
        restored = []
        for image_id, row in n3_rows.items():
            if row["source_group"] != group or row["candidate_prediction"] != 1:
                continue
            restored.append({
                "image_id": image_id,
                "truth": labels[image_id]["fire_label"],
                "small_fire_label": labels[image_id]["small_fire_label"],
                "color_group": labels[image_id].get("color_group"),
                "dataset": labels[image_id].get("dataset"),
                "light_attribution": labels[image_id].get("light_attribution"),
                "p_original": row["p_original"],
                "reason": row["reason"],
                "per_seed": row["per_seed"],
                "pair_detail": row["pair_detail"],
            })
        group_result["n3_restored"] = {
            "total": len(restored),
            "true_fire": sum(1 for item in restored if item["truth"] == 1),
            "false_positive": sum(1 for item in restored if item["truth"] == 0),
            "uncertain": sum(1 for item in restored
                             if item["truth"] not in (0, 1)),
            "small_fire": sum(1 for item in restored
                              if item["small_fire_label"] == 1),
            "cases": restored,
        }
        group_result["n3_not_restored"] = {
            "total": sum(1 for row in n3_rows.values()
                         if row["source_group"] == group and row["candidate_prediction"] == 0),
            "true_fire": sum(1 for row in n3_rows.values()
                             if row["source_group"] == group
                             and row["candidate_prediction"] == 0
                             and labels[row["image_id"]]["fire_label"] == 1),
        }
        group_result["breakdown"] = {}
        key = "color_group" if group == "historical_D" else "dataset"
        for value in sorted({str(labels[i].get(key)) for i in labels}):
            ids = [i for i in labels if str(labels[i].get(key)) == value]
            group_result["breakdown"][value] = {
                scheme: {
                    "n": len(ids),
                    "fires": sum(1 for i in ids if labels[i]["fire_label"] == 1),
                    "tp": sum(1 for i in ids if labels[i]["fire_label"] == 1
                              and scheme_predictions[scheme][i] == 1),
                    "fp": sum(1 for i in ids if labels[i]["fire_label"] == 0
                              and scheme_predictions[scheme][i] == 1),
                } for scheme in SCHEMES}
        result["schemes"][group] = group_result

        # Validation gate against the documented frozen numbers.
        expectations = {
            "historical_D": {
                "visual": {"tp": 52, "fp": 43, "fn": 5, "weighted_f1": 0.593514915693904},
                "hsv": {"tp": 52, "fp": 21, "fn": 5, "weighted_f1": 0.6787303470780184},
                "light": {"tp": 38, "fp": 36, "fn": 19, "weighted_f1": 0.49277925139994105},
            },
            "independent_49": {
                "visual": {"fp": 8, "fn": 0},
                "hsv": {"fp": 7, "fn": 5},
                "light": {"fp": 8, "fn": 4},
            },
        }[group]
        checks = []
        for scheme, expected in expectations.items():
            actual = group_result[scheme]
            for field, value in expected.items():
                if field == "weighted_f1":
                    got = actual["weighted"]["f1"]
                    ok = abs(got - value) < 5e-12
                else:
                    got = actual["unweighted"][field]
                    ok = abs(got - value) < 1e-9
                checks.append({"scheme": scheme, "field": field, "expected": value,
                               "actual": got, "pass": ok})
        result["validation"][group] = checks
        all_pass = all_pass and all(check["pass"] for check in checks)

    # Overlays for every protectable image.
    boxes_rows = {row["image_id"]: row for row in
                  read_jsonl(OUT / "C_N3三种子火焰框_20261124.jsonl")}
    written = []
    for image_id, row in sorted(n3_rows.items()):
        record = manifest[image_id]
        destination = OVERLAYS / f"protect_{image_id}.png"
        draw_overlay(record, boxes_rows[image_id], row["candidate_prediction"], destination)
        written.append(str(destination))
    result["overlays"] = written
    result["validation_pass"] = all_pass
    (OUT / "C_N3评估_20261124.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({
        "validation_pass": all_pass,
        "failed_checks": [check for group in result["validation"].values()
                          for check in group if not check["pass"]],
        "summary": {
            group: {scheme: {
                "tp": result["schemes"][group][scheme]["unweighted"]["tp"],
                "fp": result["schemes"][group][scheme]["unweighted"]["fp"],
                "fn": result["schemes"][group][scheme]["unweighted"]["fn"],
                "tn": result["schemes"][group][scheme]["unweighted"]["tn"],
                "f1": round(result["schemes"][group][scheme]["unweighted"]["f1"], 6),
                "weighted_f1": round(result["schemes"][group][scheme]["weighted"]["f1"], 6),
                "small": f"{result['schemes'][group][scheme]['small_hits']}/"
                         f"{result['schemes'][group][scheme]['small_total']}",
            } for scheme in SCHEMES}
            for group in result["schemes"]},
        "restored": {group: {k: v for k, v in result["schemes"][group]["n3_restored"].items()
                             if k != "cases"} for group in result["schemes"]},
    }, ensure_ascii=False, indent=1))
    if not all_pass:
        raise SystemExit("baseline validation failed; evaluation is not trustworthy")


if __name__ == "__main__":
    main()
