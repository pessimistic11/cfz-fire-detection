"""Compare ignoring saved flame boxes with a fresh light-only detector prompt."""
import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "A"), str(ROOT / "B/01_脚本")]
import b_detector_20261124 as detector
from light_recheck import decide


PROMPT = "lamp. light bulb. vehicle headlight. window. doorway."
CONTROLS = "A/R1_b_handoff_01"
MODEL = ROOT / "B/00_模型缓存/GroundingDINO_tiny_a2bb814"
SETS = (
    ("historical_D", "A_D284_recheck.jsonl", "B/03_D组95/B_D组95", "C/historical_D",
     "F:/AI/离线火情规则研究_1200张_20261123"),
    ("independent_49", "A_C49_recheck.jsonl", "B/04_独立验证49/B_清单前向", "C/independent_01",
     ROOT / "C/independent_01"),
)
MODES = ("visual", "hsv", "joint", "ignore_saved_flame", "light_only_prompt")


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle]


def metrics(items, mode):
    matrix = dict(tp=0, fn=0, fp=0, tn=0)
    weighted = {name: Fraction(0) for name in matrix}
    fired = {key for key, row in items.items() if row[mode] == 1}
    for key, row in items.items():
        field = {(1, 1): "tp", (1, 0): "fn", (0, 1): "fp", (0, 0): "tn"}[row["truth"], row[mode]]
        matrix[field] += 1
        weighted[field] += Fraction(*row["weight"])
    def f1(m):
        return float(2*m["tp"]/(2*m["tp"]+m["fp"]+m["fn"]))
    return {**matrix, "f1": f1(matrix), "weighted_f1": f1(weighted),
            "small_hits": sum(items[key]["small"] == 1 and items[key]["truth"] == 1 for key in fired)}


def load_resume(folder, name):
    recovered = defaultdict(list)
    if folder is not None:
        file = folder / f"{name}_只查光源检测框_20261124.jsonl"
        if file.is_file():
            entries = file.read_text(encoding="utf-8").splitlines()
            for index, line in enumerate(entries):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if index != len(entries) - 1:
                        raise
                    break
                recovered[row["image_id"]].append(row)
    return recovered


def evaluate(model, entry, out, resume):
    name, evidence_name, b_prefix, label_root, image_root = entry
    evidence_file = ROOT / CONTROLS / evidence_name
    expected = load(ROOT / CONTROLS / "receipt.json")["sets"][name]["candidate_sha256"]
    if sha(evidence_file) != expected:
        raise ValueError(f"Frozen evidence changed: {name}")
    previous_file = ROOT / (b_prefix + "检测框_20261124.jsonl")
    previous_run = load(ROOT / (b_prefix + "回执_20261124.json"))
    if sha(previous_file) != previous_run["jsonl_sha256"]:
        raise ValueError(f"Frozen detector rows changed: {name}")
    label_file = ROOT / label_root / "private_labels/labels.jsonl"
    labels = {row["image_id"]: row for row in rows(label_file)}
    previous = defaultdict(list)
    for row in rows(previous_file):
        previous[row["image_id"]].append(row)
    evidence = rows(evidence_file)
    if set(previous) != set(labels) or set(labels) != {row["image_id"] for row in evidence}:
        raise ValueError("Groups have different members")

    results = {}
    detector_views = 0
    resumed_views = 0
    recovered = load_resume(resume, name)
    journal = (out / f"{name}_只查光源检测框_20261124.jsonl").open("x", encoding="utf-8")
    with journal:
        for image in evidence:
            key = image["image_id"]
            label = labels[key]
            old_boxes = previous[key]
            if label["image_sha256"] != image["image_sha256"] or any(
                item["image_sha256"] != image["image_sha256"] for item in old_boxes
            ):
                raise ValueError(f"Identity mismatch: {key}")
            if decide(image, old_boxes)["prediction"] != image["prediction"]:
                raise ValueError(f"Historical control changed: {key}")
            without_flame = [
                {**item, "detections": [d for d in item["detections"] if detector.normalize_label(d["text_label"]) != "flame"]}
                for item in old_boxes
            ]
            ignore = decide(image, without_flame)
            if image["baseline_visual"]:
                path = Path(image_root) / image["path"]
                if sha(path) != image["image_sha256"]:
                    raise ValueError(f"Image bytes changed: {key}")
                rgb = detector.load_rgb(path)
                views = [(old["view"], old["crop"]) for old in old_boxes]
                saved = recovered.get(key, [])
                identity_ok = all(row["image_sha256"] == image["image_sha256"] and row["status"] == "ok" for row in saved)
                if identity_ok and [(row["view"], row["crop"]) for row in saved] == views:
                    boxes = saved
                    resumed_views += len(boxes)
                else:
                    boxes = detector.run_image(model, rgb, views)
                    detector_views += len(boxes)
            else:
                boxes = old_boxes
            for row in boxes:
                if any(detector.normalize_label(d["text_label"]) == "flame" for d in row["detections"]):
                    raise ValueError("Unexpected flame label in light-only run")
                journal.write(json.dumps({"image_id": key, "image_sha256": image["image_sha256"], **row},
                                         ensure_ascii=False, allow_nan=False) + "\n")
            actual = decide(image, boxes)
            journal.flush()
            results[key] = {"truth": label["fire_label"], "weight": label["weight_ratio"],
                            "small": label["small_fire_label"], "visual": image["baseline_visual"],
                            "hsv": image["baseline_visual_hsv"], "joint": image["prediction"],
                            "ignore_saved_flame": ignore["prediction"], "light_only_prompt": actual["prediction"],
                            "light_only_reasons": actual["reasons"]}
    metrics_by_mode = {mode: metrics(results, mode) for mode in MODES}
    summary = {
        "members": len(results), "fresh_detector_views": detector_views,
        "resumed_detector_views": resumed_views, "detector_views_total": detector_views + resumed_views,
        "inputs": {str(path): sha(path) for path in (evidence_file, previous_file, label_file)},
        "metrics": metrics_by_mode,
        "changed_from_visual": {
            mode: [key for key, row in results.items() if row[mode] != row["visual"]]
            for mode in MODES if mode != "visual"
        },
        "rows": results,
    }
    print(name, json.dumps(metrics_by_mode, ensure_ascii=False), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "D/只查光源实测_20261124")
    parser.add_argument("--resume-from", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir()
    info = detector.binding(MODEL)
    model = detector.Detector(MODEL)
    model.prompt = PROMPT
    start = perf_counter()
    result = {"scope": "retrospective diagnostic; no deployment selection", "active_prompt": model.prompt,
              "saved_prompt": detector.PROMPT, "model_binding": info,
              "groups": {entry[0]: evaluate(model, entry, out, args.resume_from) for entry in SETS},
              "seconds": perf_counter() - start}
    with (out / "只查光源结果_20261124.json").open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
