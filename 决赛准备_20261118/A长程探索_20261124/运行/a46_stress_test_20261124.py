"""A46: controlled single-factor stress test on frozen anchors.

Each source image gets at most two pre-declared levels per factor:
    exposure  x1.5, x2.0   (clip to uint8)
    jpeg      q30, q15
    scale     0.5, 0.25    (area resize, no upscale)
    gray      luma replicated to RGB
For every variant: original 21-view score, whole-image low chroma, A1 entry, A1
compression and the 0.55 decision. Natural grayscale originals keep their identity;
transformed frames are listed separately.
"""
import importlib.util
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path("F:/AI/决赛准备_20261118")
LONG = ROOT / "A长程探索_20261124"
REPORT = LONG / "报告"
PACKAGE = ROOT / "打榜最高版候选_20261124/提交材料_20261118"
RULE = ROOT / "三路免训练实验_20261124/A_高光压缩/scripts/a20_highlight_rule_20261124.py"
MATRIX = LONG / "运行" / "a41_scheme_matrix_20261124.py"

HIST_FP = ["D063", "D373", "D375", "D424", "D562", "D680", "D685", "D701",
           "R036", "R077", "R131"]
HIST_TP = ["D057", "D070", "D076", "D021", "D028"]  # fire_label 1, p >= 0.55
FIRE_FLAME = ["M05", "M06", "M07", "M08", "M09"]
FIRE_C49 = ["C0015", "C0016", "C0017", "C0019", "C0021"]
CONTROL = ["M01", "M02", "M03", "M04", "P209"]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    matrix = load_module("a41", MATRIX)
    rule = matrix.load_rule()
    groups = {
        "study1200": matrix.load_group("study1200"),
        "ind49": matrix.load_group("ind49"),
        "new35": matrix.load_group("new35"),
        "batch12": matrix.load_group("batch12"),
        "probe01": matrix.load_group("probe01"),
    }
    index = {}
    for tag, (members, root, _) in groups.items():
        for member in members:
            index[(tag, member["id"])] = (member, root)

    selection = []
    for group, ids in (("study1200", HIST_FP), ("study1200", HIST_TP),
                       ("batch12", FIRE_FLAME), ("ind49", FIRE_C49),
                       ("new35", []), ("batch12", [])):
        for image_id in ids:
            if (group, image_id) in index:
                selection.append((group, image_id))
    selection += [("batch12", image_id) for image_id in ("M01", "M02", "M03", "M04")]
    selection = list(dict.fromkeys(selection))  # dedup, keep order
    print(f"{len(selection)} members selected", flush=True)

    sys.path.insert(0, str(PACKAGE / "01-代码"))
    from visual_inference_20261118 import VisualInference, preprocess, view_boxes
    import torch

    engine = VisualInference(PACKAGE / "02-权重")

    def score(image):
        boxes = view_boxes(*image.size)
        logits = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, len(boxes), 8):
                pixels = torch.from_numpy(np.stack(
                    [preprocess(image, box) for box in boxes[start:start + 8]])).cuda()
                logits.extend(engine.model(pixels).float().cpu().tolist())
        maximum = max(logits)
        p = (1 / (1 + math.exp(-maximum)) if maximum >= 0
             else math.exp(maximum) / (1 + math.exp(maximum)))
        return p, logits

    def variants(image):
        base = image.copy()
        array = np.asarray(base, dtype=np.float32)
        for gain in (1.5, 2.0):
            yield f"exposure_x{gain}", Image.fromarray(
                np.clip(array * gain, 0, 255).astype(np.uint8))
        for quality in (30, 15):
            buffer = io.BytesIO()
            base.save(buffer, format="JPEG", quality=quality)
            buffer.seek(0)
            yield f"jpeg_q{quality}", Image.open(buffer).convert("RGB")
        for factor in (0.5, 0.25):
            size = (max(1, round(base.size[0] * factor)), max(1, round(base.size[1] * factor)))
            yield f"scale_{factor}", base.resize(size, Image.BILINEAR)
        gray = np.asarray(base.convert("L"), dtype=np.uint8)
        yield "gray_luma", Image.fromarray(np.stack([gray] * 3, axis=2))

    rows = []
    for group, image_id in selection:
        member, root = index[(group, image_id)]
        source = root / member["path"]
        with Image.open(source, formats=["JPEG", "PNG"]) as handle:
            original = ImageOps.exif_transpose(handle).convert("RGB")
        p_original, _ = score(original)
        low_original = rule.low_chroma_fraction(original)
        rows.append({"member": image_id, "group": group, "variant": "original",
                     "p": p_original, "low_chroma": low_original,
                     "entry": int(p_original >= 0.90 and low_original >= 0.98),
                     "p_compressed": None, "decision": int(p_original >= 0.55),
                     "fire": member["fire_label"], "small_fire": member["small_fire_label"]})
        for name, variant in variants(original):
            p_v, _ = score(variant)
            low_v = rule.low_chroma_fraction(variant)
            entered = int(p_v >= 0.90 and low_v >= 0.98)
            p_after = None
            if entered:
                compressed, _ = rule.tonemap(variant)
                p_after, _ = score(compressed)
            rows.append({"member": image_id, "group": group, "variant": name,
                         "p": p_v, "low_chroma": low_v, "entry": entered,
                         "p_compressed": p_after,
                         "decision": int((p_after if p_after is not None else p_v) >= 0.55),
                         "fire": member["fire_label"],
                         "small_fire": member["small_fire_label"]})
        print(f"  {group}/{image_id} done", flush=True)

    REPORT.mkdir(parents=True, exist_ok=True)
    tsv = REPORT / "A_压力测试_20261124.tsv"
    columns = ["member", "group", "variant", "fire", "small_fire", "p", "low_chroma",
               "entry", "p_compressed", "decision"]
    with tsv.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("\t".join(columns) + "\n")
        for row in rows:
            handle.write("\t".join("" if row[c] is None else
                                   (f"{row[c]:.6f}" if isinstance(row[c], float) else str(row[c]))
                                   for c in columns) + "\n")

    factors = {}
    for row in rows:
        if row["variant"] == "original":
            continue
        factor = row["variant"].split("_")[0]
        stats = factors.setdefault(factor, {"runs": 0, "entry": 0, "lost_fire": 0,
                                            "gained_fp": 0, "baseline_lost": 0})
        stats["runs"] += 1
        stats["entry"] += row["entry"]
        if row["fire"] == 1 and row["decision"] == 0:
            stats["lost_fire"] += 1
        if row["fire"] == 0 and row["decision"] == 1:
            stats["gained_fp"] += 1
    receipt = {
        "script": "a46_stress_test_20261124.py",
        "members": len(selection),
        "rows": len(rows),
        "factors": factors,
        "note": "single-factor transforms only; natural grayscale originals are not included "
                "as transformed frames",
        "member_list": selection,
    }
    (REPORT / "A_压力测试回执_20261124.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(factors, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
