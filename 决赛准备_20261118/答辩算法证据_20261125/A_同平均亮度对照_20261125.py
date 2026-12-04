"""Fixed matched-mean control for A1 on visual-mechanism anchors."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GROUPS = {
    "study1200": ("D063", "D424", "D685", "D701", "D724", "D562"),
    "ind49": ("C0017", "C0034"),
    "new35": ("T004", "T013", "T014"),
    "probe01": ("P201", "P209"),
}


def nearest_mean_scale(rgb, target, gray):
    low, high = 0.0, 1.0
    best = (float("inf"), 1.0, rgb, float(gray(rgb).mean()))
    for _ in range(16):
        alpha = (low + high) / 2
        scaled = np.rint(rgb * np.float32(alpha)).astype(np.uint8)
        mean = float(gray(scaled).mean())
        error = abs(mean - target)
        if error < best[0]:
            best = (error, alpha, scaled, mean)
        if mean > target:
            high = alpha
        else:
            low = alpha
    return best


def main():
    sys.path.insert(0, str(ROOT / "A长程探索_20261124/运行"))
    import a41_scheme_matrix_20261124 as matrix

    output = HERE / "A_同平均亮度对照_20261125.json"
    if output.exists():
        raise FileExistsError(output)
    rule = matrix.load_rule()
    sys.path.insert(0, str(matrix.PACKAGE / "01-代码"))
    from visual_inference_20261118 import VisualInference, preprocess, view_boxes

    engine = VisualInference(matrix.PACKAGE / "02-权重")
    scorer = matrix.Scorer(engine, preprocess, view_boxes, torch)
    results = []
    for source, ids in GROUPS.items():
        members, source_root, group = matrix.load_group(source)
        by_id = {row["id"]: row for row in members}
        for case_id in ids:
            row = by_id[case_id]
            path = source_root / row["path"]
            if matrix.sha256_file(path) != row["sha256"]:
                raise ValueError(f"{case_id}: image hash mismatch")
            with Image.open(path) as image:
                original = ImageOps.exif_transpose(image).convert("RGB")
            if [list(box) for box in view_boxes(*original.size)] != row["boxes"]:
                raise ValueError(f"{case_id}: crop order mismatch")
            raw = scorer.score(original)
            if raw["logits"] != row["logits"]:
                raise ValueError(f"{case_id}: baseline logits differ from the archive")
            transformed, bright = rule.tonemap(original)
            rgb = np.asarray(original, dtype=np.uint8)
            tone_rgb = np.asarray(transformed, dtype=np.uint8)
            initial_mean = float(rule.gray_u8(rgb).mean())
            target_mean = float(rule.gray_u8(tone_rgb).mean())
            error, alpha, scaled, scaled_mean = nearest_mean_scale(rgb, target_mean, rule.gray_u8)
            if target_mean == initial_mean:
                error, alpha, scaled, scaled_mean = 0.0, 1.0, rgb, initial_mean
            toned, control = scorer.score(transformed), scorer.score(Image.fromarray(scaled))
            chroma = rule.low_chroma_fraction(original)
            outcome = {
                "id": case_id, "group": group, "image_path": str(path), "sha256": row["sha256"],
                "fire_label": row["fire_label"], "label_source": row["label_source"],
                "a1_entry": raw["score"] >= 0.90 and chroma >= 0.98,
                "low_chroma_fraction": chroma, "bright_fraction": bright,
                "raw_mean_luma": initial_mean, "a1_mean_luma": target_mean,
                "control_mean_luma": scaled_mean, "absolute_luma_mismatch": error,
                "control_alpha": alpha,
                "a1_changed_fraction": float(np.any(rgb != tone_rgb, axis=2).mean()),
                "control_changed_fraction": float(np.any(rgb != scaled, axis=2).mean()),
                "raw": raw, "a1_transform": toned, "equal_mean_control": control,
            }
            results.append(outcome)
            print(case_id, outcome["a1_entry"], *(round(x["score"], 5) for x in (raw, toned, control)),
                  round(error, 5), flush=True)
    weights = matrix.PACKAGE / "02-权重"
    sources = [Path(__file__), HERE / "实验口径_20261125.md", Path(matrix.__file__), matrix.RULE,
               matrix.PACKAGE / "01-代码/visual_inference_20261118.py",
               weights / "models/FINAL_VISUAL/last.pt", weights / "vision_weights/model.safetensors"]
    report = {
        "scope": "Selected mechanism cases. Original/A1 tone curve/global dimming. Not holdout.",
        "unique_forwards": scorer.forwards, "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "sources_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() if p == Path(__file__)
                           else matrix.sha256_file(p) for p in sources},
        "cases": results,
    }
    with output.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
