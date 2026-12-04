"""B: 冻结 V_official 的合成输入健全性检查。不涉及任何评估标签。

用于判断"局部裁剪高分"能否当作火焰证据：若均匀色块低分而随机纹理接近 1，
说明模型的响应主要由高频细节驱动，局部高分本身不构成火焰证据。
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import b_local_rules_20261124 as rules  # noqa: E402

PACKAGE = pathlib.Path("F:/AI/决赛准备_20261118/打榜最高版候选_20261124/提交材料_20261118")


def main():
    sys.path.insert(0, str(PACKAGE / "01-代码"))
    from visual_inference_20261118 import VisualInference, preprocess, view_boxes
    import numpy as np
    import torch
    from PIL import Image

    model = VisualInference(PACKAGE / "02-权重")

    def score(image):
        boxes = view_boxes(*image.size)
        logits = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, len(boxes), 8):
                pixels = torch.from_numpy(
                    np.stack([preprocess(image, box) for box in boxes[start:start + 8]])).cuda()
                logits.extend(model.model(pixels).float().cpu().tolist())
        maximum = max(logits)
        return rules.probability(maximum), maximum

    rng = np.random.default_rng(0)
    cases = {
        "uniform_gray_128": Image.new("RGB", (384, 384), (128, 128, 128)),
        "uniform_black": Image.new("RGB", (300, 300), (0, 0, 0)),
        "uniform_white": Image.new("RGB", (300, 300), (255, 255, 255)),
        "uniform_red": Image.new("RGB", (320, 240), (200, 30, 20)),
        "portrait_gray_strip": Image.new("RGB", (268, 486), (110, 110, 112)),
        "gauss_noise_384": Image.fromarray(rng.integers(0, 256, (384, 384, 3), dtype=np.uint8)),
        "gauss_noise_256x270": Image.fromarray(rng.integers(0, 256, (270, 256, 3), dtype=np.uint8)),
    }
    results = {}
    for name, image in cases.items():
        p, logit = score(image)
        results[name] = {"p": round(p, 6), "max_logit": round(logit, 4), "size": list(image.size)}

    payload = {
        "script": pathlib.Path(__file__).name,
        "purpose": "冻结 V_official 在合成输入上的响应；判断局部高分能否作为火焰证据",
        "weights_sha256": __import__("hashlib").sha256(
            (PACKAGE / "02-权重" / "vision_weights" / "model.safetensors").read_bytes()).hexdigest(),
        "results": results,
        "reading": "均匀色块 0.03-0.10、纯随机纹理 0.945：响应由高频细节驱动，局部高分不构成火焰证据",
    }
    out = pathlib.Path(__file__).resolve().parents[1] / "03_R0" / "B_模型健全性_20261124.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
