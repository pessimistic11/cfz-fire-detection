"""Compare archived and new GPU forward passes on official training images."""
import argparse
import json
import os
from pathlib import Path
import sys


WORK = Path(__file__).resolve().parent
PACKAGE = WORK / "提交材料_20261118"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive-model-and-repro", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    replay = args.archive_model_and_repro.resolve(strict=True)
    weights = replay / "model/V_official"
    sys.path.insert(0, str(weights / "code"))
    sys.path.insert(0, str(PACKAGE / "01-代码"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import torch
    from scripts.f1_candidate_delivery_20261007.predict import load_image, load_visual, score_visual, views_for
    from visual_inference_20261118 import VisualInference

    candidates = sorted(p for p in (replay / "data/official1100/images").iterdir()
                        if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(candidates) != 1100:
        raise ValueError("历史训练集工程锚点的成员数不匹配")
    samples = [candidates[index] for index in (0, 549, 1099)]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    old = load_visual(weights)
    archive_scores = []
    for path in samples:
        image = load_image(path)
        archive_scores.append(score_visual(old, image, views_for(image))["score"])
    del old
    torch.cuda.empty_cache()

    model = VisualInference(PACKAGE / "02-权重")
    current_scores = [model.score(path) for path in samples]
    evidence = {"pass": archive_scores == current_scores, "training_images": [p.name for p in samples],
                "archive_scores": archive_scores, "finals_scores": current_scores,
                "threshold": model.threshold, "gpu": torch.cuda.get_device_name(0),
                "torch": torch.__version__, "cuda": torch.version.cuda,
                "cudnn": torch.backends.cudnn.version(), "peak_reserved_mib": model.peak_reserved_mib()}
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(evidence, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(evidence, ensure_ascii=False), flush=True)
    if not evidence["pass"]:
        raise SystemExit("Archived/finals forward equivalence failed")


if __name__ == "__main__":
    main()
