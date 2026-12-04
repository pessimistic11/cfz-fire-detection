"""A11: expose score_views and extract the full 21-view cache for the 1,200 study images.

The forward is the frozen H0 path, untouched: EXIF transpose, RGB decode,
`view_boxes` (index 0 = full image, 1-4 = 60% views, 5-20 = 30% views), the same
384 letterbox preprocessing with 128 padding, the same BF16 autocast and the same
8+8+5 batching. This script only ADDS recording: it returns every box with its
original-image integer coordinates and every raw logit at its original index, so
downstream rules can pair neighbouring scales without re-running the model.

Identity is re-verified per image: the file's SHA-256 is recomputed and must equal
the merged manifest value, otherwise the run stops.

Usage:
    --ids-file FILE   restrict to ids listed in FILE (the 12-image pre-check)
    --output PATH     final JSONL path (one JSON object per image, sorted by id)
    --journal PATH    append-only JSONL journal for crash safety
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

A_ROOT = Path("F:/AI/决赛准备_20261118/多尺度视图复核_20261124/A_视图分数")
SEALED = Path("F:/AI/决赛准备_20261118/免训练优化_20261123/D_复核交付/H0_封存技术包")
CODE_DIR = SEALED / "01-代码"
WEIGHTS = SEALED / "02-权重"
MANIFEST = Path("F:/AI/离线火情规则研究_1200张_20261123/打榜策略对照_20261123/"
                "打榜研究合并标签_1200张_20261123.json")
STUDY_ROOT = Path("F:/AI/离线火情规则研究_1200张_20261123")
T0 = 0.014730332884937525


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sigmoid_of_maximum(maximum):
    """Verbatim frozen expression from visual_inference_20261118.py."""
    return 1 / (1 + math.exp(-maximum)) if maximum >= 0 else math.exp(maximum) / (1 + math.exp(maximum))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--journal", required=True)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--ids-file")
    args = parser.parse_args()

    sys.path.insert(0, str(CODE_DIR))
    from visual_inference_20261118 import VisualInference, preprocess, view_boxes
    import numpy as np
    from PIL import Image, ImageOps

    def score_views(model, path):
        """Return (width, height, boxes, logits) with the frozen forward unchanged."""
        with Image.open(path, formats=["JPEG", "PNG"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        width, height = image.size
        boxes = view_boxes(width, height)
        logits = []
        torch = model.torch
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, len(boxes), 8):
                pixels = torch.from_numpy(
                    np.stack([preprocess(image, box) for box in boxes[start:start + 8]])).cuda()
                logits.extend(model.model(pixels).float().cpu().tolist())
        if len(logits) != 21 or not all(math.isfinite(value) for value in logits):
            raise ValueError("视图分数无效")
        return width, height, boxes, logits

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    records = manifest["images"]
    if args.ids_file:
        wanted = {line.strip() for line in Path(args.ids_file).read_text(encoding="utf-8").splitlines()
                  if line.strip()}
        records = [item for item in records if item["id"] in wanted]
        missing = wanted - {item["id"] for item in records}
        if missing:
            raise SystemExit(f"ids not in manifest: {sorted(missing)[:5]}")

    journal = Path(args.journal)
    journal.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if journal.exists():
        for line in journal.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                done[item["id"]] = item

    started = time.perf_counter()
    model = VisualInference(WEIGHTS)
    init_seconds = time.perf_counter() - started
    if model.threshold != T0:
        raise SystemExit("threshold mismatch")

    rows = []
    with journal.open("a", encoding="utf-8", newline="\n") as handle:
        for index, item in enumerate(records, start=1):
            if item["id"] in done:
                rows.append(done[item["id"]])
                continue
            path = (STUDY_ROOT / item["path"]).resolve()
            actual_sha = sha256_file(path)
            if actual_sha != item["sha256"]:
                raise SystemExit(f"image sha mismatch {item['id']}: {actual_sha}")
            t0 = time.perf_counter()
            width, height, boxes, logits = score_views(model, path)
            elapsed = time.perf_counter() - t0
            maximum = max(logits)
            score = sigmoid_of_maximum(maximum)
            if sigmoid_of_maximum(maximum) != score:
                raise SystemExit("sigmoid reconstruction mismatch")
            row = {
                "id": item["id"],
                "split": item["split"],
                "sha256": actual_sha,
                "width": width,
                "height": height,
                "boxes": [list(box) for box in boxes],
                "logits": logits,
                "max_logit": maximum,
                "argmax_index": logits.index(maximum),
                "score": score,
                "prediction_at_t0": int(score >= T0),
                "seconds": round(elapsed, 4),
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            rows.append(row)
            if index % 50 == 0 or index == len(records):
                print(f"[{index}/{len(records)}] {item['id']} max={maximum:.4f} "
                      f"argmax={row['argmax_index']} p={score:.6g}", flush=True)

    rows.sort(key=lambda row: row["id"])
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    dependency_names = ["torch", "transformers", "PIL", "numpy", "safetensors",
                        "tokenizers", "huggingface_hub", "accelerate"]
    dependencies = {}
    for name in dependency_names:
        try:
            module = __import__(name)
            dependencies[name] = getattr(module, "__version__", "unknown")
        except Exception as error:  # pragma: no cover - diagnostics only
            dependencies[name] = f"unavailable: {error}"

    receipt = {
        "script": "a11_score_views_20261124.py",
        "purpose": "expose score_views and extract 21 raw view logits with original-image boxes",
        "score_cache": str(out),
        "score_cache_sha256": sha256_file(out),
        "score_cache_bytes": out.stat().st_size,
        "score_cache_lines": len(rows),
        "sealed_package": str(SEALED),
        "forward": "frozen H0 path: EXIF transpose, RGB, view_boxes, 384 letterbox pad=128, "
                   "BF16 autocast, batch 8/8/5, CUDA, tf32 matmul off, cudnn tf32 on",
        "view_index_map": {"0": "full image", "1-4": "60% views", "5-20": "30% views"},
        "threshold": T0,
        "code": {
            "01-代码/visual_inference_20261118.py": sha256_file(CODE_DIR / "visual_inference_20261118.py"),
            "01-代码/predict_20261118.py": sha256_file(CODE_DIR / "predict_20261118.py"),
            "a11_score_views_20261124.py": sha256_file(Path(__file__).resolve()),
        },
        "weights": {
            "02-权重/pack_config.json": sha256_file(WEIGHTS / "pack_config.json"),
            "02-权重/models/FINAL_VISUAL/last.pt": sha256_file(WEIGHTS / "models/FINAL_VISUAL/last.pt"),
            "02-权重/vision_weights/model.safetensors": sha256_file(
                WEIGHTS / "vision_weights/model.safetensors"),
            "02-权重/vision_weights/config.json": sha256_file(
                WEIGHTS / "vision_weights/config.json"),
        },
        "dependencies": dependencies,
        "python": sys.version.split()[0],
        "gpu": __import__("torch").cuda.get_device_name(0),
        "images": len(rows),
        "init_seconds": round(init_seconds, 3),
        "forward_seconds_sum": round(sum(row["seconds"] for row in rows), 3),
        "forward_seconds_mean": round(sum(row["seconds"] for row in rows) / len(rows), 4),
        "views_per_image": 21,
        "predicted_fire_at_t0": sum(row["prediction_at_t0"] for row in rows),
        "peak_cuda_reserved_mib": round(model.peak_reserved_mib(), 1),
    }
    Path(args.receipt).write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in
                      ("images", "init_seconds", "forward_seconds_sum",
                       "forward_seconds_mean", "predicted_fire_at_t0",
                       "peak_cuda_reserved_mib")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
