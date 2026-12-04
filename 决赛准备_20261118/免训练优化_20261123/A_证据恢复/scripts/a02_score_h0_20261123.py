"""A02: frozen H0 baseline scorer for the 1,200-image leaderboard study.

Reuses the shipped, frozen H0 inference code (VisualInference) unchanged: same
weights, same 21 views, same 384 preprocessing, same BF16 autocast, same
per-image forward. Only addition: it records the raw max-view logit next to the
sigmoid score so downstream H1/H2 can apply sigmoid(logit(t0)+delta) exactly.
The sigmoid expression is copied verbatim from visual_inference_20261118.py, so
the score value is bit-identical to the official entry point.

Output: one JSON document with per-image id/split/path/hash, max_logit, score,
threshold decision, image size and per-image seconds; plus run-level hashes of
code, weights and config. JSONL journal is appended per image for crash safety.
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

H0_CODE_DIR = Path("F:/AI/决赛准备_20261118/提交材料_20261118/01-代码")
H0_WEIGHTS = Path("F:/AI/决赛准备_20261118/提交材料_20261118/02-权重")
OFFICIAL_THRESHOLD = 0.014730332884937525


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sigmoid_of_maximum(maximum):
    """Verbatim copy of the frozen official expression."""
    return 1 / (1 + math.exp(-maximum)) if maximum >= 0 else math.exp(maximum) / (1 + math.exp(maximum))


def load_visual_inference():
    sys.path.insert(0, str(H0_CODE_DIR))
    import visual_inference_20261118 as module
    return module.VisualInference


def build_recording_class(visual_inference):
    """Subclass that records the raw max-view logit; forward path is unchanged."""
    import numpy as np

    from visual_inference_20261118 import preprocess, view_boxes

    class RecordingVisualInference(visual_inference):
        """Same __init__, same forward; records the raw max-view logit."""

        last_max_logit = None
        last_logits = None

        def score(self, path):
            from PIL import Image, ImageOps

            with Image.open(path, formats=["JPEG", "PNG"]) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            boxes = view_boxes(*image.size)
            logits = []
            torch = self.torch
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for start in range(0, len(boxes), 8):
                    pixels = torch.from_numpy(
                        np.stack([preprocess(image, box) for box in boxes[start:start + 8]])
                    ).cuda()
                    logits.extend(self.model(pixels).float().cpu().tolist())
            if len(logits) != 21 or not all(math.isfinite(value) for value in logits):
                raise ValueError("视图分数无效")
            maximum = max(logits)
            self.last_logits = logits
            self.last_max_logit = maximum
            return sigmoid_of_maximum(maximum)

    return RecordingVisualInference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--study-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--journal", required=True)
    parser.add_argument("--ids-file", help="optional newline list of ids to restrict the run")
    parser.add_argument("--max-images", type=int, default=0)
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve(strict=True)
    study_root = Path(args.study_root).resolve(strict=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest["images"]

    if args.ids_file:
        wanted = [line.strip() for line in Path(args.ids_file).read_text(encoding="utf-8").splitlines()
                  if line.strip()]
        wanted_set = set(wanted)
        records = [item for item in records if item["id"] in wanted_set]
        missing = wanted_set - {item["id"] for item in records}
        if missing:
            raise SystemExit(f"ids not in manifest: {sorted(missing)[:5]}")
    if args.max_images:
        records = records[: args.max_images]

    journal = Path(args.journal)
    journal.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if journal.exists():
        for line in journal.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                done[item["id"]] = item

    VisualInference = load_visual_inference()
    Recording = build_recording_class(VisualInference)
    started = time.perf_counter()
    model = Recording(H0_WEIGHTS)
    init_seconds = time.perf_counter() - started
    if model.threshold != OFFICIAL_THRESHOLD:
        raise SystemExit("threshold mismatch")

    from PIL import Image, ImageOps

    results = []
    with journal.open("a", encoding="utf-8", newline="\n") as handle:
        for index, item in enumerate(records, start=1):
            if item["id"] in done:
                results.append(done[item["id"]])
                continue
            path = (study_root / item["path"]).resolve()
            t0 = time.perf_counter()
            score = model.score(path)
            elapsed = time.perf_counter() - t0
            with Image.open(path, formats=["JPEG", "PNG"]) as source:
                width, height = ImageOps.exif_transpose(source).size
            result = {
                "id": item["id"],
                "split": item["split"],
                "path": item["path"],
                "sha256": item["sha256"],
                "width": width,
                "height": height,
                "max_logit": model.last_max_logit,
                "score": score,
                "prediction_at_t0": int(score >= OFFICIAL_THRESHOLD),
                "seconds": round(elapsed, 4),
            }
            # cross-check: re-derived sigmoid equals the returned score bit-exactly
            if sigmoid_of_maximum(model.last_max_logit) != score:
                raise SystemExit(f"sigmoid reconstruction mismatch: {item['id']}")
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            results.append(result)
            if index % 50 == 0 or index == len(records):
                print(f"[{index}/{len(records)}] {item['id']} score={score:.10g} "
                      f"pred={result['prediction_at_t0']}", flush=True)

    total = len(results)
    forward_seconds = sum(r["seconds"] for r in results)
    payload = {
        "script": "a02_score_h0_20261123.py",
        "model_identity": "V_official (visual max-view sigmoid), frozen H0",
        "threshold": OFFICIAL_THRESHOLD,
        "recipe": "21 views, 384 preprocessing, BF16 autocast, batch 8, per-image independent",
        "manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
        "study_root": str(study_root),
        "code": {
            "visual_inference_20261118.py": sha256_file(H0_CODE_DIR / "visual_inference_20261118.py"),
            "predict_20261118.py": sha256_file(H0_CODE_DIR / "predict_20261118.py"),
            "a02_score_h0_20261123.py": sha256_file(Path(__file__).resolve()),
        },
        "weights": {
            "pack_config.json": sha256_file(H0_WEIGHTS / "pack_config.json"),
            "models/FINAL_VISUAL/last.pt": sha256_file(H0_WEIGHTS / "models/FINAL_VISUAL/last.pt"),
            "vision_weights/model.safetensors": sha256_file(H0_WEIGHTS / "vision_weights/model.safetensors"),
            "vision_weights/config.json": sha256_file(H0_WEIGHTS / "vision_weights/config.json"),
        },
        "environment": {
            "python": sys.version.split()[0],
            "torch": __import__("torch").__version__,
            "transformers": __import__("transformers").__version__,
            "cuda": __import__("torch").version.cuda,
            "gpu": __import__("torch").cuda.get_device_name(0),
        },
        "init_seconds": round(init_seconds, 3),
        "images": total,
        "forward_seconds_sum": round(forward_seconds, 3),
        "forward_seconds_mean": round(forward_seconds / total, 4) if total else None,
        "fire_at_t0": sum(r["prediction_at_t0"] for r in results),
        "peak_cuda_reserved_mib": round(model.peak_reserved_mib(), 1),
        "per_image": results,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in
                      ("images", "fire_at_t0", "forward_seconds_sum", "forward_seconds_mean",
                       "init_seconds", "peak_cuda_reserved_mib")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
