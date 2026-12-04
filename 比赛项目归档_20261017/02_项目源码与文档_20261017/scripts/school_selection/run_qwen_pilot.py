"""Run the registered base Qwen2-VL verifier on B3 or B4 pilot inputs."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from PIL import Image

from scripts.school_selection.core import parse_qwen_json


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def best_box(row: dict, mode: str) -> dict | None:
    groups = [row["fresh_global"]]
    if mode == "B4":
        groups.append(row["tiles"])
    boxes = [box for group in groups for seed in group.values() for box in seed["boxes"]]
    return max(boxes, key=lambda box: float(box["confidence"]), default=None)


def context_crop(image: Image.Image, box: dict | None, scale: float) -> Image.Image | None:
    if box is None:
        return None
    x1, y1, x2, y2 = map(float, box["xyxy"])
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    width, height = max(2.0, (x2 - x1) * scale), max(2.0, (y2 - y1) * scale)
    crop = (max(0, int(cx - width / 2)), max(0, int(cy - height / 2)), min(image.width, int(cx + width / 2)), min(image.height, int(cy + height / 2)))
    return image.crop(crop)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yolo-jsonl", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=["B3", "B4"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refuse existing output: {args.output}")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    rows = [row for row in load_jsonl(args.yolo_jsonl) if row["uncertainty_reason"]]
    if args.limit:
        rows = rows[:args.limit]

    import torch
    from transformers import AutoProcessor
    try:
        from transformers import Qwen2VLForConditionalGeneration as ModelClass
    except ImportError:
        from transformers import AutoModelForImageTextToText as ModelClass

    processor = AutoProcessor.from_pretrained(str(args.model), trust_remote_code=True, local_files_only=True, use_fast=False)
    if hasattr(processor, "image_processor"):
        processor.image_processor.max_pixels = int(config["max_pixels"])
    model = ModelClass.from_pretrained(
        str(args.model), trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, device_map="auto",
    )
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=False)
    model.eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(rows, start=1):
            with Image.open(args.image_dir / row["file_name"]) as opened:
                full = opened.convert("RGB")
                crop = context_crop(full, best_box(row, args.mode), float(config["crop_context_scale"]))
                content = [{"type": "image", "image": full}]
                if crop is not None:
                    content.append({"type": "image", "image": crop})
                content.append({"type": "text", "text": config["prompt"]})
                messages = [{"role": "user", "content": content}]
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                images = [full] + ([crop] if crop is not None else [])
                inputs = processor(text=[text], images=images, padding=True, return_tensors="pt").to(model.device)
                started = time.perf_counter()
                with torch.inference_mode():
                    generated = model.generate(
                        **inputs,
                        max_new_tokens=int(config["max_new_tokens"]),
                        do_sample=False,
                    )
                latency = (time.perf_counter() - started) * 1000
                prompt_length = inputs["input_ids"].shape[1]
                raw = processor.batch_decode(generated[:, prompt_length:], skip_special_tokens=True)[0].strip()
                parsed = None
                error = None
                try:
                    parsed = parse_qwen_json(raw)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                result = {
                    "file_name": row["file_name"], "mode": args.mode,
                    "qwen_triggered": True, "qwen_raw": raw, "qwen_parsed": parsed,
                    "parse_error": error, "latency_ms": latency,
                }
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()
            print(f"{args.mode} {index}/{len(rows)} {row['file_name']} parsed={parsed is not None}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
