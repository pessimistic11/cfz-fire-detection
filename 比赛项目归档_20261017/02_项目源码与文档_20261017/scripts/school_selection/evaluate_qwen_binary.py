"""Evaluate the base or source-isolated adapter with the training YES/NO contract."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from scripts.qwen2vl_lora_train_v2 import (
    PROMPT_TEMPLATE, compute_eval_metrics, load_manifest, parse_binary_answer,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-pixels", type=int, default=51200)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"refuse non-empty output directory: {args.output_dir}")
    records = load_manifest(args.manifest)
    import torch
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    processor = AutoProcessor.from_pretrained(str(args.model), trust_remote_code=True, local_files_only=True, use_fast=False)
    processor.image_processor.max_pixels = args.max_pixels
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        str(args.model), trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, device_map=args.device,
    )
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=False)
    model.eval()
    predictions = []
    started = time.time()
    for index, record in enumerate(records, start=1):
        image_path = args.images_dir / record["file_name"]
        messages = [{"role": "user", "content": [
            {"type": "image", "image": str(image_path)},
            {"type": "text", "text": PROMPT_TEMPLATE},
        ]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[str(image_path)], padding=True, return_tensors="pt").to(model.device)
        one_started = time.perf_counter()
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        latency_ms = (time.perf_counter() - one_started) * 1000
        answer = processor.tokenizer.decode(generated[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        predictions.append({
            "file_name": record["file_name"], "true_label": int(record["label"]),
            "category": record.get("category", "unknown"), "pred": parse_binary_answer(answer),
            "raw_answer": answer, "latency_ms": latency_ms,
        })
        print(f"{index}/{len(records)} {record['file_name']} -> {answer}", flush=True)
    metrics = compute_eval_metrics(predictions)
    metrics.update({
        "model": str(args.model), "adapter": str(args.adapter) if args.adapter else None,
        "elapsed_seconds": time.time() - started,
        "mean_latency_ms": sum(row["latency_ms"] for row in predictions) / len(predictions),
        "specificity": metrics["tn"] / (metrics["tn"] + metrics["fp"]) if metrics["tn"] + metrics["fp"] else 0.0,
    })
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "predictions.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(predictions[0]))
        writer.writeheader(); writer.writerows(predictions)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
