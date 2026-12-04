"""Verify YOLO proposal crops with the canonical Qwen2-VL P0 prompt."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

from PIL import Image

try:
    from scripts.qwen2vl_zero_shot import PROMPT, parse_yes_no
except ModuleNotFoundError:  # Support direct ``python scripts/...py`` execution.
    from qwen2vl_zero_shot import PROMPT, parse_yes_no


CROP_STRICT_PROMPT = (
    "你是一个严格的火灾图像审核员。这是一张由检测器选出的局部裁剪图。\n"
    "请判断裁剪区域中是否存在真实可见的明火、火焰或火苗。\n"
    "烟雾、蒸汽、夕阳、灯光、反光、暖色物体和模糊橙色区域都不算明火。\n"
    "只有能看到真实火焰时回答 YES，否则回答 NO。只回答一个英文词。"
)


def batched(rows: list[dict], size: int):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def resolve_local_model(model: str, cache_dir: Path) -> Path:
    """Resolve a model id to a concrete local snapshot without network calls."""
    direct = Path(model)
    if direct.exists():
        return direct
    slug = "models--" + model.replace("/", "--")
    candidates = []
    for root in (cache_dir / slug / "snapshots", cache_dir / "hub" / slug / "snapshots"):
        if root.exists():
            candidates.extend(
                path for path in root.iterdir()
                if path.is_dir() and (path / "config.json").exists()
            )
    if not candidates:
        raise FileNotFoundError(
            f"No local snapshot for {model!r} under {cache_dir}. "
            "Download the model before running offline verification."
        )
    return max(candidates, key=lambda path: path.stat().st_mtime)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crop-manifest", required=True, type=Path)
    parser.add_argument("--output-csv", required=True, type=Path)
    parser.add_argument("--model", default="Qwen/Qwen2-VL-2B-Instruct")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--cache-dir", default="F:/AI/hf_cache")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-pixels", type=int, default=100352)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument(
        "--prompt-mode", choices=["canonical_p0", "crop_strict"],
        default="canonical_p0",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--summary-json", type=Path)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

    with args.crop_manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    existing_rows = []
    completed = set()
    if args.resume and args.output_csv.exists():
        with args.output_csv.open(encoding="utf-8-sig", newline="") as handle:
            existing_rows = list(csv.DictReader(handle))
        completed = {row["crop_name"] for row in existing_rows}
        rows = [row for row in rows if row["crop_name"] not in completed]
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        print("No remaining proposal crops to verify", file=sys.stderr)
        return 0

    model_path = resolve_local_model(args.model, Path(args.cache_dir))
    print(f"Loading {model_path} for {len(rows)} crops...", file=sys.stderr)
    processor = AutoProcessor.from_pretrained(
        str(model_path), cache_dir=args.cache_dir, trust_remote_code=True,
        local_files_only=True, use_fast=False,
    )
    processor.image_processor.max_pixels = args.max_pixels
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        str(model_path), cache_dir=args.cache_dir, trust_remote_code=True,
        local_files_only=True, dtype=torch.bfloat16,
        device_map=args.device,
    )
    if args.adapter:
        if not args.adapter.is_dir():
            raise FileNotFoundError(args.adapter)
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            model, str(args.adapter), is_trainable=False,
        )
    model.eval()
    prompt = PROMPT if args.prompt_mode == "canonical_p0" else CROP_STRICT_PROMPT

    output_fields = [
        "crop_name", "file_name", "proposal_conf", "context_scale",
        "prompt_mode", "pred", "raw_answer",
    ]
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_mode = "a" if existing_rows else "w"
    output_handle = args.output_csv.open(write_mode, encoding="utf-8-sig", newline="")
    writer = csv.DictWriter(output_handle, fieldnames=output_fields)
    if not existing_rows:
        writer.writeheader()
        output_handle.flush()

    new_count = 0
    new_positive = 0
    started = time.time()
    try:
        for batch_index, batch in enumerate(batched(rows, args.batch_size), start=1):
            images = [Image.open(row["crop_path"]).convert("RGB") for row in batch]
            texts = []
            for image in images:
                messages = [{"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ]}]
                texts.append(processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                ))
            inputs = processor(
                text=texts, images=images, padding=True, return_tensors="pt"
            ).to(model.device)
            with torch.no_grad():
                generated = model.generate(
                    **inputs, max_new_tokens=args.max_new_tokens, do_sample=False
                )
            prompt_length = inputs["input_ids"].shape[1]
            batch_rows = []
            for row, tokens in zip(batch, generated):
                raw = processor.tokenizer.decode(
                    tokens[prompt_length:], skip_special_tokens=True
                ).strip()
                pred = parse_yes_no(raw)
                batch_rows.append({
                    "crop_name": row["crop_name"],
                    "file_name": row["file_name"],
                    "proposal_conf": row["proposal_conf"],
                    "context_scale": row["context_scale"],
                    "prompt_mode": args.prompt_mode,
                    "pred": pred,
                    "raw_answer": raw,
                })
                new_count += 1
                new_positive += pred
            writer.writerows(batch_rows)
            output_handle.flush()
            for image in images:
                image.close()
            print(
                f"verified {min(batch_index * args.batch_size, len(rows))}/{len(rows)} crops",
                file=sys.stderr,
            )
    finally:
        output_handle.close()
    elapsed = time.time() - started
    summary = {
        "model": str(model_path),
        "adapter": str(args.adapter) if args.adapter else None,
        "prompt_mode": args.prompt_mode,
        "max_pixels": args.max_pixels,
        "batch_size": args.batch_size,
        "new_count": new_count,
        "new_positive": new_positive,
        "total_count": len(existing_rows) + new_count,
        "elapsed_seconds": elapsed,
        "crops_per_second": new_count / elapsed if elapsed else None,
    }
    if args.summary_json:
        if args.summary_json.exists():
            raise FileExistsError(f"refuse existing output: {args.summary_json}")
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(
        f"wrote {args.output_csv}; new={new_count} positive={new_positive} "
        f"total={len(existing_rows) + new_count} elapsed={elapsed:.1f}s",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
