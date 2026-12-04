"""Qwen2-VL-2B LoRA fine-tuned model evaluation on the blind set.

This is the post-LoRA eval. It reuses `scripts.qwen2vl_zero_shot`'s
load_blind + parse_yes_no + metrics functions, but loads a LoRA adapter
on top of the base model and uses the LoRA-trained prompt template.

Output schema matches `qwen2vl_zero_shot.py` so the per-image CSV and
summary.json are directly comparable to the zero-shot baseline.

Usage:
    F:/AI/fire_yolo/Scripts/python.exe -u -m scripts.qwen2vl_lora_eval \\
        --lora-path F:/AI/fire_project/runs/qwen2vl_lora_v1_20260710/adapter \\
        --images-dir F:/AI/fire_project/datasets/blind_val_v1/images \\
        --labels F:/AI/fire_project/datasets/blind_val_v1/labels_image.json \\
        --manifest F:/AI/fire_project/datasets/blind_val_v1/manifest.csv \\
        --output-dir F:/AI/fire_project/runs/qwen2vl_lora_v1_eval_20260710 \\
        --model Qwen/Qwen2-VL-2B-Instruct \\
        --device cuda:0
"""
from __future__ import annotations
import os as _os
# Force offline BEFORE any transformers/peft import (project runs on a
# network-restricted host; do NOT fall back to huggingface.co at runtime).
_os.environ.setdefault("HF_HUB_OFFLINE", "1")
_os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from scripts.qwen2vl_zero_shot import load_blind, parse_yes_no, PROMPT as ZERO_SHOT_PROMPT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lora-path", required=True, type=Path,
                   help="Path to the LoRA adapter dir (output of qwen2vl_lora_train.py).")
    p.add_argument("--images-dir", required=True, type=Path)
    p.add_argument("--labels", required=True, type=Path)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--model", default="Qwen/Qwen2-VL-2B-Instruct",
                   help="Base model the LoRA was trained on top of.")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-new-tokens", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--filter-split", default="")
    p.add_argument("--cache-dir", default="F:/AI/hf_cache")
    p.add_argument("--prompt", default="",
                   help="Override the default prompt (otherwise uses the same one as zero-shot).")
    args = p.parse_args()

    import torch
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    from peft import PeftModel

    prompt = args.prompt or ZERO_SHOT_PROMPT

    print(f"Loading base model {args.model}...", file=sys.stderr)
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(
        args.model, cache_dir=args.cache_dir, trust_remote_code=True,
        use_fast=False,
    )
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map=args.device,
        trust_remote_code=True,
        cache_dir=args.cache_dir,
    )
    print(f"  base loaded in {time.time() - t0:.1f}s", file=sys.stderr)

    print(f"Loading LoRA adapter from {args.lora_path}...", file=sys.stderr)
    t0 = time.time()
    model = PeftModel.from_pretrained(model, str(args.lora_path))
    model.eval()
    print(f"  LoRA loaded in {time.time() - t0:.1f}s", file=sys.stderr)

    rows = load_blind(args.manifest, args.labels)
    if args.filter_split:
        rows = [r for r in rows if r.get("split") == args.filter_split]
    if args.limit:
        rows = rows[: args.limit]
    print(f"Scoring {len(rows)} images...", file=sys.stderr)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_image_path = args.output_dir / "per_image_scores.csv"
    summary_path = args.output_dir / "summary.json"

    predictions: list[dict] = []
    t0 = time.time()
    for i, r in enumerate(rows):
        img_path = args.images_dir / r["file_name"]
        if not img_path.exists():
            print(f"  [skip] {r['file_name']} not found", file=sys.stderr)
            continue
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": str(img_path)},
                {"type": "text", "text": prompt},
            ],
        }]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        inputs = processor(
            text=[text],
            images=[str(img_path)],
            padding=True,
            return_tensors="pt",
        ).to(args.device)
        with torch.no_grad():
            gen = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
            )
        new_tokens = gen[0][inputs["input_ids"].shape[1]:]
        answer = processor.tokenizer.decode(new_tokens, skip_special_tokens=True)
        pred = parse_yes_no(answer)
        predictions.append({
            "file_name": r["file_name"], "true_label": r["true_label"],
            "category": r["category"], "split": r.get("split", ""),
            "pred": pred, "raw_answer": answer.strip(),
        })
        if (i + 1) % 10 == 0 or i == len(rows) - 1:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed if elapsed else 0
            eta = (len(rows) - i - 1) / rate if rate else 0
            print(f"  [{i + 1}/{len(rows)}] {rate:.2f} img/s, eta {eta:.0f}s", file=sys.stderr)

    with open(per_image_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file_name", "true_label", "category", "split", "pred", "raw_answer"])
        w.writeheader()
        w.writerows(predictions)
    print(f"wrote {per_image_path}", file=sys.stderr)

    tp = fp = fn_ = tn = 0
    for p_ in predictions:
        if p_["true_label"] == 1 and p_["pred"] == 1: tp += 1
        elif p_["true_label"] == 0 and p_["pred"] == 1: fp += 1
        elif p_["true_label"] == 1 and p_["pred"] == 0: fn_ += 1
        else: tn += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn_) if (tp + fn_) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    cat_stats: dict[str, dict[str, int]] = {}
    for p_ in predictions:
        c = p_["category"] or "unknown"
        if c not in cat_stats:
            cat_stats[c] = {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "n": 0}
        cat_stats[c]["n"] += 1
        if p_["true_label"] == 1 and p_["pred"] == 1: cat_stats[c]["tp"] += 1
        elif p_["true_label"] == 0 and p_["pred"] == 1: cat_stats[c]["fp"] += 1
        elif p_["true_label"] == 1 and p_["pred"] == 0: cat_stats[c]["fn"] += 1
        else: cat_stats[c]["tn"] += 1
    per_cat_f1 = {}
    for c, s in cat_stats.items():
        p_ = s["tp"] / max(1, s["tp"] + s["fp"]) if (s["tp"] + s["fp"]) else 0.0
        r_ = s["tp"] / max(1, s["tp"] + s["fn"]) if (s["tp"] + s["fn"]) else 0.0
        per_cat_f1[c] = {
            "n": s["n"], "tp": s["tp"], "fp": s["fp"], "fn": s["fn"], "tn": s["tn"],
            "precision": p_, "recall": r_,
            "f1": 2 * p_ * r_ / (p_ + r_) if (p_ + r_) else 0.0,
        }

    summary = {
        "model": args.model,
        "lora_path": str(args.lora_path),
        "n_total": len(predictions),
        "tp": tp, "fp": fp, "fn": fn_, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1,
        "per_category": per_cat_f1,
        "decision_gate": (
            "F1 >= 0.92 -> primary submission candidate"
            if f1 >= 0.92
            else "0.85 <= F1 < 0.92 -> backup + compare InternVL2-2B"
            if f1 >= 0.85
            else "F1 < 0.85 -> cross-source data expansion + LoRA v2"
        ),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {summary_path}", file=sys.stderr)
    print()
    print(f"=== Qwen2-VL LoRA eval ===")
    print(f"  LoRA: {args.lora_path}")
    print(f"  N={len(predictions)}, F1={f1:.4f}, P={precision:.3f}, R={recall:.3f}, FP={fp}, FN={fn_}")
    print(f"  Decision: {summary['decision_gate']}")
    print()
    print("Per-category:")
    for c, s in sorted(per_cat_f1.items()):
        print(f"  {c:25s} n={s['n']:3d}  F1={s['f1']:.3f}  P={s['precision']:.2f}  R={s['recall']:.2f}  FP={s['fp']}  FN={s['fn']}")


if __name__ == "__main__":
    main()
