"""Qwen2-VL zero-shot image-level fire classification on a blind set.

Reads the blind manifest.csv + labels_image.json, runs the model on each
image, and outputs a per_image_scores.csv + a summary F1/precision/recall.

The output schema is intentionally aligned with `evaluate_blind_image_level.py`
so the result can be compared apples-to-apples with the YOLO baselines.

The decision gate is intentionally the one the user picked:
  - F1 >= 0.75 -> invest in LoRA fine-tuning
  - 0.65 <= F1 < 0.75 -> write a 1-page analysis, stop
  - F1 < 0.65 -> stop completely

Usage:
    F:/AI/fire_yolo/Scripts/python.exe -u -m scripts.qwen2vl_zero_shot \\
        --images-dir F:/AI/fire_project/datasets/blind_val_v1/images \\
        --labels F:/AI/fire_project/datasets/blind_val_v1/labels_image.json \\
        --manifest F:/AI/fire_project/datasets/blind_val_v1/manifest.csv \\
        --output-dir F:/AI/fire_project/runs/qwen2vl_zero_shot_20260709 \\
        --model Qwen/Qwen2-VL-2B-Instruct \\
        --device cuda:0
"""
from __future__ import annotations
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

PROMPT = (
    "你是一个专业的火灾图像审核员。\n"
    "请判断这张图片里是否存在任何明火（火焰、火苗、火点、车辆/机器/建筑物的排气管火、烛火、烟花等）。\n"
    "注意：夕阳红光、夜间城市灯光、香烟雾柱、橙色山轮廓都不算明火。\n"
    "只回答一个英文词：YES（有明火）或 NO（没有明火）。"
)


def parse_yes_no(text: str) -> int:
    """Map model text answer to binary 1/0. 1 = fire, 0 = non-fire.

    Multi-language: recognizes English (YES/NO) and common Chinese answers.
    Falls back to NO on genuine ambiguity
    (preserves precision per the spec's preference for low FP).
    """
    t = text.strip()
    tu = t.upper()
    m = re.search(r"\b(YES|NO)\b", tu)
    if m:
        return 1 if m.group(1) == "YES" else 0
    negative = ("没有", "没有火", "没有明火", "无火", "不是", "否",
                "没火", "不存在", "未见", "看不到")
    if any(k in t for k in negative):
        return 0
    positive = ("是的", "有火", "有明火", "存在明火", "可见火焰", "火焰", "火苗")
    if any(k in t for k in positive) or t in {"是", "有"}:
        return 1
    print(f"  [warn] could not parse YES/NO from: {text[:80]!r}", file=sys.stderr)
    return 0


def load_blind(manifest_path: Path, labels_path: Path) -> list[dict]:
    raw = json.loads(labels_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        labels = {e["file_name"]: int(e["label"]) for e in raw if "file_name" in e}
    else:
        labels = {fn: int(v) for fn, v in raw.items()}
    rows = []
    with open(manifest_path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            fn = r["file_name"]
            if fn not in labels:
                continue
            rows.append({
                "file_name": fn,
                "true_label": labels[fn],
                "category": r.get("category", ""),
                "split": r.get("split", ""),
            })
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images-dir", required=True, type=Path)
    p.add_argument("--labels", required=True, type=Path)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--model", default="Qwen/Qwen2-VL-2B-Instruct")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cache-dir", default="F:/AI/hf_cache")
    p.add_argument("--max-new-tokens", type=int, default=8)
    p.add_argument("--limit", type=int, default=0,
                   help="If >0, only process this many rows (debugging).")
    p.add_argument("--yes-bias", type=float, default=0.0,
                   help="Add logit bias to YES token (>0 boosts recall at cost of precision).")
    p.add_argument("--filter-split", default="",
                   help="If set, only process rows with this split value (e.g. 'dev').")
    args = p.parse_args()

    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    import torch

    print(f"Loading {args.model} on {args.device}...", file=sys.stderr)
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(
        args.model, trust_remote_code=True,
        cache_dir=args.cache_dir,
        use_fast=False,
    )
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.model,
        dtype=torch.float16,
        device_map=args.device,
        trust_remote_code=True,
        cache_dir=args.cache_dir,
    )
    model.eval()
    print(f"  loaded in {time.time() - t0:.1f}s", file=sys.stderr)

    logits_processor = None
    if args.yes_bias > 0:
        yes_tok = processor.tokenizer.encode("YES", add_special_tokens=False)
        yes_id = yes_tok[0] if yes_tok else 14004

        class _YesBias:
            def __init__(self, tok, b):
                self.tok, self.b = tok, b
            def __call__(self, input_ids, scores):
                scores[0, self.tok] += self.b
                return scores
        from transformers import LogitsProcessorList
        logits_processor = LogitsProcessorList([_YesBias(yes_id, args.yes_bias)])
        print(f"  YES bias = +{args.yes_bias} (token {yes_id})", file=sys.stderr)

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
                {"type": "text", "text": PROMPT},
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
                logits_processor=logits_processor,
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
        "model": args.model, "n_total": len(predictions),
        "tp": tp, "fp": fp, "fn": fn_, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1,
        "per_category": per_cat_f1,
        "decision_gate": (
            "F1 >= 0.75 -> invest in LoRA fine-tuning"
            if f1 >= 0.75 else "0.65 <= F1 < 0.75 -> write a 1-page analysis, stop"
            if f1 >= 0.65 else "F1 < 0.65 -> stop completely"
        ),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {summary_path}", file=sys.stderr)
    print()
    print(f"=== Qwen2-VL Zero-shot ===")
    print(f"  N={len(predictions)}, F1={f1:.4f}, P={precision:.3f}, R={recall:.3f}, FP={fp}, FN={fn_}")
    print(f"  Decision: {summary['decision_gate']}")
    print()
    print("Per-category:")
    for c, s in sorted(per_cat_f1.items()):
        print(f"  {c:25s} n={s['n']:3d}  F1={s['f1']:.3f}  P={s['precision']:.2f}  R={s['recall']:.2f}  FP={s['fp']}  FN={s['fn']}")


if __name__ == "__main__":
    main()
