#!/usr/bin/env python3
"""Qwen2-VL Zero-shot Fire Detection Inference CLI (cloud entry point).

Reads a blind pool manifest, runs zero-shot VLM inference with every trick in
the book, and produces the JSON submission + per_image_scores.csv required by
the competition. Designed to run on a Linux cloud box (eg Compshare 4090).

TRICKS APPLIED (each is opt-in via CLI, composable):
  1. PROMPT ENSEMBLE     (5 prompts majority vote)
  2. MULTI-VIEW TILING   (4 quadrants + full, vote)
  3. LOGIT BIAS          (YES token +b, sweepable)
  4. SELF-CONSISTENCY    (temperature sampling, vote)

COMPOSITE STRATEGY (--mode composite):
  For each image: gather votes from all tricks, take majority vote. The
  composite vote is the submitted prediction. If you want any individual trick
  alone, pass --mode=ensemble|tiling|logit_bias|self_consistency.

Offline-only: run on boxes with Qwen2-VL-2B-Instruct snapshot already in cache.

EXIT CODE:
  0  on success (pool found, predictions written)
  1  usage / pool / model errors
"""
from __future__ import annotations
import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

from scripts.vlm_inference_engine import (
    PROMPTS, _YesBias, get_yes_token_ids, load_images, load_tiled,
    majority_vote, run_prompt,
)


def load_blind(manifest_path: Path, labels_path: Path, filter_split: str = ""):
    """Load manifest + labels; return rows + labels dict."""
    import json as _json
    raw = _json.loads(labels_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        labels = {e["file_name"]: int(e["label"]) for e in raw if "file_name" in e}
    else:
        labels = {fn: int(v) for fn, v in raw.items()}
    with open(manifest_path, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f)
                if r["file_name"] in labels and
                (not filter_split or r.get("split") == filter_split)]
    return rows, labels


def predict_composite(model, processor, images_dir: Path, filenames: list,
                      do_ensemble: bool = True, do_tiling: bool = True,
                      do_logit_bias: bool = True, do_selfcon: bool = True,
                      bias: float = 2.0, temperature: float = 0.7,
                      sample_k: int = 5, yes_ids=None, verbose: bool = False):
    """Apply all tricks, return list[{ filename, votes_per_trick, composite }]."""
    results = []
    t0 = time.time()
    # Pre-tile if requested.
    if do_tiling:
        tiled, expand = load_tiled(images_dir, filenames)
    else:
        tiled, expand = [], []
    for i, fn in enumerate(filenames):
        votes = []
        imgs = load_images(images_dir, [fn])
        if do_ensemble:
            for prompt in PROMPTS:
                r = run_prompt(model, processor, imgs, prompt)
                if r:
                    votes.append(r[0]["vote"])
        if do_tiling and expand[i] > 0:
            start = sum(expand[:i])
            my_tiles = tiled[start:start + expand[i]]
            for prompt in PROMPTS[:1]:  # tiling + 1 prompt is enough
                r = run_prompt(model, processor, my_tiles, prompt)
                votes += [x["vote"] for x in r]
        if do_logit_bias:
            yb = _YesBias(yes_ids, bias)
            r = run_prompt(model, processor, imgs, PROMPTS[0], logits_processor=yb)
            if r:
                votes.append(r[0]["vote"])
        if do_selfcon:
            for _ in range(sample_k):
                r = run_prompt(model, processor, imgs, PROMPTS[0],
                               temperature=temperature)
                if r:
                    votes.append(r[0]["vote"])
        composite = majority_vote(votes) if votes else 0
        results.append({"filename": fn, "composite": composite, "votes": votes})
        if (i + 1) % 10 == 0 or i == len(filenames) - 1:
            rate = (i + 1) / max(1e-6, time.time() - t0)
            eta = (len(filenames) - i - 1) / max(1e-6, rate)
            if verbose:
                print(f"  [{i+1}/{len(filenames)}] {rate:.2f} img/s, eta {eta:.0f}s",
                      file=sys.stderr)
    return results


def compute_metrics(preds: list, labels: dict):
    """Return {accuracy, precision, recall, f1, tp, fp, fn, tn, per_category}."""
    tp = fp = fn = tn = 0
    cats = {}
    for p in preds:
        fn_ = p["filename"]
        true = labels[fn_]
        pred = p["composite"]
        cat = p.get("category", "")
        if cat not in cats:
            cats[cat] = {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "n": 0}
        cats[cat]["n"] += 1
        if true == 1 and pred == 1:
            tp += 1; cats[cat]["tp"] += 1
        elif true == 0 and pred == 1:
            fp += 1; cats[cat]["fp"] += 1
        elif true == 1 and pred == 0:
            fn += 1; cats[cat]["fn"] += 1
        else:
            tn += 1; cats[cat]["tn"] += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    acc = (tp + tn) / max(1, tp + fp + fn + tn)
    for c in cats:
        s = cats[c]
        p_ = s["tp"] / (s["tp"] + s["fp"]) if (s["tp"] + s["fp"]) else 0.0
        r_ = s["tp"] / (s["tp"] + s["fn"]) if (s["tp"] + s["fn"]) else 0.0
        cats[c]["precision"] = p_
        cats[c]["recall"] = r_
        cats[c]["f1"] = 2 * p_ * r_ / (p_ + r_) if (p_ + r_) else 0.0
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "per_category": cats}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--images-dir", required=True, type=Path)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--labels", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--model", default="Qwen/Qwen2-VL-2B-Instruct")
    p.add_argument("--cache-dir", required=True, type=Path)
    p.add_argument("--filter-split", default="dev",
                   help="dev|lockbox|'' for all")
    p.add_argument("--mode", default="composite",
                   choices=["composite", "ensemble", "tiling", "logit_bias",
                            "self_consistency"],
                   help="Which trick(s) to apply.")
    p.add_argument("--bias", type=float, default=2.0,
                   help="Logit bias for YES token (logit_bias mode)")
    p.add_argument("--temperature", type=float, default=0.7,
                   help="Temperature for self_consistency mode")
    p.add_argument("--sample-k", type=int, default=5,
                   help="Samples per image in self_consistency mode")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-pixels", type=int, default=100_352)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    rows, labels = load_blind(args.manifest, args.labels, args.filter_split)
    if not rows:
        print("ERROR: no rows loaded (check manifest/labels/split)", file=sys.stderr)
        return 1
    print(f"Loaded {len(rows)} images ({args.filter_split or 'all'})", file=sys.stderr)

    print(f"Loading model {args.model}...", file=sys.stderr)
    processor = AutoProcessor.from_pretrained(
        args.model, cache_dir=args.cache_dir, trust_remote_code=True,
        use_fast=False)
    processor.image_processor.max_pixels = args.max_pixels
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map=args.device,
        trust_remote_code=True, cache_dir=args.cache_dir)
    model.eval()
    yes_ids = get_yes_token_ids(processor.tokenizer)

    do_enc = args.mode in ("composite", "ensemble")
    do_til = args.mode in ("composite", "tiling")
    do_log = args.mode in ("composite", "logit_bias")
    do_self = args.mode in ("composite", "self_consistency")

    filenames = [r["file_name"] for r in rows]
    preds = predict_composite(
        model, processor, args.images_dir, filenames,
        do_ensemble=do_enc, do_tiling=do_til, do_logit_bias=do_log,
        do_selfcon=do_self, bias=args.bias, temperature=args.temperature,
        sample_k=args.sample_k, yes_ids=yes_ids, verbose=args.verbose)

    # Enrich with category + compute metrics.
    meta = {r["file_name"]: r for r in rows}
    for p in preds:
        p["category"] = meta.get(p["filename"], {}).get("category", "")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    # 1) submission JSON (image -> 0/1)
    submission = {p["filename"]: p["composite"] for p in preds}
    sub_path = args.output_dir / "submission.json"
    sub_path.write_text(json.dumps(submission, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"wrote {sub_path}", file=sys.stderr)

    # 2) per_image_scores.csv
    csv_path = args.output_dir / "per_image_scores.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "filename", "true_label", "pred", "vote_count", "votes"])
        w.writeheader()
        for p in preds:
            w.writerow({
                "filename": p["filename"],
                "true_label": labels[p["filename"]],
                "pred": p["composite"],
                "vote_count": len(p["votes"]),
                "votes": str(p["votes"]),
            })
    print(f"wrote {csv_path}", file=sys.stderr)

    # 3) metrics (if labels available)
    m = compute_metrics(preds, labels)
    met_path = args.output_dir / "metrics.json"
    met_path.write_text(json.dumps(m, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"wrote {met_path}", file=sys.stderr)
    print(f"=== METRICS ===\naccuracy={m['accuracy']:.4f}  "
          f"precision={m['precision']:.4f}  recall={m['recall']:.4f}  "
          f"f1={m['f1']:.4f}  TP={m['tp']} FP={m['fp']} "
          f"FN={m['fn']} TN={m['tn']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
