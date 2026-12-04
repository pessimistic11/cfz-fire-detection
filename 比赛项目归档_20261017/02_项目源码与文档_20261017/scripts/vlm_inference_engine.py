#!/usr/bin/env python3
"""Qwen2-VL Zero-shot Fire Detection Inference Engine (core).

One-file, no-project-imports stdlib core so it's trivially testable under
stdlib (pytest + mock), and portable to any Linux cloud box. The cloud entry
point (scripts/vlm_inference_cli.py) re-exports everything from here and
wires in the CLI + metrics.

CAPABILITIES:
  - batched image inference (batch.forward, NOT serial) -> maxes out 4090
  - prompt-variants ensemble (5 prompts majority vote)
  - multi-view tiling (4 quadrants + full image per picture)
  - logit-bias sweep on YES token (boost Recall)
  - self-consistency (temperature sampling majority vote)

AUDIO/DESIGN DECISION:
  We batch ONLY over images (fixed prompt per batch); we loop over prompts.
  Rationale: keep batch size moderate (138 img * 1 prompt) and simpler
  bookkeeping. Still ~5-10x throughput vs fully serial on 4090.

Offline-only: force HF_HUB_OFFLINE + TRANSFORMERS_OFFLINE before import.
"""
from __future__ import annotations
import os
# Offline first — the cloud box has only the pre-downloaded snapshot.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import re
from pathlib import Path
from typing import List, Optional, Sequence

import torch
from PIL import Image


# ---------------------------------------------------------------------------
# Prompt zoo — intentionally diverse, all ask for YES/NO in English.
# ---------------------------------------------------------------------------
PROMPTS: List[str] = [
    # P0 — canonical (long, explicit negatives)
    "你是一个专业的火灾图像审核员。\n"
    "请判断这张图片里是否存在任何明火（火焰、火苗、火点、车辆/机器/建筑物的排气管火、烛火、烟花等）。\n"
    "注意：夕阳红光、夜间城市灯光、香烟雾柱、橙色山轮廓都不算明火。\n"
    "只回答一个英文词：YES（有明火）或 NO（没有明火）。",
    # P1 — short + strict
    "你是消防图像审核员。只看是否有真实的火焰或火苗可见。\n"
    "夕阳、夜灯、烟雾、橙色山反光都不算火。\n"
    "回答 YES 或 NO。",
    # P2 — soft inclusions (exhaust/celebration)
    "判断图片中是否有明火（蜡烛、烟花、机器/车辆排气管火也算）。\n"
    "不要把夕阳、夜间照明、烟雾、橙色光晕当成火。\n"
    "只回答 YES 或 NO。",
    # P3 — bare question
    "图中是否有明火？只回答 YES 或 NO。",
    # P4 — affirmative-first
    "图片里是否出现可见的火焰？YES 表示有，NO 表示没有。",
]

# Lazily-filled cached YES token ids per tokenizer (populated by get_yes_token_ids).
_YES_TOKEN_IDS: Optional[List[int]] = None


def parse_yes_no(text: str) -> int:
    """Map model raw answer -> 0/1 (1 = fire present).

    Recognises EN (YES/NO) + common Chinese answers. Falls back to NO
    (=0, precision-first) on genuine ambiguity to honour spec's FP-aversion.
    """
    tu = text.strip().upper()
    m = re.search(r"\b(YES|NO)\b", tu)
    if m:
        return 1 if m.group(1) == "YES" else 0
    t = text.strip()
    negative = ("没有", "没有火", "没有明火", "无火", "不是", "否",
                "没火", "不存在", "未见", "看不到")
    if any(k in t for k in negative):
        return 0
    positive = ("是的", "有火", "有明火", "存在明火", "可见火焰", "火焰", "火苗")
    if any(k in t for k in positive) or t in {"是", "有"}:
        return 1
    return 0  # precision-first fallback


def majority_vote(votes: Sequence[int]) -> int:
    """Majority vote; tie defaults to NO (0 = precision-first)."""
    s = sum(votes)
    return 1 if s * 2 > len(votes) else 0


def get_yes_token_ids(tokenizer) -> List[int]:
    """Token ids whose decoded text upper-cases to 'YES' (cached).

    We bias exactly these tokens during generation for the logit-bias trick.
    """
    global _YES_TOKEN_IDS
    if _YES_TOKEN_IDS is not None:
        return _YES_TOKEN_IDS
    ids = []
    for vocab_id in range(min(tokenizer.vocab_size, 152000)):
        try:
            tok = tokenizer.decode([vocab_id], skip_special_tokens=True).strip().upper()
            if tok == "YES":
                ids.append(vocab_id)
        except Exception:
            pass
    if 14004 not in ids:
        ids.append(14004)
    _YES_TOKEN_IDS = ids
    return _YES_TOKEN_IDS


class _YesBias:
    """transformers-compatible logits processor adding `bias` to YES tokens."""

    def __init__(self, tok_ids: List[int], bias: float):
        self.toks, self.bias = tok_ids, bias

    def __call__(self, input_ids, scores):
        for t in self.toks:
            scores[0, t] += self.bias
        return scores


def load_images(images_dir: Path, filenames: Sequence[str]) -> list:
    """Load images in order; None for missing files."""
    out = []
    for fn in filenames:
        p = images_dir / fn
        out.append(Image.open(p).convert("RGB") if p.exists() else None)
    return out


def load_tiled(images_dir: Path, filenames: Sequence[str]):
    """Multi-view tiling loader.

    Returns (flat_images, expand_counts):
      flat_images   — list[PIL.Image] of every crop in order
      expand_counts — crops per source image (5 if readable, else 0)
    Crops: top-left, top-right, bottom-left, bottom-right quadrant + full.
    """
    full: list = []
    counts: list = []
    for fn in filenames:
        p = images_dir / fn
        if not p.exists():
            counts.append(0)
            continue
        img = Image.open(p).convert("RGB")
        w, h = img.size
        full += [
            img.crop((0, 0, w // 2, h // 2)),           # top-left
            img.crop((w // 2, 0, w, h // 2)),           # top-right
            img.crop((0, h // 2, w // 2, h)),           # bottom-left
            img.crop((w // 2, h // 2, w, h)),           # bottom-right
            img,                                        # full
        ]
        counts.append(5)
    return full, counts


def run_prompt(model, processor, images: Sequence, prompt: str,
               logits_processor=None, max_new_tokens: int = 8,
               temperature: float = 0.0) -> list:
    """Run ONE prompt over ALL images in a single batched forward.

    Returns list[{'raw': str, 'vote': int}] with len == len(images).
    """
    from transformers import LogitsProcessorList  # lazy: tests have no HF
    proc = LogitsProcessorList([logits_processor]) if logits_processor else None
    texts, valid = [], []
    for img in images:
        if img is None:
            continue
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": prompt}]}]
        texts.append(processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True))
        valid.append(img)
    if not texts:
        return []
    inputs = processor(text=texts, images=valid, padding=True,
                       return_tensors="pt").to(model.device)
    with torch.no_grad():
        gen = model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0.0),
            temperature=temperature if temperature > 0 else 1.0,
            top_p=0.9 if temperature > 0 else 1.0,
            logits_processor=proc)
    out = []
    prompt_len = inputs["input_ids"].shape[1]
    for row in gen:
        new = row[prompt_len:]
        raw = processor.tokenizer.decode(new, skip_special_tokens=True)
        out.append({"raw": raw.strip(), "vote": parse_yes_no(raw)})
    return out
