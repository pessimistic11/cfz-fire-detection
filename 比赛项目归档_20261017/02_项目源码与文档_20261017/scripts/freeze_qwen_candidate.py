"""Freeze a Qwen2-VL candidate snapshot for blind evaluation.

Distinct from `freeze_candidate.py` (which freezes YOLO candidates): this
script handles Qwen2-VL candidates with:
  - A base model path (e.g. Qwen/Qwen2-VL-2B-Instruct)
  - A LoRA adapter path (optional; for LoRA-fine-tuned candidates)
  - A prompt template (text + system message; not present in YOLO configs)
  - An eval pool (the same as YOLO freeze for protocol consistency)

The frozen YAML is the only input the blind-eval scripts accept, so we
keep the same discipline:
  1. Filename scheme: ``YYYYMMDD_HHMMSS_<name>.yaml``.
  2. Collision avoidance: append ``_v2``, ``_v3`` ... on duplicate.
  3. Output exposes original fields + freeze-time metadata
     (``frozen_at``, ``intended_use``, ``eval_pool``, ``prompt``,
     ``base_model``, ``lora_path``).

Usage:
    python -m scripts.freeze_qwen_candidate \\
        --name qwen2vl_lora_v1 \\
        --base-model Qwen/Qwen2-VL-2B-Instruct \\
        --lora-path F:/AI/fire_project/runs/qwen2vl_lora_v1_20260710/adapter \\
        --prompt-file /path/to/prompt.txt   # OR --prompt-string "..." \\
        --intended-use blind_lora_v1_first_run \\
        --eval-pool blind_val_v1_dev
"""
from __future__ import annotations
import argparse
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PROMPT = (
    "你是一个专业的火灾图像审核员。\n"
    "请判断这张图片里是否存在任何明火（火焰、火苗、火点、车辆/机器/建筑物的排气管火、烛火、烟花等）。\n"
    "注意：夕阳红光、夜间城市灯光、香烟雾柱、橙色山轮廓都不算明火。\n"
    "只回答一个英文词：YES（有明火）或 NO（没有明火）。"
)


def _sanitize_name(candidate_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", candidate_name)


def _next_available_path(output_dir: Path, candidate_name: str) -> Path:
    """Return a unique timestamped path. If <ts>_<name>.yaml exists,
    fall back to <ts>_<name>_v2.yaml, _v3, etc.
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe = _sanitize_name(candidate_name)
    base = output_dir / f"{ts}_{safe}.yaml"
    if not base.exists():
        return base
    for i in range(2, 100):
        cand = output_dir / f"{ts}_{safe}_v{i}.yaml"
        if not cand.exists():
            return cand
    raise RuntimeError(f"could not find a free filename for {base}")


def build_frozen(name: str, base_model: str, lora_path: str | None,
                 prompt: str, intended_use: str, eval_pool: str,
                 device: str = "cuda:0") -> dict[str, Any]:
    return {
        "candidate": name,
        "mode": "qwen2_vl",
        "base_model": base_model,
        "lora_path": lora_path,
        "device": device,
        "prompt": prompt,
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "intended_use": intended_use,
        "eval_pool": eval_pool,
    }


def write_frozen(output_dir: Path, frozen: dict[str, Any]) -> Path:
    """Pick a unique filename and write the frozen YAML. Returns the path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = _next_available_path(output_dir, frozen["candidate"])
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(frozen, f, sort_keys=False, allow_unicode=True)
    return path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="Candidate name (used in filename)")
    p.add_argument("--base-model", required=True, help="HF model id, e.g. Qwen/Qwen2-VL-2B-Instruct")
    p.add_argument("--lora-path", default="", help="LoRA adapter path; empty = no adapter (zero-shot)")
    p.add_argument("--prompt-file", default="", help="Read prompt template from this file (one of --prompt-file or --prompt-string)")
    p.add_argument("--prompt-string", default="", help="Or provide prompt inline")
    p.add_argument("--intended-use", required=True, help="e.g. blind_lora_v1_first_run")
    p.add_argument("--eval-pool", required=True, help="e.g. blind_val_v1_dev")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output-dir", default="configs/frozen_candidates", type=Path)
    args = p.parse_args()

    if bool(args.prompt_file) == bool(args.prompt_string):
        raise SystemExit("exactly one of --prompt-file or --prompt-string is required")

    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8").strip()
    else:
        prompt = args.prompt_string

    frozen = build_frozen(
        name=args.name,
        base_model=args.base_model,
        lora_path=args.lora_path or None,
        prompt=prompt,
        intended_use=args.intended_use,
        eval_pool=args.eval_pool,
        device=args.device,
    )
    path = write_frozen(args.output_dir, frozen)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()