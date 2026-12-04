#!/usr/bin/env python3
"""N8 second-stage base-Qwen2-VL zero-shot veto verifier (cloud runner).

Frozen protocol: docs/coordination/N8二阶段否决器任务书.md §2.3/§4-N8.1.
Self-contained on purpose: the cloud box has no project checkout, so this file
must not import anything from the repository.

Routes per frozen input_order ["full_image", "highest_confidence_candidate_crop"]:
  route "full": message = [full image] + frozen prompt (byte-identical text).
  route "crop": message = [full image, candidate crop] + frozen prompt. The crop
      is appended as the second image, matching the prompt's own description
      ("第一张图是完整场景；若有第二张图，它只是检测器候选区域的上下文裁剪").
      Skipped when no crop is available for the image.

Inference: 4-bit NF4 (double quant, bfloat16 compute), greedy decoding
(do_sample=False), max_new_tokens=160, image_processor.max_pixels=200704.
Offline: HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1 (set before imports).

Output: <output-dir>/verifier_raw.jsonl, one JSON line per image:
  {file_name, crop_available, crop_file, full_raw, full_parsed, full_parse_error,
   full_latency_ms, crop_raw, crop_parsed, crop_parse_error, crop_latency_ms}
Resume: file_names already present in verifier_raw.jsonl are skipped.
Alarm: after the first 100 full-route inferences, if the full-route parse
failure rate exceeds 20%, exit with code 2 (fix the parser in code only; the
prompt must never be edited).
"""
from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import csv
import json
import re
import time
from pathlib import Path

from PIL import Image

EVIDENCE_TYPES = {
    "visible_flame", "smoke_or_steam", "artificial_light", "reflection",
    "sunset_or_sunlight", "red_object", "welding_spark", "uncertain", "none",
}
_JSON_OBJECT = re.compile(r"\{.*?\}", flags=re.DOTALL)


def parse_qwen_json(raw: str) -> dict:
    """Same contract as scripts/school_selection/core.py::parse_qwen_json."""
    match = _JSON_OBJECT.search(raw.strip())
    if not match:
        raise ValueError("Qwen response has no JSON object")
    value = json.loads(match.group(0))
    required = {"visible_flame", "confidence", "evidence_type", "reason"}
    if set(value) != required:
        raise ValueError(f"Qwen keys must be exactly {sorted(required)}")
    if type(value["visible_flame"]) is not int or value["visible_flame"] not in (0, 1):
        raise ValueError("visible_flame must be integer 0 or 1")
    confidence = value["confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be numeric in [0,1]")
    if value["evidence_type"] not in EVIDENCE_TYPES:
        raise ValueError("unknown evidence_type")
    if not isinstance(value["reason"], str) or not value["reason"].strip():
        raise ValueError("reason must be a non-empty string")
    return value


def load_band(csv_path: Path, threshold: float) -> list[dict]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    band = [row for row in rows if float(row["ensemble_score"]) >= threshold]
    if not band:
        raise ValueError(f"empty band at threshold {threshold}")
    return band


def load_crop_selection(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {row["file_name"]: row["crop_file"] for row in csv.DictReader(handle)}


def generate(model, processor, images: list, prompt: str, max_new_tokens: int) -> tuple[str, float]:
    content = [{"type": "image", "image": image} for image in images]
    content.append({"type": "text", "text": prompt})
    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=images, padding=True, return_tensors="pt").to(model.device)
    started = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    latency_ms = (time.perf_counter() - started) * 1000.0
    prompt_length = inputs["input_ids"].shape[1]
    raw = processor.batch_decode(generated[:, prompt_length:], skip_special_tokens=True)[0].strip()
    return raw, latency_ms


def main() -> int:
    # Heavy imports live here so the frozen parse/band logic stays importable
    # on machines without a usable transformers stack; the offline env vars at
    # the top of the file are still set before any HF import happens.
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig
    try:
        from transformers import Qwen2VLForConditionalGeneration as ModelClass
    except ImportError:
        from transformers import AutoModelForImageTextToText as ModelClass

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="/root/work/models/Qwen2-VL-2B-Instruct-ms")
    parser.add_argument("--csv", required=True, help="authoritative pooled OOF predictions CSV")
    parser.add_argument("--band-threshold", type=float, default=0.03267567345)
    parser.add_argument("--verifier-config", required=True, help="frozen configs/school_selection_20260826/qwen_verifier.json")
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--crops-dir", default=None)
    parser.add_argument("--crop-selection", default=None, help="CSV with file_name,crop_file for the crop route")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--limit", type=int, default=0, help="debug cap on band size; 0 = all")
    parser.add_argument("--alarm-after", type=int, default=100)
    parser.add_argument("--alarm-rate", type=float, default=0.20)
    args = parser.parse_args()

    config = json.loads(Path(args.verifier_config).read_text(encoding="utf-8"))
    if config.get("adapter") is not None:
        raise ValueError("N8 is base-model zero-shot only; frozen config must not carry an adapter")
    if config.get("prompt_revision") != "v2_after_label_blind_pilot_clarified_confidence_only":
        raise ValueError(f"unexpected prompt revision: {config.get('prompt_revision')}")
    prompt = config["prompt"]
    max_new_tokens = int(config["max_new_tokens"])
    max_pixels = int(config["max_pixels"])

    band = load_band(Path(args.csv), args.band_threshold)
    if args.limit:
        band = band[: args.limit]
    crop_selection = load_crop_selection(Path(args.crop_selection) if args.crop_selection else None)
    images_dir = Path(args.images_dir)
    crops_dir = Path(args.crops_dir) if args.crops_dir else None

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "verifier_raw.jsonl"
    done: set[str] = set()
    if jsonl_path.exists():
        with jsonl_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    done.add(json.loads(line)["file_name"])
    pending = [row for row in band if row["file_name"] not in done]
    print(f"band={len(band)} done={len(done)} pending={len(pending)}", flush=True)

    processor = AutoProcessor.from_pretrained(
        args.model_path, trust_remote_code=True, local_files_only=True, use_fast=False
    )
    if hasattr(processor, "image_processor"):
        processor.image_processor.max_pixels = max_pixels
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = ModelClass.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        local_files_only=True,
        quantization_config=quantization_config,
        device_map="auto",
    )
    model.eval()

    full_attempts = 0
    full_failures = 0
    started_at = time.perf_counter()
    with jsonl_path.open("a", encoding="utf-8") as handle:
        for index, row in enumerate(pending, start=1):
            name = row["file_name"]
            record = {
                "file_name": name,
                "ensemble_score": row["ensemble_score"],
                "crop_available": False,
                "crop_file": None,
                "full_raw": None,
                "full_parsed": None,
                "full_parse_error": None,
                "full_latency_ms": None,
                "crop_raw": None,
                "crop_parsed": None,
                "crop_parse_error": None,
                "crop_latency_ms": None,
            }
            image_path = images_dir / name
            try:
                with Image.open(image_path) as opened:
                    full_image = opened.convert("RGB")
            except Exception as exc:  # unreadable image: record and move on
                record["full_parse_error"] = f"image_load_failed: {type(exc).__name__}: {exc}"
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                print(f"[{index}/{len(pending)}] {name} IMAGE_LOAD_FAILED", flush=True)
                continue

            raw, latency = generate(model, processor, [full_image], prompt, max_new_tokens)
            record["full_raw"] = raw
            record["full_latency_ms"] = latency
            try:
                record["full_parsed"] = parse_qwen_json(raw)
            except Exception as exc:
                record["full_parse_error"] = f"{type(exc).__name__}: {exc}"
            full_attempts += 1
            if record["full_parsed"] is None:
                full_failures += 1

            crop_file = crop_selection.get(name)
            if crop_file and crops_dir is not None:
                crop_path = crops_dir / crop_file
                if crop_path.is_file():
                    with Image.open(crop_path) as opened:
                        crop_image = opened.convert("RGB")
                    record["crop_available"] = True
                    record["crop_file"] = crop_file
                    raw, latency = generate(model, processor, [full_image, crop_image], prompt, max_new_tokens)
                    record["crop_raw"] = raw
                    record["crop_latency_ms"] = latency
                    try:
                        record["crop_parsed"] = parse_qwen_json(raw)
                    except Exception as exc:
                        record["crop_parse_error"] = f"{type(exc).__name__}: {exc}"

            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            if index % 20 == 0 or index == len(pending):
                elapsed = time.perf_counter() - started_at
                rate = full_failures / full_attempts if full_attempts else 0.0
                print(
                    f"[{index}/{len(pending)}] {name} vf={record['full_parsed'] and record['full_parsed']['visible_flame']} "
                    f"parse_fail_rate={rate:.3f} elapsed={elapsed:.0f}s",
                    flush=True,
                )
            if full_attempts >= args.alarm_after and full_failures / full_attempts > args.alarm_rate:
                print(
                    f"PARSE_FAILURE_ALARM attempts={full_attempts} failures={full_failures} "
                    f"rate={full_failures / full_attempts:.3f} > {args.alarm_rate}",
                    flush=True,
                )
                return 2

    rate = full_failures / full_attempts if full_attempts else 0.0
    summary = {
        "band": len(band),
        "completed_this_run": len(pending),
        "full_attempts": full_attempts,
        "full_parse_failures": full_failures,
        "full_parse_failure_rate": rate,
        "crop_available": sum(1 for row in pending if crop_selection.get(row["file_name"])),
        "elapsed_s": time.perf_counter() - started_at,
        "model_path": args.model_path,
        "band_threshold": args.band_threshold,
        "prompt_revision": config.get("prompt_revision"),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("RUN_COMPLETE " + json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
