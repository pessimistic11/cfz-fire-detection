"""Qwen2-VL-2B LoRA smoke trainer for Huawei Ascend 910B (torch_npu).

Derived from scripts/qwen2vl_lora_train_v2.py (assistant-only loss mask + NEFTune)
but ADAPTED for the community "焕新社区 / 九天" official dev environment:

  * Mirror image: pytorch_v1.1:2.4.0-npu-py310-ubuntu22.04-aarch64
  * Accelerator : Ascend 910B, 64 GB HBM
  * Stack        : torch_npu  (>= torch 2.4.0, NPU backend), transformers, peft

WHY A NEW FILE (not patching v2)?
----------------------------------
The v2 trainer assumes CUDA (`device="cuda:0"`) and enables HF TrainingArguments
`bf16=True` mixed precision. torch_npu emulates the CUDA API, but three things
commonly misbehave on the first run and each takes a few minutes to diagnose:

  1. `device_map="auto"` can silently place tensors on the wrong device family
     (cuda vs npu) depending on the transformers/accelerate version pin;
     the community image pins these versions ONCE and you can't always upgrade.
  2. TrainingArguments `bf16=True` requests CUDA `torch.cuda.amp.autocast`. When
     no NVIDIA GPU is present (`torch.cuda.is_available() == False`) some
     transformers versions raise instead of falling back to an NPU autocast.
  3. Trainer's default data collator moves batch tensors to the training device
     but NOT the model dtype; on a bf16 model this dtype mismatch is a hard
     error ("expected scalar type BFloat16 but found Float").

So this smoke trainer keeps the *training semantics* identical to v2 (assistant
mask, NEFTune, LoRA q/k/v/o/gate/up/down, JSONL manifest, progress log) and
replaces ONLY the device/dtype plumbing with the most defensive variant that is
known to work on Ascend 910B. Two loop flavours:

  `--loop manual` (DEFAULT): a hand-written training loop. One forward + backward
      per step, NO Trainer, NO mixed-precision autocast. This is the lowest-risk
      way to prove "the NPU can run this model end-to-end". Downside: no
      gradient-accumulation checkpointing magic, but for a 2-sample smoke test
      that's exactly what we want — every operation is explicit and any failure
      points at ONE line.

  `--loop trainer`: drop-in HF Trainer, kept for later full-scale runs once the
      manual loop green-lights the environment.

The script is fully offline-capable: set HF_HUB_OFFLINE=1 + TRANSFORMERS_OFFLINE=1
in the environment (no --offline flag needed) and it never phones home.

ADAPTING THE v2 TRAINING COMMAND
---------------------------------
v2 (CUDA, local):
  python -u -m scripts.qwen2vl_lora_train_v2 \
      --manifest ... --images-dir ... --output-dir ... \
      --epochs 2 --batch-size 1 --grad-accum 4 --lr 2e-5

NPU smoke  (community instance), manual loop, identical semantics:
  nohup python -u -m scripts.qwen2vl_lora_train_npu_smoke \
      --manifest /root/work/data/npu_smoke/smoke_manifest.jsonl \
      --images-dir /root/work/data/npu_smoke/images \
      --output-dir /root/work/runs/npu_smoke_2b \
      --epochs 2 --batch-size 1 --lr 2e-5 \
      --device auto --loop manual \
      > /root/work/runs/npu_smoke_2b/smoke.log 2>&1 &
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Force offline BEFORE any transformers/peft import — same rationale as v2.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


# ---------------------------------------------------------------------------
# Pure helpers (no torch) — kept importable so pytest can unit-mask them
# without pulling in torch/ultralytics (project test rule).
# ---------------------------------------------------------------------------

PROMPT_TEMPLATE = (
    "你是一个专业的火灾图像审核员。\n"
    "请判断这张图片里是否存在任何明火（火焰、火苗、火点、车辆/机器/建筑物的排气管火、烛火、烟花等）。\n"
    "注意：夕阳红光、夜间城市灯光、香烟雾柱、橙色山轮廓都不算明火。\n"
    "只回答一个英文词：YES（有明火）或 NO（没有明火）。"
)

# Source -> image root. On the community instance both smoke samples are
# pre-staged under a single --images-dir, so this map is mostly a no-op there;
# we keep it so the same manifest format as v2 works unchanged.
SOURCE_TO_IMAGE_DIR = {
    "fire_yolo_train": "F:/AI/fire_project/datasets/fire_yolo/images/train",
    "fire_yolo_hardneg_filtered_v1_20260708":
        "F:/AI/fire_project/datasets/fire_yolo_hardneg_filtered_v1_20260708/images/train",
}


def label_to_target_text(label: int) -> str:
    return "YES" if label == 1 else "NO"


def load_manifest(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_rgb_image(path: str | Path):
    """Load an image eagerly so Transformers 4.49 receives a PIL image, not a path."""
    from PIL import Image

    with Image.open(path) as image:
        return image.convert("RGB")


def build_collator(processor, mask_prompt: bool = True, target_len: int = 3):
    """v2's assistant-only loss mask. Return (collate_fn, tokenizer_pad_id)."""
    pad_id = processor.tokenizer.pad_token_id

    def collate(batch):
        input_ids = batch["input_ids"]
        # Accept both Tensor and list inputs (portability, matches v2 tests).
        if hasattr(input_ids, "tolist"):
            input_ids = input_ids.tolist()
        labels_list = []
        for row in input_ids:
            row_list = list(row)
            if mask_prompt and target_len > 0 and len(row_list) > target_len:
                cutoff = len(row_list) - target_len
                row_list = [-100] * cutoff + row_list[cutoff:]
            elif mask_prompt and target_len > 0:
                row_list = [-100] * len(row_list)
            row_list = [-100 if t == pad_id else t for t in row_list]
            labels_list.append(row_list)
        import torch as _torch
        out = dict(batch)
        if "input_ids" in batch and hasattr(batch["input_ids"], "dtype"):
            out["labels"] = _torch.tensor(labels_list, dtype=_torch.long)
        else:
            out["labels"] = labels_list
        return out

    return collate, pad_id


# ---------------------------------------------------------------------------
# Imports that need torch — kept behind a function so `pytest -q` on this
# module never requires a torch/ultralytics install.
# ---------------------------------------------------------------------------

def _import_torch():
    import torch
    return torch


def _import_hf():
    import transformers
    from transformers import (
        AutoProcessor, Qwen2VLForConditionalGeneration, TrainingArguments, Trainer,
    )
    from peft import LoraConfig, get_peft_model, TaskType
    return transformers, AutoProcessor, Qwen2VLForConditionalGeneration, \
        TrainingArguments, Trainer, LoraConfig, get_peft_model, TaskType


# ---------------------------------------------------------------------------
# Device/dtype plumbing — the Ascend-specific bit.
# ---------------------------------------------------------------------------

def pick_device(requested: str, torch) -> str:
    """Resolve a device request to the best available accelerator.

    Precedence when requested == "auto":
        npu (torch_npu) > cuda > cpu
    Anything explicit is returned verbatim (caller's responsibility).
    """
    if requested != "auto":
        return requested
    try:
        # This community image ships torch_npu in the "old-school" packaging: the npu
        # backend only registers AFTER `import torch_npu` runs. Without it,
        # `hasattr(torch, "npu")` is False and we'd silently fall back to CPU,
        # running the whole smoke on the wrong device. So import it first.
        try:
            import torch_npu  # noqa: F401
        except ImportError:
            pass  # non-Ascend image; fall through to cuda / cpu below.
        # torch_npu exposes torch.npu; import registers the backend.
        if hasattr(torch, "npu") and torch.npu.is_available():
            return "npu:0"
    except Exception as e:
        print(f"[device] torch_npu probe failed ({e}), skipping npu", file=sys.stderr)
    if torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


def cast_batch_dtype(batch: dict, dtype, device: str, torch) -> dict:
    """Move every floating-point tensor to (device, bf16) and leave integer
    tensors (input_ids/labels) on device as-is. This is the Ascend fix for the
    "expected BFloat16 but found Float" error: the Qwen2-VL processor emits
    fp32 pixel values, while the model weights are bf16."""
    out = {}
    for k, v in batch.items():
        if hasattr(v, "to"):
            if v.is_floating_point():
                out[k] = v.to(device=device, dtype=dtype)
            else:
                out[k] = v.to(device=device)
        else:
            out[k] = v
    return out


# ---------------------------------------------------------------------------
# Manual training loop (DEFAULT).
# ---------------------------------------------------------------------------

def _run_manual(args, device: str, torch) -> int:
    (
        _, AutoProcessor, Qwen2VLForConditionalGeneration,
        _, _, LoraConfig, get_peft_model, TaskType,
    ) = _import_hf()
    dtype = torch.bfloat16

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = out_dir / "adapter"
    adapter_dir.mkdir(exist_ok=True)

    manifest = load_manifest(args.manifest)
    if args.max_samples and args.max_samples > 0:
        manifest = manifest[: args.max_samples]
    print(f"[manual] training on {len(manifest)} samples, {args.epochs} epoch(s), "
          f"device={device}, lr={args.lr}", file=sys.stderr)

    # ---- Processor + model ----
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(
        args.model, cache_dir=args.cache_dir, trust_remote_code=True,
        use_fast=False)
    processor.image_processor.max_pixels = args.max_pixels

    # Defensive: explicit device_map (no "auto" device-family ambiguity).
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=dtype,
        device_map={"": device},
        trust_remote_code=True, cache_dir=args.cache_dir,
    )
    # Belt-and-suspenders: guarantee the model is physically on `device`.
    try:
        model = model.to(device)
    except Exception:
        pass
    model.train()

    lora_config = LoraConfig(
        r=args.lora_rank, lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05, bias="none", task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    print(f"[manual] model load {(time.time() - t0):.1f}s", file=sys.stderr)

    # ---- NEFTune (same hook design as v2) ----
    if args.neftune_noise_alpha > 0:
        alpha = args.neftune_noise_alpha
        def neftune_hook(module, inputs, kwargs):
            emb = kwargs.get("inputs_embeds")
            if emb is None:
                return
            dims = emb.shape[-1] * emb.shape[-2]
            mag = alpha / (dims ** 0.5)
            noise = torch.zeros_like(emb).uniform_(-mag, mag)
            kwargs["inputs_embeds"] = emb + noise
        try:
            model.get_input_embeddings().register_forward_pre_hook(
                neftune_hook, with_kwargs=True)
            print("[manual] NEFTune hook registered", file=sys.stderr)
        except Exception as e:
            print(f"[manual][warn] NEFTune hook failed: {e}", file=sys.stderr)

    # ---- Optimizer ----
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr)

    # ---- Dataset ----
    class FireVisionDataset(torch.utils.data.Dataset):
        def __init__(self, records, image_dir):
            self.records = records
            self.image_dir = image_dir
        def __len__(self):
            return len(self.records)
        def __getitem__(self, i):
            r = self.records[i]
            d = SOURCE_TO_IMAGE_DIR.get(r.get("source", ""), str(self.image_dir))
            return {
                "image_path": str(Path(d) / r["file_name"]),
                "prompt": PROMPT_TEMPLATE,
                "target": label_to_target_text(int(r["label"])),
            }

    collate_fn, _ = build_collator(processor, mask_prompt=True, target_len=3)

    def base_collate(batch):
        msgs, texts, imgs = [], [], []
        for it in batch:
            msgs.append([
                {"role": "user", "content": [
                    {"type": "image", "image": it["image_path"]},
                    {"type": "text", "text": it["prompt"]}]},
                {"role": "assistant", "content": [
                    {"type": "text", "text": it["target"]}]},
            ])
            texts.append(processor.apply_chat_template(
                msgs[-1], tokenize=False, add_generation_prompt=False))
            imgs.append(load_rgb_image(it["image_path"]))
        return processor(text=texts, images=imgs, padding=True, return_tensors="pt")

    # ---- Loop ----
    global_step = 0
    progress_path = out_dir / "progress_log.jsonl"
    t0 = time.time()
    for epoch in range(args.epochs):
        for i in range(len(manifest)):
            batch = collate_fn(base_collate([FireVisionDataset(manifest, args.images_dir)[i]]))
            batch = cast_batch_dtype(batch, dtype, device, torch)
            optimizer.zero_grad()
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            global_step += 1
            rec = {
                "step": global_step, "epoch": epoch + 1,
                "loss": round(loss.detach().float().item(), 5),
                "wall": int(time.time()),
            }
            with open(progress_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[manual] step {global_step} epoch {epoch+1} loss={rec['loss']}",
                  file=sys.stderr)

    print(f"[manual] training done in {(time.time()-t0):.1f}s, "
          f"saving adapter -> {adapter_dir}", file=sys.stderr)
    model.save_pretrained(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))
    (out_dir / "train_complete.json").write_text(json.dumps({
        "loop": "manual", "n_samples": len(manifest), "epochs": args.epochs,
        "lora_rank": args.lora_rank, "lora_alpha": args.lora_alpha,
        "model": args.model, "device": device,
        "neftune_noise_alpha": args.neftune_noise_alpha,
        "device_used": device,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


# ---------------------------------------------------------------------------
# HF Trainer loop (optional, --loop trainer).
# ---------------------------------------------------------------------------

def _run_trainer(args, device: str, torch) -> int:
    (
        transformers, AutoProcessor, Qwen2VLForConditionalGeneration,
        TrainingArguments, Trainer, LoraConfig, get_peft_model, TaskType,
    ) = _import_hf()
    dtype = torch.bfloat16

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = out_dir / "adapter"
    adapter_dir.mkdir(exist_ok=True)

    manifest = load_manifest(args.manifest)
    if args.max_samples and args.max_samples > 0:
        manifest = manifest[: args.max_samples]
    print(f"[trainer] training on {len(manifest)} samples, device={device}", file=sys.stderr)

    processor = AutoProcessor.from_pretrained(
        args.model, cache_dir=args.cache_dir, trust_remote_code=True,
        use_fast=False)
    processor.image_processor.max_pixels = args.max_pixels

    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=dtype, device_map={"": device},
        trust_remote_code=True, cache_dir=args.cache_dir,
    )
    model = model.to(device)
    model.train()

    lora_config = LoraConfig(
        r=args.lora_rank, lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05, bias="none", task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    if args.neftune_noise_alpha > 0:
        alpha = args.neftune_noise_alpha
        def neftune_hook(module, inputs, kwargs):
            emb = kwargs.get("inputs_embeds")
            if emb is None:
                return
            dims = emb.shape[-1] * emb.shape[-2]
            mag = alpha / (dims ** 0.5)
            noise = torch.zeros_like(emb).uniform_(-mag, mag)
            kwargs["inputs_embeds"] = emb + noise
        try:
            model.get_input_embeddings().register_forward_pre_hook(
                neftune_hook, with_kwargs=True)
        except Exception as e:
            print(f"[trainer][warn] NEFTune hook failed: {e}", file=sys.stderr)

    class FireVisionDataset(torch.utils.data.Dataset):
        def __init__(self, records, image_dir):
            self.records = records
            self.image_dir = image_dir
        def __len__(self):
            return len(self.records)
        def __getitem__(self, i):
            r = self.records[i]
            d = SOURCE_TO_IMAGE_DIR.get(r.get("source", ""), str(self.image_dir))
            return {
                "image_path": str(Path(d) / r["file_name"]),
                "prompt": PROMPT_TEMPLATE,
                "target": label_to_target_text(int(r["label"])),
            }

    collate_fn, _ = build_collator(processor, mask_prompt=True, target_len=3)

    def base_collate(batch):
        msgs, texts, imgs = [], [], []
        for it in batch:
            msgs.append([
                {"role": "user", "content": [
                    {"type": "image", "image": it["image_path"]},
                    {"type": "text", "text": it["prompt"]}]},
                {"role": "assistant", "content": [
                    {"type": "text", "text": it["target"]}]},
            ])
            texts.append(processor.apply_chat_template(
                msgs[-1], tokenize=False, add_generation_prompt=False))
            imgs.append(load_rgb_image(it["image_path"]))
        return processor(text=texts, images=imgs, padding=True, return_tensors="pt")

    def npu_collate(batch):
        return cast_batch_dtype(collate_fn(base_collate(batch)), dtype, device, torch)

    # bf16=True in Trainer requests autocast; on pure-NPU images some transformers
    # versions raise because `torch.cuda.is_available()` is False. fp16=False always.
    # If you hit "mixed precision requires a CUDA-capable device", set args.bf16=False
    # to run in full bf16 without autocast — same math, slightly more VRAM.
    training_args = TrainingArguments(
        output_dir=str(out_dir / "trainer"),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        warmup_ratio=0.05,
        bf16=args.bf16, fp16=False,
        logging_steps=10, save_strategy="steps", save_steps=100, save_total_limit=2,
        report_to=[], remove_unused_columns=False,
    )

    class _ProgressLogCallback(transformers.TrainerCallback):
        def __init__(self, log_path: Path):
            self.log_path = log_path
        def on_step_end(self, a, state, control, **kwargs):
            payload = {
                "step": state.global_step, "epoch": round(state.epoch, 3),
                "loss": round(state.log_history[-1].get("loss", -1.0), 5)
                       if state.log_history else -1.0,
                "lr": round(state.log_history[-1].get("learning_rate", -1.0), 8)
                      if state.log_history else -1.0,
                "wall": int(time.time()),
            }
            try:
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            except Exception:
                pass

    trainer = Trainer(
        model=model, args=training_args,
        train_dataset=FireVisionDataset(manifest, args.images_dir),
        data_collator=npu_collate,
        callbacks=[_ProgressLogCallback(out_dir / "progress_log.jsonl")],
    )
    trainer.train()
    model.save_pretrained(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))
    (out_dir / "train_complete.json").write_text(json.dumps({
        "loop": "trainer", "n_samples": len(manifest), "epochs": args.epochs,
        "device": device, "bf16": args.bf16,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


# ---------------------------------------------------------------------------
# Entrypoint.
# ---------------------------------------------------------------------------

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--images-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--model", default="Qwen/Qwen2-VL-2B-Instruct")
    p.add_argument("--device", default="auto",
                   help="'auto' resolves npu>cuda>cpu; or pass e.g. 'npu:0'.")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=1,
                   help="Used by --loop trainer only; manual loop accumulates 1:1.")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--max-pixels", type=int, default=100_352)
    p.add_argument("--neftune-noise-alpha", type=float, default=5.0)
    p.add_argument("--max-samples", type=int, default=0,
                   help="If >0, truncate manifest (debug).")
    p.add_argument("--cache-dir", default="F:/AI/hf_cache")
    p.add_argument("--loop", choices=["manual", "trainer"], default="manual",
                   help="'manual' (default) is the lowest-risk Ascend smoke loop.")
    p.add_argument("--bf16", action="store_true", default=False,
                   help="Trainer-only: request mixed-precision bf16 autocast.")
    args = p.parse_args()

    torch = _import_torch()
    device = pick_device(args.device, torch)
    print(f"[npu_smoke] resolved device -> {device}", file=sys.stderr)
    if device == "cpu":
        print("[npu_smoke][warn] no accelerator found — did you `conda activate` "
              "the torch_npu env and `pip install torch_npu`?", file=sys.stderr)

    try:
        if args.loop == "manual":
            return _run_manual(args, device, torch)
        return _run_trainer(args, device, torch)
    except Exception as e:
        print(f"[npu_smoke][FATAL] loop={args.loop} device={device}: {e}",
              file=sys.stderr)
        # Re-raise so the traceback is in the nohup log for the user to paste.
        raise


if __name__ == "__main__":
    raise SystemExit(main())
