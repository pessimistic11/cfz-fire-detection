"""Qwen2-VL-2B LoRA v2 trainer (assistant_only_loss mask + NEFTune).

Runs fully offline (no HF_ENDPOINT dependence at runtime) — the project
is on a network-restricted host that can reach hf-mirror.com only via
the snapshot_download path at setup time, NOT at training time. Set
HF_HUB_OFFLINE + TRANSFORMERS_OFFLINE before any transformers import so
model loading never falls back to huggingface.co and hangs.
"""
from __future__ import annotations
import os as _os
# Force offline BEFORE any transformers/peft import.
_os.environ.setdefault("HF_HUB_OFFLINE", "1")
_os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import argparse, csv, hashlib, json, math, re, sys, time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath

try:
    from scripts.experiment_manifest import artifact_identity, build_experiment_manifest
except ModuleNotFoundError:  # 支持直接执行 /root/scripts/qwen2vl_lora_train_v2.py
    from experiment_manifest import artifact_identity, build_experiment_manifest

PROMPT_TEMPLATE = (
    "你是一个专业的火灾图像审核员。\n"
    "请判断这张图片里是否存在任何明火（火焰、火苗、火点、车辆/机器/建筑物的排气管火、烛火、烟花等）。\n"
    "注意：夕阳红光、夜间城市灯光、香烟雾柱、橙色山轮廓都不算明火。\n"
    "只回答一个英文词：YES（有明火）或 NO（没有明火）。"
)

def _parse_source_roots(items: list[str] | None) -> dict[str, str]:
    """Parse repeated `--source-root KEY=PATH` arguments into a lookup dict.

    Keys must be non-empty; paths are stored as strings. Empty input is
    tolerated and returns an empty dict (callers may fall back to
    ``--images-dir`` for a legacy single-source manifest).
    """
    if not items:
        return {}
    parsed: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise argparse.ArgumentTypeError(
                f"--source-root 参数必须使用 KEY=PATH 格式：{item!r}"
            )
        key, _, path = item.partition("=")
        key = key.strip()
        path = path.strip()
        if not key:
            raise argparse.ArgumentTypeError(
                f"--source-root KEY 不能为空：{item!r}"
            )
        if not path:
            raise argparse.ArgumentTypeError(
                f"--source-root PATH 不能为空：{item!r}"
            )
        if key in parsed:
            raise argparse.ArgumentTypeError(f"--source-root KEY 重复：{key!r}")
        parsed[key] = path
    return parsed


def label_to_target_text(label: int) -> str:
    return "YES" if label == 1 else "NO"


def _validate_manifest_file_name(value: object) -> str:
    """Return a portable relative image path or reject root escape attempts."""
    name = str(value).strip()
    posix = PurePosixPath(name)
    windows = PureWindowsPath(name)
    if (
        not name
        or name == "."
        or name.startswith(("/", "\\"))
        or posix.is_absolute()
        or windows.is_absolute()
        or windows.drive
        or ".." in posix.parts
        or ".." in windows.parts
    ):
        raise ValueError(f"file_name 必须是根目录内的相对路径：{value!r}")
    return name


def configure_image_processor_max_pixels(image_processor, max_pixels: int) -> None:
    """Apply Qwen2-VL's pixel cap through the processor's active size config."""
    if max_pixels <= 0:
        raise ValueError("max_pixels must be positive")
    image_processor.max_pixels = max_pixels
    size = image_processor.size
    try:
        size["longest_edge"] = max_pixels
    except TypeError:
        setattr(size, "longest_edge", max_pixels)


def build_collator(processor, mask_prompt: bool = True, target_len: int = 3):
    """Return a collator that adds labels with prompt tokens masked to -100.

    Approximates assistant_only_loss by masking the first (len - target_len)
    tokens. This is conservative: if the chat template ever adds extra
    tokens, target_len is the knob to tune.
    """
    pad_id = processor.tokenizer.pad_token_id
    import torch as _torch

    def collate(batch):
        # batch is the dict produced by processor(text=, images=) — Tensors.
        # The unit tests in tests/test_qwen2vl_lora_train_v2.py pass lists
        # for portability; we coerce Tensor input to list internally so the
        # masking logic is identical for both code paths.
        input_ids = batch["input_ids"]
        if hasattr(input_ids, "tolist"):
            input_ids = input_ids.tolist()
        labels_list = []
        for row in input_ids:
            row_list = list(row)
            non_pad_indices = [index for index, token in enumerate(row_list) if token != pad_id]
            if mask_prompt and target_len > 0:
                labels = [-100] * len(row_list)
                if len(non_pad_indices) > target_len:
                    for index in non_pad_indices[-target_len:]:
                        labels[index] = row_list[index]
            else:
                labels = [-100 if token == pad_id else token for token in row_list]
            labels_list.append(labels)
        out = dict(batch)
        # Re-attach labels matching the type of input_ids in batch.
        if "input_ids" in batch and hasattr(batch["input_ids"], "dtype"):
            # Convert back to Tensor with same dtype/device family as input_ids.
            labels_tensor = _torch.tensor(labels_list, dtype=_torch.long)
            out["labels"] = labels_tensor
        else:
            out["labels"] = labels_list
        return out
    return collate


def load_manifest(p: Path, filter_split: str = "") -> list[dict]:
    if p.suffix.lower() == ".csv":
        with p.open(encoding="utf-8-sig", newline="") as handle:
            records = list(csv.DictReader(handle))
    else:
        records = [
            json.loads(line)
            for line in p.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
    normalized = []
    for record in records:
        if filter_split and str(record.get("split", "")) != filter_split:
            continue
        if "file_name" not in record or "label" not in record:
            raise ValueError(f"清单记录缺少 file_name 或 label：{record}")
        item = dict(record)
        item["file_name"] = _validate_manifest_file_name(item["file_name"])
        item["label"] = int(item["label"])
        if item["label"] not in (0, 1):
            raise ValueError(f"标签必须为 0/1：{item['file_name']}={item['label']}")
        normalized.append(item)
    return normalized


def precheck_training_records(
    records: list[dict],
    *,
    source_roots: dict[str, str],
    images_dir: Path | None,
    check_stratum: bool = False,
) -> dict:
    """Run the shared multi-source precheck before importing model libraries."""
    try:
        from scripts.qwen_multisource_precheck import precheck_manifest
    except ModuleNotFoundError:  # direct execution on the training host
        from qwen_multisource_precheck import precheck_manifest  # type: ignore[no-redef]
    report = precheck_manifest(
        records,
        source_roots=source_roots,
        images_dir=str(images_dir) if images_dir is not None else None,
        allow_stratum_check=check_stratum,
    )
    if report["blocking"]:
        raise ValueError(
            "Qwen multi-source precheck failed before model load:\n"
            + json.dumps(report, ensure_ascii=False, indent=2)
        )
    return report


def parse_binary_answer(text: str) -> int:
    match = re.search(r"\b(YES|NO)\b", text.strip().upper())
    if match:
        return 1 if match.group(1) == "YES" else 0
    negative = ("没有", "无火", "不是", "否", "没火", "不存在", "未见", "看不到")
    if any(token in text for token in negative):
        return 0
    positive = ("有火", "有明火", "存在明火", "可见火焰", "火焰", "火苗")
    return 1 if any(token in text for token in positive) else 0


def compute_eval_metrics(predictions: list[dict]) -> dict:
    if not predictions:
        raise ValueError("验证预测不能为空")
    tp = fp = fn = tn = 0
    by_category: dict[str, dict[str, int]] = defaultdict(
        lambda: {"n": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0}
    )
    for row in predictions:
        true_label = int(row["true_label"])
        pred = int(row["pred"])
        category = str(row.get("category") or "unknown")
        if true_label == 1 and pred == 1:
            bucket = "tp"; tp += 1
        elif true_label == 0 and pred == 1:
            bucket = "fp"; fp += 1
        elif true_label == 1 and pred == 0:
            bucket = "fn"; fn += 1
        else:
            bucket = "tn"; tn += 1
        by_category[category]["n"] += 1
        by_category[category][bucket] += 1

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    positive_rate = (tp + fp) / len(predictions)
    category_metrics = {}
    for category, counts in sorted(by_category.items()):
        cat_precision = counts["tp"] / (counts["tp"] + counts["fp"]) if counts["tp"] + counts["fp"] else 0.0
        cat_recall = counts["tp"] / (counts["tp"] + counts["fn"]) if counts["tp"] + counts["fn"] else 0.0
        category_metrics[category] = {
            **counts,
            "precision": cat_precision,
            "recall": cat_recall,
            "f1": 2 * cat_precision * cat_recall / (cat_precision + cat_recall)
            if cat_precision + cat_recall else 0.0,
        }
    return {
        "n": len(predictions),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "positive_rate": positive_rate,
        "per_category": category_metrics,
    }


class EvaluationGuard:
    """根据 F1 改善和预测正例率决定是否提前终止训练。"""

    def __init__(
        self,
        *,
        patience: int,
        min_delta: float,
        min_positive_rate: float,
        max_positive_rate: float,
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.min_positive_rate = min_positive_rate
        self.max_positive_rate = max_positive_rate
        self.best_f1 = -1.0
        self.best_epoch: int | None = None
        self.best_significant_f1 = -1.0
        self.best_significant_epoch: int | None = None
        self.bad_evaluations = 0
        self.stop_reason: str | None = None

    def update(self, metrics: dict, epoch: int) -> str | None:
        positive_rate = float(metrics["positive_rate"])
        if positive_rate <= self.min_positive_rate:
            self.stop_reason = f"prediction_collapse_low_positive_rate:{positive_rate:.6f}"
            return self.stop_reason
        if positive_rate >= self.max_positive_rate:
            self.stop_reason = f"prediction_collapse_high_positive_rate:{positive_rate:.6f}"
            return self.stop_reason

        f1 = float(metrics["f1"])
        if f1 > self.best_f1:
            self.best_f1 = f1
            self.best_epoch = epoch

        if f1 > self.best_significant_f1 + self.min_delta:
            self.best_significant_f1 = f1
            self.best_significant_epoch = epoch
            self.bad_evaluations = 0
            return None
        self.bad_evaluations += 1
        if self.patience > 0 and self.bad_evaluations >= self.patience:
            self.stop_reason = (
                f"early_stop_no_f1_improvement:{self.bad_evaluations}_evaluations"
            )
            return self.stop_reason
        return None


def evaluate_model_records(
    model,
    processor,
    records: list[dict],
    images_dir: Path,
    device: str,
    max_new_tokens: int,
) -> list[dict]:
    import torch

    predictions = []
    was_training = model.training
    model.eval()
    try:
        for record in records:
            image_path = images_dir / record["file_name"]
            if not image_path.is_file():
                raise FileNotFoundError(f"验证图片不存在：{image_path}")
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": str(image_path)},
                    {"type": "text", "text": PROMPT_TEMPLATE},
                ],
            }]
            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
            inputs = processor(
                text=[text], images=[str(image_path)], padding=True, return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                generated = model.generate(
                    **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                )
            answer_tokens = generated[0][inputs["input_ids"].shape[1]:]
            answer = processor.tokenizer.decode(answer_tokens, skip_special_tokens=True).strip()
            predictions.append({
                "file_name": record["file_name"],
                "true_label": int(record["label"]),
                "category": str(record.get("category") or "unknown"),
                "split": str(record.get("split") or ""),
                "pred": parse_binary_answer(answer),
                "raw_answer": answer,
            })
    finally:
        if was_training:
            model.train()
    return predictions


def build_progress_record(state, logs: dict | None, wall_time: int | None = None) -> dict | None:
    """把 Trainer 的真实日志转换为可审计的单步训练记录。"""
    if not logs:
        return None
    loss_key = "loss" if "loss" in logs else "train_loss" if "train_loss" in logs else None
    if loss_key is None:
        return None

    loss = float(logs[loss_key])
    if not math.isfinite(loss):
        raise FloatingPointError(
            f"训练出现非有限 loss：step={state.global_step}, {loss_key}={loss}"
        )

    learning_rate = logs.get("learning_rate")
    if learning_rate is not None:
        learning_rate = float(learning_rate)
        if not math.isfinite(learning_rate):
            raise FloatingPointError(
                f"训练出现非有限 learning_rate：step={state.global_step}, value={learning_rate}"
            )

    epoch = None if state.epoch is None else round(float(state.epoch), 5)
    return {
        "step": int(state.global_step),
        "epoch": epoch,
        "loss": round(loss, 6),
        "loss_key": loss_key,
        "learning_rate": None if learning_rate is None else round(learning_rate, 10),
        "wall": int(time.time() if wall_time is None else wall_time),
    }


def build_neftune_hook(torch_module, alpha: float, stats: dict[str, int]):
    """构造只在训练模式修改 embedding 输出的 NEFTune 钩子。"""
    def hook(module, inputs, output):
        if not module.training:
            return output
        dims = output.shape[-1] * output.shape[-2]
        magnitude = alpha / (dims ** 0.5)
        noise = torch_module.zeros_like(output).uniform_(-magnitude, magnitude)
        stats["applications"] += 1
        return output + noise
    return hook


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument(
        "--images-dir", type=Path,
        help="无 --source-root 时使用的单源回退目录。",
    )
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--model", default="Qwen/Qwen2-VL-2B-Instruct")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=20260715)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--max-pixels", type=int, default=100_352)
    p.add_argument("--use-4bit", action="store_true", default=False,
                   help="QLoRA: 4-bit NF4 quant base (cuts VRAM ~60%%). Requires bitsandbytes.")
    p.add_argument("--neftune-noise-alpha", type=float, default=5.0,
                   help="NEFTune embedding noise alpha; 0 disables.")
    p.add_argument("--max-samples", type=int, default=0,
                   help="If >0, only train on this many samples (debug).")
    p.add_argument("--max-steps", type=int, default=0,
                   help="If >0, cap trainer global_step at this many update steps (smoke).")
    p.add_argument("--cache-dir", default="F:/AI/hf_cache")
    p.add_argument("--eval-manifest", type=Path,
                   help="可选验证清单，支持 JSONL 或含 label 列的 CSV。")
    p.add_argument("--eval-images-dir", type=Path)
    p.add_argument("--eval-filter-split", default="")
    p.add_argument("--eval-max-samples", type=int, default=0)
    p.add_argument("--eval-max-new-tokens", type=int, default=8)
    p.add_argument("--eval-every-epochs", type=int, default=1)
    p.add_argument("--early-stop-patience", type=int, default=0)
    p.add_argument("--early-stop-min-delta", type=float, default=0.001)
    p.add_argument("--collapse-min-positive-rate", type=float, default=0.05)
    p.add_argument("--collapse-max-positive-rate", type=float, default=0.95)
    p.add_argument("--source-root", action="append", default=[],
                   help="追加 source→images-dir 映射，格式 KEY=PATH，可重复。"
                        "CLI 传入时不再回退到 --images-dir；未在表中找到 source 则报错。")
    p.add_argument("--repo-root", type=Path)
    p.add_argument("--hash-model-weights", action="store_true")
    args = p.parse_args()

    if bool(args.eval_manifest) != bool(args.eval_images_dir):
        p.error("--eval-manifest 与 --eval-images-dir 必须同时提供")
    if args.eval_every_epochs < 1:
        p.error("--eval-every-epochs 必须大于等于 1")
    if args.early_stop_patience < 0:
        p.error("--early-stop-patience 不能为负数")
    if not 0 <= args.collapse_min_positive_rate < args.collapse_max_positive_rate <= 1:
        p.error("预测正例率阈值必须满足 0 <= min < max <= 1")

    try:
        source_map = _parse_source_roots(args.source_root)
    except Exception as exc:
        p.error(str(exc))
    if not source_map and args.images_dir is None:
        p.error("必须提供至少一个 --source-root，或提供 --images-dir 单源回退")
    if source_map and args.images_dir is not None:
        p.error("使用 --source-root 时不得同时提供 --images-dir")

    # Runtime blind-path guard: refuse to train / evaluate on any blind
    # pool or the lockbox. The check runs before any data / model load.
    try:
        from scripts.blind_path_guard import assert_not_blind_path
        args.manifest = assert_not_blind_path(args.manifest, kind="--manifest")
        if args.eval_manifest is not None:
            args.eval_manifest = assert_not_blind_path(args.eval_manifest, kind="--eval-manifest")
        if args.images_dir is not None:
            args.images_dir = assert_not_blind_path(args.images_dir, kind="--images-dir")
        if args.eval_images_dir is not None:
            args.eval_images_dir = assert_not_blind_path(
                args.eval_images_dir, kind="--eval-images-dir"
            )
        source_map = {
            key: str(assert_not_blind_path(path, kind=f"--source-root {key}"))
            for key, path in source_map.items()
        }
    except ImportError:  # 支持直接执行 /root/scripts/qwen2vl_lora_train_v2.py
        from blind_path_guard import assert_not_blind_path  # type: ignore[no-redef]
        args.manifest = assert_not_blind_path(args.manifest, kind="--manifest")
        if args.eval_manifest is not None:
            args.eval_manifest = assert_not_blind_path(args.eval_manifest, kind="--eval-manifest")
        if args.images_dir is not None:
            args.images_dir = assert_not_blind_path(args.images_dir, kind="--images-dir")
        if args.eval_images_dir is not None:
            args.eval_images_dir = assert_not_blind_path(
                args.eval_images_dir, kind="--eval-images-dir"
            )
        source_map = {
            key: str(assert_not_blind_path(path, kind=f"--source-root {key}"))
            for key, path in source_map.items()
        }

    # Validate every manifest member before importing torch/transformers or
    # allocating model memory. max_samples is applied only after this gate.
    manifest = load_manifest(args.manifest)
    train_precheck = precheck_training_records(
        manifest,
        source_roots=source_map,
        images_dir=args.images_dir,
        check_stratum=any(str(row.get("stratum", "")).strip() for row in manifest),
    )
    eval_records = (
        load_manifest(args.eval_manifest, args.eval_filter_split)
        if args.eval_manifest else []
    )
    eval_precheck = None
    if args.eval_manifest:
        eval_precheck = precheck_training_records(
            eval_records,
            source_roots={},
            images_dir=args.eval_images_dir,
            check_stratum=any(str(row.get("stratum", "")).strip() for row in eval_records),
        )

    import torch
    import transformers
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration, TrainingArguments, Trainer
    from peft import LoraConfig, get_peft_model, TaskType

    use_4bit = args.use_4bit
    # 4-bit 量化配置（QLoRA）：仅在使用 --use-4bit 时启用
    quant_cfg = None
    if use_4bit:
        from transformers import BitsAndBytesConfig
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    # 量化模型必须用 device_map="auto"，否则会 OOM 或静默报错
    device_map = "auto" if use_4bit else args.device

    output_dir: Path = args.output_dir
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"输出目录必须为空，拒绝覆盖或混入旧产物：{output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = output_dir / "adapter"
    adapter_dir.mkdir(exist_ok=True)

    if args.max_samples and args.max_samples > 0:
        manifest = manifest[: args.max_samples]
    if args.eval_max_samples and args.eval_max_samples > 0:
        eval_records = eval_records[: args.eval_max_samples]
    if args.eval_manifest and not eval_records:
        raise ValueError("验证清单在过滤后为空")

    parameter_record = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    artifact_paths = {
        "training_script": Path(__file__),
        "train_manifest": args.manifest,
        "base_model": Path(args.model),
    }
    if args.eval_manifest:
        artifact_paths["eval_manifest"] = args.eval_manifest
    repo_root = args.repo_root
    if repo_root is None and (Path.cwd() / ".git").exists():
        repo_root = Path.cwd()
    run_manifest = build_experiment_manifest(
        kind="qwen2vl_qlora_training",
        artifacts=artifact_paths,
        parameters=parameter_record,
        repo_root=repo_root,
        hash_large_files=args.hash_model_weights,
    )
    run_manifest.update({
        "prompt_sha256": hashlib.sha256(PROMPT_TEMPLATE.encode("utf-8")).hexdigest(),
        "train_records": len(manifest),
        "train_label_counts": dict(sorted(Counter(str(r["label"]) for r in manifest).items())),
        "eval_records": len(eval_records),
        "eval_label_counts": dict(sorted(Counter(str(r["label"]) for r in eval_records).items())),
        "train_precheck": train_precheck["stats"],
        "eval_precheck": eval_precheck["stats"] if eval_precheck else None,
    })
    run_manifest_path = output_dir / "run_manifest.json"
    run_manifest_path.write_text(
        json.dumps(run_manifest, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(f"Training on {len(manifest)} samples ({'4-bit QLoRA' if use_4bit else 'bf16 LoRA'}, {args.epochs} epoch, batch={args.batch_size}, lr={args.lr})", file=sys.stderr)

    processor = AutoProcessor.from_pretrained(
        args.model,
        cache_dir=args.cache_dir,
        trust_remote_code=True,
        use_fast=False,
    )
    configure_image_processor_max_pixels(processor.image_processor, args.max_pixels)

    load_kwargs = dict(dtype=torch.bfloat16, device_map=device_map, trust_remote_code=True, cache_dir=args.cache_dir)
    if quant_cfg is not None:
        load_kwargs["quantization_config"] = quant_cfg
    model = Qwen2VLForConditionalGeneration.from_pretrained(args.model, **load_kwargs)

    # 量化基座需 prepare_for_kbit + gradient checkpointing 省激活显存
    if use_4bit:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model)
        model.gradient_checkpointing_enable()

    lora_config = LoraConfig(
        r=args.lora_rank, lora_alpha=args.lora_alpha,
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
        lora_dropout=0.05, bias="none", task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    class FireVisionDataset(torch.utils.data.Dataset):
        def __init__(self, records, image_dir, source_map):
            self.records = records
            self.image_dir = Path(image_dir) if image_dir is not None else None
            self.source_map = dict(source_map)
            self.strict = bool(source_map)

        def __len__(self): return len(self.records)

        def __getitem__(self, i):
            r = self.records[i]
            src = str(r.get("source", ""))
            if src in self.source_map:
                d = Path(self.source_map[src]) / r["file_name"]
            elif self.strict:
                raise KeyError(
                    f"manifest source={src!r} 未在 --source-root 映射中"
                    f"（已知 keys: {sorted(self.source_map)}）"
                )
            else:
                if self.image_dir is None:
                    raise RuntimeError("single-source fallback requires --images-dir")
                d = self.image_dir / r["file_name"]
            return {
                "image_path": str(d),
                "prompt": PROMPT_TEMPLATE,
                "target": label_to_target_text(int(r["label"])),
            }

    def base_collate(batch):
        msgs, texts, imgs = [], [], []
        for it in batch:
            msgs.append([
                {"role":"user","content":[{"type":"image","image":it["image_path"]},{"type":"text","text":it["prompt"]}]},
                {"role":"assistant","content":[{"type":"text","text":it["target"]}]},
            ])
            texts.append(processor.apply_chat_template(msgs[-1], tokenize=False, add_generation_prompt=False))
            imgs.append(it["image_path"])
        return processor(text=texts, images=imgs, padding=True, return_tensors="pt")

    collate = build_collator(processor, mask_prompt=True, target_len=3)

    neftune_stats = {"applications": 0}
    if args.neftune_noise_alpha > 0:
        neftune_hook = build_neftune_hook(
            torch, args.neftune_noise_alpha, neftune_stats,
        )
        try:
            model.get_input_embeddings().register_forward_hook(neftune_hook)
        except Exception as e:
            raise RuntimeError(f"NEFTune 输出钩子注册失败：{e}") from e

    training_args_kwargs = dict(
        output_dir=str(output_dir / "trainer"),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        seed=args.seed,
        data_seed=args.seed,
        warmup_ratio=0.05,
        bf16=True,
        logging_strategy="steps", logging_steps=1, logging_first_step=True,
        logging_nan_inf_filter=False,
        save_strategy="epoch" if eval_records else "steps",
        save_steps=100, save_total_limit=2,
        report_to=[], remove_unused_columns=False,
    )
    if args.max_steps and args.max_steps > 0:
        training_args_kwargs["max_steps"] = args.max_steps
    training_args = TrainingArguments(**training_args_kwargs)


    class _ProgressLogCallback(transformers.TrainerCallback):
        """Writes a JSON status line per step for stall detection."""

        def __init__(self, log_path: Path):
            self.log_path = log_path

        def on_log(self, training_args, state, control, logs=None, **kwargs):
            payload = build_progress_record(state, logs)
            if payload is None:
                return
            if (
                args.neftune_noise_alpha > 0
                and payload["loss_key"] == "loss"
                and neftune_stats["applications"] == 0
            ):
                raise RuntimeError("NEFTune 已启用，但首个训练 loss 前应用次数仍为 0")
            try:
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            except OSError as exc:
                print(f"  [warn] 训练进度日志写入失败：{exc}", file=sys.stderr)


    class _EvaluationCallback(transformers.TrainerCallback):
        """在 epoch 结束时运行图像级验证，并执行坍缩检测与早停。"""

        def __init__(self):
            self.guard = EvaluationGuard(
                patience=args.early_stop_patience,
                min_delta=args.early_stop_min_delta,
                min_positive_rate=args.collapse_min_positive_rate,
                max_positive_rate=args.collapse_max_positive_rate,
            )
            self.history: list[dict] = []
            self.evaluated_epochs: set[int] = set()

        def on_epoch_end(self, training_args, state, control, model=None, **kwargs):
            epoch = int(round(float(state.epoch or 0)))
            if (
                not eval_records
                or epoch < 1
                or epoch % args.eval_every_epochs != 0
                or epoch in self.evaluated_epochs
            ):
                return control
            self.evaluated_epochs.add(epoch)
            started = time.time()
            predictions = evaluate_model_records(
                model,
                processor,
                eval_records,
                args.eval_images_dir,
                args.device,
                args.eval_max_new_tokens,
            )
            metrics = compute_eval_metrics(predictions)
            metrics.update({
                "epoch": epoch,
                "global_step": int(state.global_step),
                "elapsed_seconds": round(time.time() - started, 3),
                "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            })
            eval_dir = output_dir / "eval"
            eval_dir.mkdir(exist_ok=True)
            prediction_path = eval_dir / f"epoch_{epoch:03d}_predictions.csv"
            fields = [
                "file_name", "true_label", "category", "split",
                "pred", "raw_answer",
            ]
            with prediction_path.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(predictions)
            (eval_dir / f"epoch_{epoch:03d}_metrics.json").write_text(
                json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8",
            )
            with (eval_dir / "history.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(metrics, ensure_ascii=False) + "\n")
            self.history.append(metrics)
            stop_reason = self.guard.update(metrics, epoch)
            print(
                f"[eval epoch={epoch}] F1={metrics['f1']:.4f} "
                f"P={metrics['precision']:.4f} R={metrics['recall']:.4f} "
                f"positive_rate={metrics['positive_rate']:.4f}",
                file=sys.stderr,
            )
            control.should_save = True
            if stop_reason:
                print(f"[stop] {stop_reason}", file=sys.stderr)
                control.should_training_stop = True
            return control


    # Callbacks
    progress_log_path = output_dir / "progress_log.jsonl"
    my_callbacks = [_ProgressLogCallback(progress_log_path)]
    eval_callback = _EvaluationCallback() if eval_records else None
    if eval_callback:
        my_callbacks.append(eval_callback)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=FireVisionDataset(manifest, args.images_dir, source_map),
        data_collator=lambda b: collate(base_collate(b)),
        callbacks=my_callbacks,
    )
    trainer.train()
    model.save_pretrained(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))
    stop_reason = eval_callback.guard.stop_reason if eval_callback else None
    best_f1 = eval_callback.guard.best_f1 if eval_callback else None
    best_epoch = eval_callback.guard.best_epoch if eval_callback else None
    best_significant_f1 = eval_callback.guard.best_significant_f1 if eval_callback else None
    best_significant_epoch = eval_callback.guard.best_significant_epoch if eval_callback else None
    adapter_record = artifact_identity(adapter_dir, hash_large_files=True)
    run_manifest["completion"] = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "global_step": int(trainer.state.global_step),
        "completed_epochs": float(trainer.state.epoch or 0),
        "stop_reason": stop_reason or "completed_requested_epochs",
        "best_eval_f1": best_f1,
        "best_eval_epoch": best_epoch,
        "best_significant_eval_f1": best_significant_f1,
        "best_significant_eval_epoch": best_significant_epoch,
        "adapter": adapter_record,
    }
    run_manifest_path.write_text(
        json.dumps(run_manifest, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    train_complete = {
        "n_samples": len(manifest), "epochs": args.epochs,
        "completed_epochs": float(trainer.state.epoch or 0),
        "global_step": int(trainer.state.global_step),
        "lora_rank": args.lora_rank, "lora_alpha": args.lora_alpha,
        "model": args.model, "mask_prompt": True,
        "neftune_noise_alpha": args.neftune_noise_alpha,
        "neftune_applications": neftune_stats["applications"],
        "eval_samples": len(eval_records),
        "best_eval_f1": best_f1,
        "best_eval_epoch": best_epoch,
        "best_significant_eval_f1": best_significant_f1,
        "best_significant_eval_epoch": best_significant_epoch,
        "stop_reason": stop_reason or "completed_requested_epochs",
        "run_manifest_sha256": hashlib.sha256(run_manifest_path.read_bytes()).hexdigest(),
        "adapter_identity_sha256": adapter_record.get("identity_sha256"),
    }
    (output_dir / "train_complete.json").write_text(
        json.dumps(train_complete, ensure_ascii=False, indent=2), encoding="utf-8",
    )


if __name__ == "__main__":
    main()
