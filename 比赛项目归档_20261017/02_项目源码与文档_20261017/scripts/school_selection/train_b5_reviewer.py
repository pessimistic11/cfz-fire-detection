"""Train source-isolated B5 MobileNetV3-Small folds and emit label-blind image predictions."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from scripts.school_selection.build_b5_crops import expand_box, proposal_boxes, read_jsonl
from scripts.school_selection.generate_b5_oof_proposals import PROJECT_ROOT, config_sha256


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "school_selection_20260826" / "b5_candidate_reviewer.json"
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "b5_20260826_v2" / "crop_manifest.csv"
DEFAULT_PROPOSALS = PROJECT_ROOT / "runs" / "school_selection_20260826" / "stage4" / "b5_oof_proposals_formal_v2.jsonl"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def fuse_candidate_reviewer(b0_label: int, b0_score: float, candidate_probs: list[float], fusion: dict) -> tuple[int, str]:
    if b0_label == 0:
        return 0, "b0_negative_protected_no_rescue"
    if b0_score > float(fusion["review_score_max"]):
        return 1, "high_confidence_b0_positive_protected"
    if not candidate_probs:
        return 1, "no_valid_candidate_b0_fallback"
    threshold = float(fusion["candidate_visible_fire_probability_min"])
    if bool(fusion["veto_when_all_candidates_below_threshold"]) and max(candidate_probs) < threshold:
        return 0, "b5_all_candidates_non_fire_veto"
    return 1, "b5_visible_fire_or_b0_fallback"


class CropDataset(Dataset):
    def __init__(self, root: Path, rows: list[dict], transform) -> None:
        self.root = root
        self.rows = rows
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        with Image.open(self.root / row["crop_file"]) as opened:
            image = opened.convert("RGB")
        return self.transform(image), int(row["label"])


def build_transforms(config: dict):
    size = int(config["crop_policy"]["input_size"])
    aug = config["training"]["augmentation"]
    normalize = transforms.Normalize(aug["normalization_mean"], aug["normalization_std"])
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(
            size,
            scale=tuple(aug["random_resized_crop_scale"]),
            ratio=tuple(aug["random_resized_crop_ratio"]),
        ),
        transforms.RandomHorizontalFlip(float(aug["horizontal_flip_probability"])),
        transforms.ColorJitter(**aug["color_jitter"]),
        transforms.ToTensor(),
        normalize,
    ])
    eval_transform = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), normalize])
    return train_transform, eval_transform


def build_model(pretrained: bool) -> nn.Module:
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
    return model


def load_manifest(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or any(int(row["fold"]) not in range(5) for row in rows):
        raise ValueError("invalid or empty B5 crop manifest")
    return rows


def checkpoint_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train_one_fold(
    *,
    fold: int,
    config: dict,
    manifest_path: Path,
    proposals_path: Path,
    output_root: Path,
    device: torch.device,
    dry_run: bool,
    max_train_batches: int | None,
    max_eval_images: int | None,
) -> dict:
    fold_seed = int(config["training"]["seed"]) + fold
    seed_everything(fold_seed)
    all_rows = load_manifest(manifest_path)
    train_rows = [row for row in all_rows if int(row["fold"]) != fold]
    heldout_rows = [row for row in all_rows if int(row["fold"]) == fold]
    train_families = {row["source_family"] for row in train_rows}
    heldout_families = {row["source_family"] for row in heldout_rows}
    if train_families & heldout_families:
        raise ValueError(f"source-family leakage in fold {fold}")
    train_transform, eval_transform = build_transforms(config)
    dataset = CropDataset(manifest_path.parent, train_rows, train_transform)
    labels = [int(row["label"]) for row in train_rows]
    counts = np.bincount(labels, minlength=2)
    if np.any(counts == 0):
        raise ValueError(f"fold {fold} training split is missing a class")
    sample_weights = [1.0 / counts[label] for label in labels]
    generator = torch.Generator().manual_seed(fold_seed)
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True, generator=generator)
    workers = 0 if dry_run or os.name == "nt" else int(config["training"]["num_workers"])
    loader = DataLoader(
        dataset,
        batch_size=int(config["training"]["batch_size"]),
        sampler=sampler,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )
    model = build_model(pretrained=not dry_run).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    formal_epochs = int(config["training"]["epochs"])
    epochs = 1 if dry_run else formal_epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    use_amp = bool(config["training"]["automatic_mixed_precision"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    logs = []
    started = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        loss_sum = 0.0
        members = 0
        for batch_index, (images, targets) in enumerate(loader):
            if max_train_batches is not None and batch_index >= max_train_batches:
                break
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss in fold {fold}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach()) * len(images)
            members += len(images)
        scheduler.step()
        logs.append({"epoch": epoch + 1, "train_loss": loss_sum / max(members, 1), "members": members})

    fold_dir = output_root / f"fold{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = fold_dir / "final_epoch.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "fold": fold,
        "seed": fold_seed,
        "config_sha256": config_sha256(config),
        "dry_run": dry_run,
        "epochs": epochs,
    }, checkpoint)
    (fold_dir / "train_log.json").write_text(json.dumps(logs, ensure_ascii=False, indent=2), encoding="utf-8")

    proposals = [record for record in read_jsonl(proposals_path) if int(record["fold"]) == fold]
    if max_eval_images is not None:
        proposals = proposals[:max_eval_images]
    images_dir = PROJECT_ROOT / config["images_dir"]
    policy = config["crop_policy"]
    predictions = []
    model.eval()
    with torch.inference_mode():
        for record in proposals:
            boxes = proposal_boxes(
                record,
                float(policy["proposal_confidence_min"]),
                float(policy["proposal_nms_iou"]),
                int(policy["max_proposals_per_image"]),
            )
            probs: list[float] = []
            eligible = int(record["final_label"]) == 1 and float(record["global_ensemble_score"]) <= float(config["fusion"]["review_score_max"])
            if eligible and boxes:
                with Image.open(images_dir / record["file_name"]) as opened:
                    image = opened.convert("RGB")
                    tensors = [eval_transform(image.crop(expand_box(box, *image.size, float(policy["context_expansion_fraction"])))) for box in boxes]
                batch = torch.stack(tensors).to(device)
                logits = model(batch)
                probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().tolist()
            b5_label, reason = fuse_candidate_reviewer(
                int(record["final_label"]), float(record["global_ensemble_score"]), probs, config["fusion"]
            )
            predictions.append({
                "schema_version": 1,
                "file_name": record["file_name"],
                "fold": fold,
                "source_family": record["source_family"],
                "original_sha256": record["original_sha256"],
                "b0_label": int(record["final_label"]),
                "b0_score": float(record["global_ensemble_score"]),
                "review_eligible": eligible,
                "candidate_visible_fire_probabilities": probs,
                "b5_label": b5_label,
                "fusion_reason": reason,
                "label_blinded": True,
                "eligible_for_promotion_metrics": not dry_run,
                "config_sha256": config_sha256(config),
            })
    prediction_path = fold_dir / "label_blind_predictions.jsonl"
    with prediction_path.open("w", encoding="utf-8") as handle:
        for item in predictions:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    onnx_path = fold_dir / "mobilenet_v3_small.onnx"
    dummy = torch.zeros(1, 3, int(policy["input_size"]), int(policy["input_size"]), device=device)
    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    summary = {
        "fold": fold,
        "dry_run": dry_run,
        "train_crops": len(train_rows),
        "heldout_crops_not_used_for_training": len(heldout_rows),
        "train_source_families": sorted(train_families),
        "heldout_source_families": sorted(heldout_families),
        "prediction_images": len(predictions),
        "finite_last_loss": bool(logs and np.isfinite(logs[-1]["train_loss"])),
        "checkpoint_sha256": checkpoint_sha(checkpoint),
        "onnx_sha256": checkpoint_sha(onnx_path),
        "elapsed_seconds": time.perf_counter() - started,
    }
    (fold_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--proposals-jsonl", type=Path, default=DEFAULT_PROPOSALS)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fold", type=int, choices=range(5))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--max-eval-images", type=int)
    args = parser.parse_args()
    try:
        import onnx  # noqa: F401 -- fail before training instead of after a fold
    except ImportError as exc:
        raise RuntimeError("ONNX is required before B5 training; install requirements-b5-reviewer.txt") from exc
    if args.dry_run and args.fold is None:
        raise ValueError("dry-run requires one explicit --fold")
    if not args.dry_run and (args.max_train_batches is not None or args.max_eval_images is not None):
        raise ValueError("formal training forbids partial batch/image limits")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    folds = [args.fold] if args.fold is not None else list(range(int(config["training"]["outer_folds"])))
    summaries = [train_one_fold(
        fold=fold,
        config=config,
        manifest_path=args.manifest,
        proposals_path=args.proposals_jsonl,
        output_root=args.output_dir,
        device=device,
        dry_run=args.dry_run,
        max_train_batches=args.max_train_batches,
        max_eval_images=args.max_eval_images,
    ) for fold in folds]
    print(json.dumps({"ok": True, "device": str(device), "folds": summaries}, ensure_ascii=False))


if __name__ == "__main__":
    main()
