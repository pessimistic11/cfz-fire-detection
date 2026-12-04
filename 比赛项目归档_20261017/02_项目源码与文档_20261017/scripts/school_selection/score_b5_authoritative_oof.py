"""Apply frozen B5 fold models on top of the authoritative N3 pooled OOF B0 scores."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch
from PIL import Image

from scripts.school_selection.build_b5_crops import expand_box, proposal_boxes, read_jsonl
from scripts.school_selection.generate_b5_oof_proposals import PROJECT_ROOT, config_sha256
from scripts.school_selection.train_b5_reviewer import build_model, build_transforms, fuse_candidate_reviewer


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "school_selection_20260826" / "b5_candidate_reviewer.json"
DEFAULT_B0 = PROJECT_ROOT / "runs" / "n3_20260820" / "recovered" / "extracted" / "n3_runs_20260820" / "calibration" / "pooled_oof_predictions.csv"
DEFAULT_PROPOSALS = PROJECT_ROOT / "runs" / "school_selection_20260826" / "stage4" / "b5_oof_proposals_formal_v2.jsonl"


def load_authoritative_b0(path: Path) -> dict[str, dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    # Deliberately project only prediction/provenance fields. The source CSV
    # also contains true_label for historical calibration, but B5 scoring must
    # not consume or copy it before the separate evaluation step.
    projected = {
        row["file_name"]: {
            "file_name": row["file_name"],
            "fold": int(row["fold"]),
            "source_family": row["source_family"],
            "ensemble_score": float(row["ensemble_score"]),
            "pred": int(row["pred"]),
        }
        for row in rows
    }
    if len(projected) != len(rows):
        raise ValueError("duplicate authoritative B0 file_name")
    return projected


def score(
    *, config: dict, b0_path: Path, proposals_path: Path, weights_root: Path, output_root: Path, device: torch.device
) -> dict:
    b0 = load_authoritative_b0(b0_path)
    proposals = {row["file_name"]: row for row in read_jsonl(proposals_path)}
    expected = int(config["expected_images"])
    if len(b0) != expected or len(proposals) != expected or set(b0) != set(proposals):
        raise ValueError("authoritative B0 and OOF proposals must cover the same 1100 images")
    policy = config["crop_policy"]
    _, eval_transform = build_transforms(config)
    images_dir = PROJECT_ROOT / config["images_dir"]
    digest = config_sha256(config)
    counts = {}
    for fold in range(5):
        model = build_model(False)
        checkpoint_path = weights_root / f"fold{fold}" / "final_epoch.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["fold"] != fold or checkpoint["dry_run"] or checkpoint["epochs"] != int(config["training"]["epochs"]):
            raise ValueError(f"invalid formal checkpoint metadata for fold {fold}")
        if checkpoint["config_sha256"] != digest:
            raise ValueError(f"checkpoint/config hash mismatch for fold {fold}")
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device).eval()
        members = sorted((row for row in b0.values() if row["fold"] == fold), key=lambda row: row["file_name"])
        output = []
        with torch.inference_mode():
            for base in members:
                proposal = proposals[base["file_name"]]
                if int(proposal["fold"]) != fold or proposal["source_family"] != base["source_family"]:
                    raise ValueError(f"proposal provenance mismatch for {base['file_name']}")
                boxes = proposal_boxes(
                    proposal,
                    float(policy["proposal_confidence_min"]),
                    float(policy["proposal_nms_iou"]),
                    int(policy["max_proposals_per_image"]),
                )
                eligible = base["pred"] == 1 and base["ensemble_score"] <= float(config["fusion"]["review_score_max"])
                probabilities: list[float] = []
                started = time.perf_counter()
                if eligible and boxes:
                    with Image.open(images_dir / base["file_name"]) as opened:
                        image = opened.convert("RGB")
                        tensors = [
                            eval_transform(image.crop(expand_box(box, *image.size, float(policy["context_expansion_fraction"]))))
                            for box in boxes
                        ]
                    probabilities = torch.softmax(model(torch.stack(tensors).to(device)), dim=1)[:, 1].cpu().tolist()
                b5_label, reason = fuse_candidate_reviewer(base["pred"], base["ensemble_score"], probabilities, config["fusion"])
                output.append({
                    "schema_version": 1,
                    "file_name": base["file_name"],
                    "fold": fold,
                    "source_family": base["source_family"],
                    "original_sha256": proposal["original_sha256"],
                    "b0_label": base["pred"],
                    "b0_score": base["ensemble_score"],
                    "b0_authority": "n3_frozen_pooled_oof_predictions",
                    "review_eligible": eligible,
                    "candidate_visible_fire_probabilities": probabilities,
                    "b5_label": b5_label,
                    "fusion_reason": reason,
                    "review_latency_ms": (time.perf_counter() - started) * 1000.0,
                    "label_blinded": True,
                    "eligible_for_promotion_metrics": True,
                    "config_sha256": digest,
                })
        fold_dir = output_root / f"fold{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        with (fold_dir / "label_blind_predictions.jsonl").open("w", encoding="utf-8") as handle:
            for row in output:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[str(fold)] = len(output)
    return {"ok": True, "members": sum(counts.values()), "fold_counts": counts, "b0_authority": "n3_frozen_pooled_oof_predictions"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--authoritative-b0", type=Path, default=DEFAULT_B0)
    parser.add_argument("--proposals-jsonl", type=Path, default=DEFAULT_PROPOSALS)
    parser.add_argument("--weights-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite scoring output: {args.output_dir}")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    print(json.dumps(score(
        config=config,
        b0_path=args.authoritative_b0,
        proposals_path=args.proposals_jsonl,
        weights_root=args.weights_root,
        output_root=args.output_dir,
        device=device,
    ), ensure_ascii=False))


if __name__ == "__main__":
    main()
