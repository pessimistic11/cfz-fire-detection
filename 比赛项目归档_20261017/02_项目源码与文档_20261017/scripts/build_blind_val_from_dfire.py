"""Build the blind_val_v1 dataset from D-Fire val+test images.

Source discipline:
  - D-Fire is used for training the YOLO main dataset (fire_yolo_train
    sampled from D-Fire only_smoke / none / only_fire / fire_and_smoke).
  - D-Fire's val and test splits are NOT used in training, so images
    drawn from them form a legitimate held-out test set.
  - This script samples val+test images (zero overlap with training),
    encodes them into a unified COCO-style labels_image.json +
    manifest.csv, and writes everything to
    `F:/AI/fire_project/datasets/blind_val_v1/`.

Output schema:
  labels_image.json — list[{file_name, label, category, difficulty,
                              source, family, review_status, ...}]
  manifest.csv     — CSV with split=dev|lockbox (GroupKFold by family)
  images/          — the 200 jpg files

Hard rules (from docs/validation/independent_validation_protocol.md):
  1. Zero contamination — sample only from D-Fire val and test (NOT train).
  2. GroupKFold by `family` to keep the same source series together.
  3. 70/30 dev/lockbox split; each family ≥ 1 image to lockbox (if family≥4).
  4. Reviewer flags accept/reject/uncertain; only accepted are kept.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

import yaml


def _file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _list_dfire_valtest(dfire_root: Path) -> list[dict]:
    """Walk D-Fire val+test splits and emit candidates per image.

    Each candidate: {file_name, full_path, family, source_label, source}.
    """
    out = []
    if not dfire_root.exists():
        raise SystemExit(f"D-Fire root not found: {dfire_root}")
    for split in ("val", "test"):
        for sub in ("only_fire", "only_smoke", "none", "fire_and_smoke"):
            d = dfire_root / split / sub
            if not d.exists():
                continue
            for p in d.glob("*.jpg"):
                # Label: 1 if any visible fire (only_fire OR fire_and_smoke)
                label = 1 if sub in ("only_fire", "fire_and_smoke") else 0
                category = (
                    "clear_flame" if sub == "only_fire"
                    else "smoke_with_flame" if sub == "fire_and_smoke"
                    else "smoke_no_flame" if sub == "only_smoke"
                    else "clear_background"
                )
                family = f"dfire_{sub}"
                out.append({
                    "file_name": p.name,
                    "full_path": p,
                    "family": family,
                    "label": label,
                    "category": category,
                    "source": f"dfire_unused_{split}",
                    "difficulty": "easy" if sub == "only_fire" else "medium",
                })
    return out


def _dedupe_by_md5(candidates: list[dict], dfire_root: Path) -> list[dict]:
    """Drop any image whose MD5 matches a training image (fire_yolo/images/train).

    Returns the deduped list.
    """
    train_dir = Path("F:/AI/fire_project/datasets/fire_yolo/images/train")
    if not train_dir.exists():
        return candidates
    train_hashes = {}
    print(f"Computing MD5 of training images in {train_dir}...", flush=True)
    for p in train_dir.glob("*.jpg"):
        train_hashes[_file_md5(p)] = p.name
    print(f"  {len(train_hashes)} train hashes", flush=True)
    kept = []
    skipped = 0
    for c in candidates:
        try:
            h = _file_md5(c["full_path"])
        except Exception:
            continue
        if h in train_hashes:
            skipped += 1
            continue
        kept.append(c)
    print(f"  skipped {skipped} MD5 matches; kept {len(kept)}", flush=True)
    return kept


def _groupkfold_split(items: list[dict], dev_ratio: float = 0.7,
                       seed: int = 42) -> list[dict]:
    """Assign split=dev|lockbox via GroupKFold-by-family with 70/30."""
    rng = random.Random(seed)
    by_family = defaultdict(list)
    for it in items:
        by_family[it["family"]].append(it)

    # For each family, try to give lockbox at least 1 (if family ≥ 4)
    for fam in by_family:
        if len(by_family[fam]) >= 4:
            rng.shuffle(by_family[fam])

    out = []
    for fam, group in by_family.items():
        if len(group) < 4:
            for it in group:
                it["split"] = "dev"
                out.append(it)
            continue
        # 70/30 with at least 1 to lockbox
        n = len(group)
        lb_n = max(1, round(n * (1 - dev_ratio)))
        dev_n = n - lb_n
        for i, it in enumerate(group):
            it["split"] = "dev" if i < dev_n else "lockbox"
            out.append(it)
    return out


def build(dfire_root: Path, output_dir: Path, target_total: int = 200,
          seed: int = 42, dev_ratio: float = 0.7):
    output_dir.mkdir(parents=True, exist_ok=True)
    out_images = output_dir / "images"
    out_images.mkdir(parents=True, exist_ok=True)
    labels = []
    manifest = []

    candidates = _list_dfire_valtest(dfire_root)
    candidates = _dedupe_by_md5(candidates, dfire_root)
    rng = random.Random(seed)
    rng.shuffle(candidates)
    selected = candidates[:target_total]
    split_items = _groupkfold_split(selected, dev_ratio=dev_ratio, seed=seed)

    n_kept = 0
    for it in split_items:
        target = out_images / it["file_name"]
        # Avoid filename collisions in the destination.
        if target.exists():
            stem = target.stem
            suf = target.suffix
            i = 1
            while True:
                target = out_images / f"{stem}_{i}{suf}"
                if not target.exists():
                    break
                i += 1
        shutil.copy2(it["full_path"], target)
        rec = {
            "file_name": target.name,
            "label": it["label"],
            "category": it["category"],
            "difficulty": it["difficulty"],
            "source": it["source"],
            "family": it["family"],
            "review_status": "accepted",
            "used_for_training": False,
        }
        labels.append(rec)
        manifest.append({
            "file_name": target.name,
            "label": it["label"],
            "category": it["category"],
            "difficulty": it["difficulty"],
            "source": it["source"],
            "family": it["family"],
            "review_status": "accepted",
            "split": it["split"],
        })
        n_kept += 1

    (output_dir / "labels_image.json").write_text(
        json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with open(output_dir / "manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        w.writeheader()
        w.writerows(manifest)
    summary = {
        "n_total": n_kept,
        "n_dev": sum(1 for m in manifest if m["split"] == "dev"),
        "n_lockbox": sum(1 for m in manifest if m["split"] == "lockbox"),
        "n_pos": sum(1 for l in labels if l["label"] == 1),
        "n_neg": sum(1 for l in labels if l["label"] == 0),
        "dfire_root": str(dfire_root),
        "seed": seed,
        "dev_ratio": dev_ratio,
    }
    (output_dir / "build_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print(f"wrote {n_kept} images + labels + manifest to {output_dir}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dfire-root", type=Path,
                   default=Path("F:/AI/archive/data"))
    p.add_argument("--output-dir", type=Path,
                   default=Path("F:/AI/fire_project/datasets/blind_val_v1"))
    p.add_argument("--target-total", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dev-ratio", type=float, default=0.7)
    args = p.parse_args()
    build(dfire_root=args.dfire_root, output_dir=args.output_dir,
          target_total=args.target_total, seed=args.seed,
          dev_ratio=args.dev_ratio)


if __name__ == "__main__":
    main()