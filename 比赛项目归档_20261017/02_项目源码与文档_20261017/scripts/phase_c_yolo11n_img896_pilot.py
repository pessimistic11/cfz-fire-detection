"""Train the pre-registered Phase C YOLO11n 896px single-seed pilot."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

from scripts.phase_b_yolo_official880 import (
    BATCH,
    CLOSE_MOSAIC,
    EPOCHS,
    LR0,
    MIXUP,
    MOSAIC,
    _check_train_val_sha_intersection,
    _sha256_file,
)

SEED = 20260721
IMGSZ = 896
BASELINE_F1 = 0.9208211143695015
BASELINE_FP = 11
BASELINE_SMALL_RECALL = 0.8860759493670886
MIN_F1 = BASELINE_F1 + 0.005
MAX_FP = BASELINE_FP + 2
MIN_SMALL_RECALL = BASELINE_SMALL_RECALL + 0.05
DATA_YAML = Path(r"F:\AI\fire_project\datasets\fire_yolo\data.yaml")
BASE_MODEL = Path(r"C:\Users\34756\Desktop\yolo11n.pt")
OUTPUT_ROOT = Path(r"F:\AI\fire_project\runs\phase_c_20260810")
RUN_NAME = f"yolo11n_img896_seed{SEED}"


def build_run_manifest(*, data_yaml: Path, base_model: Path, run_dir: Path) -> dict:
    images_dir = data_yaml.parent / "images"
    split = _check_train_val_sha_intersection(images_dir)
    if split["train_members"] != 880 or split["val_members"] != 220:
        raise RuntimeError(
            "official split must contain 880 train / 220 val images; "
            f"got {split['train_members']} / {split['val_members']}"
        )
    if split["intersection"] != 0:
        raise RuntimeError(f"train/dev SHA intersection must be zero, got {split['intersection']}")
    return {
        "kind": "phase_c_yolo11n_img896_resolution_pilot",
        "seed": SEED,
        "run_name": run_dir.name,
        "data_yaml": str(data_yaml),
        "data_yaml_sha256": _sha256_file(data_yaml),
        "base_model": str(base_model),
        "base_model_sha256": _sha256_file(base_model),
        "runner_sha256": _sha256_file(Path(__file__)),
        "split_check": split,
        "hyperparameters": {
            "imgsz": IMGSZ,
            "epochs": EPOCHS,
            "batch": BATCH,
            "optimizer": "auto",
            "lr0": LR0,
            "mosaic": MOSAIC,
            "close_mosaic": CLOSE_MOSAIC,
            "mixup": MIXUP,
            "workers": 0,
            "deterministic": True,
        },
        "paired_phase_b_baseline": {
            "seed": SEED,
            "f1": BASELINE_F1,
            "fp": BASELINE_FP,
            "small_bbox_bucket": "le_0.001",
            "small_bbox_recall": BASELINE_SMALL_RECALL,
            "promotion_min_f1": MIN_F1,
            "promotion_max_fp": MAX_FP,
            "promotion_min_small_recall": MIN_SMALL_RECALL,
        },
        "selection_provenance": "pre_registered_resolution_change",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-yaml", type=Path, default=DATA_YAML)
    parser.add_argument("--base-model", type=Path, default=BASE_MODEL)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if not args.data_yaml.is_file():
        parser.error(f"data.yaml not found: {args.data_yaml}")
    if not args.base_model.is_file():
        parser.error(f"base model not found: {args.base_model}")
    run_dir = args.output_root / RUN_NAME
    if run_dir.exists():
        raise FileExistsError(f"refuse existing run directory: {run_dir}")
    manifest = build_run_manifest(
        data_yaml=args.data_yaml,
        base_model=args.base_model,
        run_dir=run_dir,
    )
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0

    run_dir.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(run_dir.parent / "_ultralytics_cfg"))
    start = time.time()
    try:
        from ultralytics import YOLO

        YOLO(str(args.base_model)).train(
            data=str(args.data_yaml),
            imgsz=IMGSZ,
            epochs=EPOCHS,
            batch=BATCH,
            seed=SEED,
            deterministic=True,
            lr0=LR0,
            optimizer="auto",
            mosaic=MOSAIC,
            close_mosaic=CLOSE_MOSAIC,
            mixup=MIXUP,
            project=str(run_dir.parent),
            name=run_dir.name,
            exist_ok=False,
            save=True,
            save_period=-1,
            patience=15,
            workers=0,
            device=0,
            plots=False,
            verbose=True,
        )
    except Exception as exc:
        run_dir.mkdir(parents=True, exist_ok=True)
        failure = {
            "kind": "phase_c_train_failed",
            "seed": SEED,
            "exit_code": 1,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        (run_dir / "train_failed.json").write_text(
            json.dumps(failure, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        raise

    manifest_path = run_dir / "run_manifest.json"
    manifest.update({
        "training_seconds": time.time() - start,
        "args_yaml_sha256": _sha256_file(run_dir / "args.yaml"),
        "results_csv_sha256": _sha256_file(run_dir / "results.csv"),
        "best_pt_sha256": _sha256_file(run_dir / "weights" / "best.pt"),
        "last_pt_sha256": _sha256_file(run_dir / "weights" / "last.pt"),
    })
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    completion = {
        "kind": "phase_c_train_complete",
        "seed": SEED,
        "exit_code": 0,
        "run_manifest_sha256": _sha256_file(manifest_path),
        "best_pt_sha256": manifest["best_pt_sha256"],
    }
    (run_dir / "train_complete.json").write_text(
        json.dumps(completion, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(json.dumps(completion, ensure_ascii=False, indent=2), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
