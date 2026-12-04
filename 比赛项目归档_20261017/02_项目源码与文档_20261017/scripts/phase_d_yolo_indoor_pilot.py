"""Train the pre-registered Phase D YOLO11n Indoor v2 pilot."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import traceback
from pathlib import Path

from scripts.phase_b_yolo_official880 import (
    BATCH, CLOSE_MOSAIC, EPOCHS, IMGSZ, LR0, MIXUP, MOSAIC, _sha256_file,
)

SEED = 20260721
DATASET_ROOT = Path(r"F:\AI\fire_project\datasets\yolo_indoor_pilot_v1_20260813")
DATA_YAML = DATASET_ROOT / "data.yaml"
BASE_MODEL = Path(r"C:\Users\34756\Desktop\yolo11n.pt")
OUTPUT_ROOT = Path(r"F:\AI\fire_project\runs\phase_d_20260813")
RUN_NAME = f"yolo11n_official880_indoor293_seed{SEED}"


def _read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def build_run_manifest(data_yaml: Path, base_model: Path, run_dir: Path) -> dict:
    root = data_yaml.parent
    train_rows = _read_manifest(root / "train_manifest.csv")
    val_rows = _read_manifest(root / "val_manifest.csv")
    counts = {
        "official_train": sum(row["source"] == "official" for row in train_rows),
        "indoor_fire": sum(row["source"] == "indoor" and row["image_label"] == "1" for row in train_rows),
        "indoor_smoke_only": sum(row["source"] == "indoor" and row["image_label"] == "0" for row in train_rows),
        "train_total": len(train_rows),
        "official_val": len(val_rows),
    }
    expected = {
        "official_train": 880, "indoor_fire": 220, "indoor_smoke_only": 73,
        "train_total": 1173, "official_val": 220,
    }
    if counts != expected:
        raise ValueError(f"Phase D dataset counts differ: expected {expected}, got {counts}")
    build_summary = json.loads((root / "build_summary.json").read_text(encoding="utf-8"))
    if build_summary["train_val_sha_intersection"] != 0:
        raise ValueError("Phase D train/dev SHA intersection is nonzero")
    if build_summary["selected_indoor_holdout_sha_intersection"] != 0:
        raise ValueError("selected Indoor train overlaps Indoor holdout")
    return {
        "kind": "phase_d_yolo_indoor_pilot",
        "seed": SEED,
        "run_name": run_dir.name,
        "data_yaml": str(data_yaml),
        "data_yaml_sha256": _sha256_file(data_yaml),
        "train_manifest_sha256": _sha256_file(root / "train_manifest.csv"),
        "val_manifest_sha256": _sha256_file(root / "val_manifest.csv"),
        "build_summary_sha256": _sha256_file(root / "build_summary.json"),
        "base_model": str(base_model),
        "base_model_sha256": _sha256_file(base_model),
        "runner_sha256": _sha256_file(Path(__file__)),
        "dataset_counts": counts,
        "hyperparameters": {
            "imgsz": IMGSZ, "epochs": EPOCHS, "batch": BATCH,
            "optimizer": "auto", "lr0": LR0, "mosaic": MOSAIC,
            "close_mosaic": CLOSE_MOSAIC, "mixup": MIXUP,
            "workers": 0, "deterministic": True,
        },
        "paired_phase_b_baseline": {
            "seed": SEED, "f1": 0.9208211143695015,
            "recall": 0.9075144508670521, "fp": 11,
            "preferred_min_f1": 0.9258211143695015,
            "minimum_recall": 0.9025144508670521, "maximum_fp": 13,
            "minimum_indoor_fire_recall": 0.85,
            "minimum_indoor_smoke_specificity": 0.85,
        },
        "selection_provenance": "pre_registered_indoor_v2_mixed_pilot",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-yaml", type=Path, default=DATA_YAML)
    parser.add_argument("--base-model", type=Path, default=BASE_MODEL)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.data_yaml.is_file() or not args.base_model.is_file():
        parser.error("data.yaml or base model missing")
    run_dir = args.output_root / RUN_NAME
    if run_dir.exists():
        raise FileExistsError(f"refuse existing run directory: {run_dir}")
    manifest = build_run_manifest(args.data_yaml, args.base_model, run_dir)
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0

    run_dir.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(run_dir.parent / "_ultralytics_cfg"))
    start = time.time()
    try:
        from ultralytics import YOLO
        YOLO(str(args.base_model)).train(
            data=str(args.data_yaml), imgsz=IMGSZ, epochs=EPOCHS, batch=BATCH,
            seed=SEED, deterministic=True, lr0=LR0, optimizer="auto",
            mosaic=MOSAIC, close_mosaic=CLOSE_MOSAIC, mixup=MIXUP,
            project=str(run_dir.parent), name=run_dir.name, exist_ok=False,
            save=True, save_period=-1, patience=15, workers=0, device=0,
            plots=False, verbose=True,
        )
    except Exception as exc:
        run_dir.mkdir(parents=True, exist_ok=True)
        failure = {
            "kind": "phase_d_train_failed", "seed": SEED, "exit_code": 1,
            "error_type": type(exc).__name__, "error": str(exc),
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
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    completion = {
        "kind": "phase_d_train_complete", "seed": SEED, "exit_code": 0,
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
