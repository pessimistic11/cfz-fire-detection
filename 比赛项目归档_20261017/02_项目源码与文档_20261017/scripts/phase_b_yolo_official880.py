"""Phase B strict YOLO official 880 baseline — three-seed driver.

Per docs/coordination/项目执行计划.md §8.2:
  * Single architecture: yolo11n
  * Three fixed seeds: 20260721 / 20260722 / 20260723
  * Same official 880 train + 220 dev
  * Same hyper-params per §8.2 row:
        imgsz 640 / epochs 50 / batch 16 / optimizer auto /
        lr0 0.01 / mosaic 1.0 / close_mosaic 10 / mixup 0
  * Pre-registered threshold 0.11 for the primary metric (no dev
    threshold search in this script)
  * Each run writes its own output directory under
    F:\\AI\\fire_project\\runs\\phase_b_20260810\\<run_tag>\\.
  * Train/val SHA intersection is checked at startup (must be 0).

This script deliberately does NOT touch Indoor v1, Indoor v2, or
OpenFire. It only consumes the official 880/220 split.

Outputs per run:
  * weights/best.pt, weights/last.pt
  * args.yaml (ultralytics self-record)
  * results.csv, results.png
  * run_manifest.json (this script's own record)
  * per-image dev predictions + image-level metrics at threshold 0.11
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

# ---------------------------------------------------------------------------
# Constants per §8.2
# ---------------------------------------------------------------------------
SEEDS = (20260721, 20260722, 20260723)
IMGSZ = 640
EPOCHS = 50
BATCH = 16
LR0 = 0.01
MOSAIC = 1.0
CLOSE_MOSAIC = 10
MIXUP = 0.0
SUPPORTED_IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})
# Pre-registered public threshold per §8.2.3 (no dev search here)
PUBLIC_THRESHOLD = 0.11

BASE_MODEL = Path(r"C:\Users\34756\Desktop\yolo11n.pt")
DATA_YAML = Path(r"F:\AI\fire_project\datasets\fire_yolo\data.yaml")
OUTPUT_ROOT = Path(r"F:\AI\fire_project\runs\phase_b_20260810")

PYTHON_BIN = Path(r"F:\AI\fire_yolo\Scripts\python.exe")


@dataclass
class SeedSummary:
    seed: int
    run_dir: str
    best_map50: float | None
    best_map50_epoch: int | None
    final_map50: float | None
    final_epoch: int | None
    best_pt_sha256: str | None
    dev_image_level: dict
    training_seconds: float
    training_exit_code: int
    args_yaml_sha256: str | None
    manifest_path: str


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _iter_image_files(directory: Path) -> list[Path]:
    return sorted(
        (path for path in directory.iterdir()
         if path.is_file() and path.suffix.casefold() in SUPPORTED_IMAGE_SUFFIXES),
        key=lambda path: path.name.casefold(),
    )


def _check_train_val_sha_intersection(images_dir: Path) -> dict:
    """Return train/val SHA intersection stats. Per §8.2.1 must be 0."""
    train_hashes = set()
    val_hashes = set()
    train_dir = images_dir / "train"
    val_dir = images_dir / "val"
    train_files = _iter_image_files(train_dir)
    val_files = _iter_image_files(val_dir)
    for p in train_files:
        train_hashes.add(_sha256_file(p))
    for p in val_files:
        val_hashes.add(_sha256_file(p))
    intersection = train_hashes & val_hashes
    return {
        "train_unique": len(train_hashes),
        "val_unique": len(val_hashes),
        "train_members": len(train_files),
        "val_members": len(val_files),
        "intersection": len(intersection),
    }


def _run_ultralytics_train(
    seed: int, run_dir: Path, base_model: Path, data_yaml: Path
) -> dict:
    """Invoke ultralytics YOLO Python API and return process metadata."""
    # Use the Python API so we don't depend on `python -m ultralytics`.
    inner = f"""
import json, os, sys, time
os.environ.setdefault('YOLO_CONFIG_DIR', r'{run_dir / "_ultralytics_cfg"}')
from ultralytics import YOLO
start = time.time()
model = YOLO(r'{base_model}')
results = model.train(
    data=r'{data_yaml}',
    imgsz={IMGSZ}, epochs={EPOCHS}, batch={BATCH},
    seed={seed}, deterministic=True,
    lr0={LR0}, optimizer='auto',
    mosaic={MOSAIC}, close_mosaic={CLOSE_MOSAIC},
    mixup={MIXUP},
    project=r'{run_dir.parent}', name=r'{run_dir.name}',
    exist_ok=False,
    save=True, save_period=-1,
    patience=15,
    workers=4, device=0, verbose=True,
)
print(json.dumps({{'wall_seconds': time.time() - start}}))
"""
    start = time.time()
    env = os.environ.copy()
    env["YOLO_CONFIG_DIR"] = str(run_dir / "_ultralytics_cfg")
    env["PYTHONHASHSEED"] = str(seed)
    env["CUDA_LAUNCH_BLOCKING"] = "0"
    process = subprocess.run(
        [str(PYTHON_BIN), "-c", inner],
        env=env, capture_output=True, text=True,
    )
    end = time.time()
    log_path = run_dir / "ultralytics_stdout.log"
    log_path.write_text(process.stdout, encoding="utf-8", errors="replace")
    err_path = run_dir / "ultralytics_stderr.log"
    err_path.write_text(process.stderr, encoding="utf-8", errors="replace")
    return {
        "exit_code": process.returncode,
        "wall_seconds": end - start,
        "stdout_tail": process.stdout[-2000:],
        "stderr_tail": process.stderr[-2000:],
        "log_path": str(log_path),
        "err_path": str(err_path),
    }


def _parse_results_csv(run_dir: Path) -> dict:
    """Read ultralytics results.csv; return best/final mAP50 + epoch."""
    csv_path = run_dir / "results.csv"
    if not csv_path.exists():
        return {"best_map50": None, "best_map50_epoch": None,
                "final_map50": None, "final_epoch": None}
    rows = []
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            cleaned = {}
            for key, value in row.items():
                if key is None:
                    continue
                clean_key = key.strip()
                cleaned[clean_key] = value.strip() if value else ""
            rows.append(cleaned)
    if not rows:
        return {"best_map50": None, "best_map50_epoch": None,
                "final_map50": None, "final_epoch": None}
    best = None
    best_epoch = None
    for index, row in enumerate(rows, start=1):
        try:
            val = float(row.get("metrics/mAP50(B)", ""))
        except ValueError:
            continue
        if best is None or val > best:
            best = val
            best_epoch = index
    final = None
    final_epoch = None
    try:
        final = float(rows[-1].get("metrics/mAP50(B)", ""))
        final_epoch = len(rows)
    except ValueError:
        pass
    return {
        "best_map50": best,
        "best_map50_epoch": best_epoch,
        "final_map50": final,
        "final_epoch": final_epoch,
        "epochs_completed": len(rows),
    }


def _compute_image_level_metrics(
    run_dir: Path, val_images_dir: Path, val_image_json: Path,
    threshold: float,
) -> dict:
    """Run predict on val set at conf=0; aggregate by threshold to 0/1."""
    predict_dir = run_dir / "predict_dev"
    if predict_dir.exists():
        return {"error": f"refuse existing prediction directory: {predict_dir}"}
    best_pt = run_dir / "weights" / "best.pt"
    if not best_pt.exists():
        return {"error": "best.pt missing", "predict_dir": str(predict_dir)}
    inner = f"""
import os
os.environ.setdefault('YOLO_CONFIG_DIR', r'{run_dir / "_ultralytics_cfg"}')
from ultralytics import YOLO
YOLO(r'{best_pt}').predict(
    source=r'{val_images_dir}', conf=0.001, imgsz=640,
    save=False, save_txt=True, save_conf=True,
    project=r'{predict_dir.parent}', name=r'{predict_dir.name}',
    exist_ok=False, device=0, verbose=False,
)
"""
    cmd = [str(PYTHON_BIN), "-c", inner]
    process = subprocess.run(cmd, capture_output=True, text=True)
    if process.returncode != 0:
        return {
            "error": f"predict failed exit={process.returncode}",
            "stderr_tail": process.stderr[-1500:],
        }
    # ultralytics writes labels/*.txt next to images (sister 'labels' dir)
    label_dir = predict_dir / "labels"
    if not label_dir.exists():
        return {"error": f"label dir missing: {label_dir}"}
    # load image-level ground truth
    with val_image_json.open(encoding="utf-8-sig") as handle:
        gt_index: dict[str, int] = json.load(handle)
    tp = fp = fn = tn = 0
    per_image: list[dict] = []
    for image_path in _iter_image_files(val_images_dir):
        name = image_path.name
        label_path = label_dir / f"{image_path.stem}.txt"
        max_conf = 0.0
        if label_path.exists():
            with label_path.open(encoding="utf-8") as handle:
                for line in handle:
                    parts = line.strip().split()
                    if len(parts) >= 6:
                        try:
                            max_conf = max(max_conf, float(parts[5]))
                        except ValueError:
                            continue
        pred = 1 if max_conf >= threshold else 0
        if name not in gt_index:
            return {"error": f"dev image missing from GT index: {name}"}
        true_label = int(gt_index[name])
        if pred == 1 and true_label == 1:
            tp += 1
        elif pred == 1 and true_label == 0:
            fp += 1
        elif pred == 0 and true_label == 1:
            fn += 1
        else:
            tn += 1
        per_image.append({
            "file_name": name, "true_label": true_label,
            "max_conf": round(max_conf, 6), "pred": pred,
        })
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    positive_rate = (tp + fp) / (tp + fp + fn + tn) if (tp + fp + fn + tn) else 0.0
    return {
        "threshold": threshold,
        "n": tp + fp + fn + tn,
        "tp": tp, "fp": fn if False else fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1,
        "positive_rate": positive_rate,
        "per_image": per_image,
    }


def _sha_yaml(path: Path) -> str | None:
    if not path.exists():
        return None
    return _sha256_file(path)


def run_seed(
    seed: int, *, base_model: Path, data_yaml: Path,
    output_root: Path, dry_run: bool,
) -> SeedSummary:
    run_tag = f"yolo11n_official880_seed{seed}"
    run_dir = output_root / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)

    # Per §8.2.1: refuse overwrite if non-empty (ultralytics will create
    # weights/ + plots; we guard before training to avoid stale artefacts).
    if any(run_dir.glob("weights")):
        raise FileExistsError(f"refuse to overwrite {run_dir}")

    # Pre-flight SHA intersection check
    images_dir = data_yaml.parent / "images"
    sha_check = _check_train_val_sha_intersection(images_dir)
    if sha_check["train_members"] != 880 or sha_check["val_members"] != 220:
        raise RuntimeError(
            "official split must contain exactly 880 train / 220 val images; "
            f"got {sha_check['train_members']} / {sha_check['val_members']}"
        )
    if sha_check["intersection"] != 0:
        raise RuntimeError(
            f"train/val SHA intersection must be 0, got {sha_check['intersection']}; "
            "refusing to train."
        )
    (run_dir / "sha_intersection_check.json").write_text(
        json.dumps(sha_check, indent=2), encoding="utf-8"
    )

    # Manifest (run-local)
    manifest = {
        "kind": "phase_b_yolo_official880",
        "seed": seed,
        "hyper": asdict_dict(),
        "data_yaml": str(data_yaml),
        "base_model": str(base_model),
        "run_dir": str(run_dir),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
    }
    manifest_path = run_dir / "run_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if dry_run:
        return SeedSummary(
            seed=seed, run_dir=str(run_dir),
            best_map50=None, best_map50_epoch=None,
            final_map50=None, final_epoch=None,
            best_pt_sha256=None,
            dev_image_level={"dry_run": True},
            training_seconds=0.0, training_exit_code=0,
            args_yaml_sha256=None, manifest_path=str(manifest_path),
        )

    proc = _run_ultralytics_train(seed, run_dir, base_model, data_yaml)
    results = _parse_results_csv(run_dir)
    args_yaml = run_dir / "args.yaml"
    best_pt = run_dir / "weights" / "best.pt"
    val_images_dir = images_dir / "val"
    val_image_json = Path(r"C:\Users\34756\Desktop\人工智能挑战赛\train\train_image.json")
    dev_metrics = _compute_image_level_metrics(
        run_dir, val_images_dir, val_image_json, PUBLIC_THRESHOLD,
    )

    # Update manifest with post-train fields
    manifest.update({
        "training_exit_code": proc["exit_code"],
        "training_seconds": proc["wall_seconds"],
        "args_yaml": str(args_yaml),
        "args_yaml_sha256": _sha_yaml(args_yaml),
        "best_pt": str(best_pt),
        "best_pt_sha256": _sha256_file(best_pt) if best_pt.exists() else None,
        "results": results,
        "dev_image_level": dev_metrics,
    })
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    completion = {
        "kind": "phase_b_train_complete" if proc["exit_code"] == 0 else "phase_b_train_failed",
        "seed": seed,
        "exit_code": proc["exit_code"],
        "best_pt_sha256": _sha256_file(best_pt) if best_pt.exists() else None,
        "args_yaml_sha256": _sha_yaml(args_yaml),
        "run_manifest_sha256": _sha256_file(manifest_path),
    }
    marker_name = "train_complete.json" if proc["exit_code"] == 0 and best_pt.exists() else "train_failed.json"
    (run_dir / marker_name).write_text(
        json.dumps(completion, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    if proc["exit_code"] == 0 and "error" not in dev_metrics:
        evaluation_complete = {
            "kind": "phase_b_evaluation_complete",
            "exit_code": 0,
            "seed": seed,
            "dev_member_count": dev_metrics["n"],
            "run_manifest_sha256": _sha256_file(manifest_path),
        }
        (run_dir / "evaluation_complete.json").write_text(
            json.dumps(evaluation_complete, indent=2, ensure_ascii=False), encoding="utf-8",
        )
    return SeedSummary(
        seed=seed, run_dir=str(run_dir),
        best_map50=results["best_map50"],
        best_map50_epoch=results["best_map50_epoch"],
        final_map50=results["final_map50"],
        final_epoch=results["final_epoch"],
        best_pt_sha256=_sha256_file(best_pt) if best_pt.exists() else None,
        dev_image_level=dev_metrics,
        training_seconds=proc["wall_seconds"],
        training_exit_code=proc["exit_code"],
        args_yaml_sha256=_sha_yaml(args_yaml),
        manifest_path=str(manifest_path),
    )


def asdict_dict() -> dict:
    return {
        "imgsz": IMGSZ, "epochs": EPOCHS, "batch": BATCH,
        "lr0": LR0, "mosaic": MOSAIC, "close_mosaic": CLOSE_MOSAIC,
        "mixup": MIXUP, "public_threshold": PUBLIC_THRESHOLD,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--data-yaml", type=Path, default=DATA_YAML)
    parser.add_argument("--base-model", type=Path, default=BASE_MODEL)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    summaries: list[SeedSummary] = []
    for seed in args.seeds:
        print(f"=== Phase B seed={seed} ===", flush=True)
        try:
            summary = run_seed(
                seed,
                base_model=args.base_model,
                data_yaml=args.data_yaml,
                output_root=args.output_root,
                dry_run=args.dry_run,
            )
        except (FileExistsError, RuntimeError) as exc:
            print(f"REFUSED seed={seed}: {exc}", flush=True)
            return 1
        summaries.append(summary)
        print(json.dumps(asdict(summary), ensure_ascii=False, indent=2), flush=True)
        if summary.training_exit_code != 0 or "error" in summary.dev_image_level:
            print(f"FAILED seed={seed}: incomplete training/evaluation", file=sys.stderr)
            return 1
    # Final combined report
    combined = {
        "kind": "phase_b_combined",
        "seeds": [s.seed for s in summaries],
        "summaries": [asdict(s) for s in summaries],
    }
    (args.output_root / "phase_b_combined.json").write_text(
        json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
