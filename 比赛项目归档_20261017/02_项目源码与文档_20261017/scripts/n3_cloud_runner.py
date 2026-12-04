"""Resumable NVIDIA runner for N3 OOF calibration and final training.

Stages:
  verify     verify every bundle artifact
  oof        run all 5 folds x 3 seeds, reusing hash-valid completed runs
  calibrate  freeze the equal-score ensemble threshold from all OOF rows
  final      train the three final members on all 1100 images for 50 epochs
  all        verify -> oof -> calibrate -> final

Private worker stages are launched in fresh Python processes so CUDA state is
released after every run.  Existing incomplete run directories are never
overwritten.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

SEEDS = (20260721, 20260722, 20260723)
FOLDS = tuple(range(5))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rows(bundle_root: Path) -> list[dict]:
    path = bundle_root / "manifests" / "official1100_grouped_folds.csv"
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1100:
        raise ValueError(f"expected 1100 manifest rows, got {len(rows)}")
    return rows


def write_image_list(path: Path, bundle_root: Path, rows: list[dict]) -> None:
    paths = [(bundle_root / "dataset" / "images" / "all" / row["file_name"]).resolve() for row in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(item.as_posix() for item in paths) + "\n", encoding="utf-8")


def prepare_data_yaml(bundle_root: Path, output_root: Path, fold: int | None) -> tuple[Path, list[dict]]:
    rows = load_rows(bundle_root)
    split_dir = output_root / "runtime_splits"
    if fold is None:
        train_rows = rows
        val_rows = rows  # required by the schema but disabled in final train args
        tag = "full1100"
    else:
        train_rows = [row for row in rows if int(row["fold"]) != fold]
        val_rows = [row for row in rows if int(row["fold"]) == fold]
        tag = f"fold{fold}"
        if not val_rows:
            raise ValueError(f"empty validation fold: {fold}")
        if {row["source_family"] for row in train_rows} & {row["source_family"] for row in val_rows}:
            raise ValueError(f"source family leakage in fold {fold}")
    train_list = split_dir / f"{tag}_train.txt"
    val_list = split_dir / f"{tag}_val.txt"
    write_image_list(train_list, bundle_root, train_rows)
    write_image_list(val_list, bundle_root, val_rows)
    yaml_path = split_dir / f"{tag}.yaml"
    yaml_path.write_text(
        f"path: {bundle_root.resolve().as_posix()}\n"
        f"train: {train_list.resolve().as_posix()}\n"
        f"val: {val_list.resolve().as_posix()}\n"
        "names:\n  0: fire\n",
        encoding="utf-8",
    )
    return yaml_path, val_rows


def completed_run(run_dir: Path, weight_name: str) -> bool:
    complete = run_dir / "train_complete.json"
    weight = run_dir / "weights" / weight_name
    if not complete.is_file() or not weight.is_file():
        return False
    payload = json.loads(complete.read_text(encoding="utf-8"))
    return payload.get("exit_code") == 0 and payload.get("weight_sha256") == sha256_file(weight)


def completed_oof_run(run_dir: Path, prediction_path: Path) -> bool:
    if not completed_run(run_dir, "last.pt") or not prediction_path.is_file():
        return False
    payload = json.loads((run_dir / "train_complete.json").read_text(encoding="utf-8"))
    return payload.get("prediction_sha256") == sha256_file(prediction_path)


def valid_calibration(path: Path, bundle_root: Path) -> bool:
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        manifest = bundle_root / "manifests" / "official1100_grouped_folds.csv"
        if payload["manifest"]["sha256"] != sha256_file(manifest):
            return False
        for record in payload["prediction_inputs"]:
            prediction = Path(record["path"])
            if not prediction.is_file() or sha256_file(prediction) != record["sha256"]:
                return False
        pooled = Path(payload["pooled_predictions"]["path"])
        return pooled.is_file() and sha256_file(pooled) == payload["pooled_predictions"]["sha256"]
    except (KeyError, OSError, ValueError, json.JSONDecodeError):
        return False


def training_kwargs(config: dict, *, seed: int) -> dict:
    training = config["training"]
    return {
        "imgsz": int(training["imgsz"]), "epochs": int(training["epochs"]),
        "batch": int(training["batch"]), "optimizer": training["optimizer"],
        "lr0": float(training["lr0"]), "mosaic": float(training["mosaic"]),
        "close_mosaic": int(training["close_mosaic"]), "mixup": float(training["mixup"]),
        "patience": int(training["patience"]), "deterministic": bool(training["deterministic"]),
        "workers": int(training["workers"]), "device": training["device"],
        "seed": seed, "save": True, "save_period": -1, "verbose": True,
    }


def _write_failure(run_dir: Path, exc: BaseException) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "train_failed.json").write_text(json.dumps({
        "exit_code": 1, "error_type": type(exc).__name__, "error": str(exc), "time": time.time(),
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def worker_oof(bundle_root: Path, output_root: Path, fold: int, seed: int) -> int:
    from ultralytics import YOLO

    config = json.loads((bundle_root / "n3_config.json").read_text(encoding="utf-8"))
    run_dir = output_root / "oof" / f"fold{fold}_seed{seed}"
    prediction_path = output_root / "oof_predictions" / f"fold{fold}_seed{seed}.csv"
    if completed_oof_run(run_dir, prediction_path):
        print(f"REUSE {run_dir}")
        return 0
    if run_dir.exists():
        raise FileExistsError(f"incomplete run exists; inspect before retry: {run_dir}")
    yaml_path, val_rows = prepare_data_yaml(bundle_root, output_root, fold)
    run_dir.mkdir(parents=True)
    started = {
        "stage": "oof", "fold": fold, "seed": seed, "started_at": time.time(),
        "data_yaml": str(yaml_path), "config_sha256": sha256_file(bundle_root / "n3_config.json"),
        "fold_manifest_sha256": sha256_file(bundle_root / "manifests" / "official1100_grouped_folds.csv"),
        "pretrained_sha256": sha256_file(bundle_root / "yolo11n.pt"),
        "validation_members": len(val_rows),
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(started, ensure_ascii=False, indent=2), encoding="utf-8")
    begin = time.time()
    try:
        model = YOLO(str(bundle_root / "yolo11n.pt"))
        model.train(
            data=str(yaml_path), project=str(run_dir.parent), name=run_dir.name,
            exist_ok=True, val=True, **training_kwargs(config, seed=seed),
        )
        weight = run_dir / "weights" / "last.pt"
        if not weight.is_file():
            raise FileNotFoundError(f"last.pt missing: {weight}")
        predictor = YOLO(str(weight))
        sources = [str((bundle_root / "dataset" / "images" / "all" / row["file_name"]).resolve()) for row in val_rows]
        results = predictor.predict(
            source=sources, imgsz=int(config["inference"]["imgsz"]),
            conf=float(config["inference"]["minimum_saved_confidence"]),
            device=config["training"]["device"], verbose=False, stream=False,
        )
        if len(results) != len(val_rows):
            raise ValueError(
                f"prediction result count differs from validation fold: {len(results)} != {len(val_rows)}"
            )
        score_by_name = {}
        # Ultralytics renames list inputs to image0.jpg, image1.jpg, ... in
        # Result.path.  Results retain input order, so map them back to the
        # frozen manifest rows positionally after the strict count check.
        for row, result in zip(val_rows, results):
            confidences = result.boxes.conf.detach().cpu().tolist() if result.boxes is not None else []
            score_by_name[row["file_name"]] = max(confidences, default=0.0)
        expected = {row["file_name"] for row in val_rows}
        if set(score_by_name) != expected:
            raise ValueError("prediction members differ from validation fold")
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        with prediction_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["file_name", "true_label", "fold", "seed", "max_conf"])
            writer.writeheader()
            for row in sorted(val_rows, key=lambda item: item["file_name"].casefold()):
                writer.writerow({
                    "file_name": row["file_name"], "true_label": int(row["label"]),
                    "fold": fold, "seed": seed, "max_conf": f"{score_by_name[row['file_name']]:.10f}",
                })
        complete = {
            **started, "completed_at": time.time(), "wall_seconds": time.time() - begin,
            "exit_code": 0, "weight": str(weight), "weight_sha256": sha256_file(weight),
            "prediction": str(prediction_path), "prediction_sha256": sha256_file(prediction_path),
        }
        (run_dir / "train_complete.json").write_text(json.dumps(complete, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0
    except BaseException as exc:
        _write_failure(run_dir, exc)
        raise


def worker_final(bundle_root: Path, output_root: Path, seed: int) -> int:
    from ultralytics import YOLO

    calibration = output_root / "calibration" / "frozen_calibration.json"
    if not calibration.is_file():
        raise FileNotFoundError("frozen OOF calibration is required before final training")
    config = json.loads((bundle_root / "n3_config.json").read_text(encoding="utf-8"))
    run_dir = output_root / "final" / f"yolo11n_official1100_seed{seed}"
    if completed_run(run_dir, "last.pt"):
        print(f"REUSE {run_dir}")
        return 0
    if run_dir.exists():
        raise FileExistsError(f"incomplete run exists; inspect before retry: {run_dir}")
    yaml_path, _ = prepare_data_yaml(bundle_root, output_root, None)
    run_dir.mkdir(parents=True)
    started = {
        "stage": "final_full1100", "seed": seed, "started_at": time.time(),
        "members": 1100, "epochs_exact": int(config["training"]["epochs"]),
        "validation_enabled": False, "formal_weight": "last.pt",
        "calibration_sha256": sha256_file(calibration),
        "config_sha256": sha256_file(bundle_root / "n3_config.json"),
        "fold_manifest_sha256": sha256_file(bundle_root / "manifests" / "official1100_grouped_folds.csv"),
        "pretrained_sha256": sha256_file(bundle_root / "yolo11n.pt"),
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(started, ensure_ascii=False, indent=2), encoding="utf-8")
    begin = time.time()
    try:
        model = YOLO(str(bundle_root / "yolo11n.pt"))
        model.train(
            data=str(yaml_path), project=str(run_dir.parent), name=run_dir.name,
            exist_ok=True, val=False, **training_kwargs(config, seed=seed),
        )
        weight = run_dir / "weights" / "last.pt"
        if not weight.is_file():
            raise FileNotFoundError(f"last.pt missing: {weight}")
        results_csv = run_dir / "results.csv"
        if not results_csv.is_file():
            raise FileNotFoundError(f"results.csv missing: {results_csv}")
        with results_csv.open(newline="", encoding="utf-8-sig") as handle:
            epoch_rows = list(csv.DictReader(handle))
        if len(epoch_rows) != int(config["training"]["epochs"]):
            raise ValueError(f"final run did not complete exactly {config['training']['epochs']} epochs")
        complete = {
            **started, "completed_at": time.time(), "wall_seconds": time.time() - begin,
            "exit_code": 0, "weight": str(weight), "weight_sha256": sha256_file(weight),
            "important_boundary": "No training-set metric is reported as generalization evidence.",
        }
        (run_dir / "train_complete.json").write_text(json.dumps(complete, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0
    except BaseException as exc:
        _write_failure(run_dir, exc)
        raise


def run_subprocess(bundle_root: Path, output_root: Path, stage: str, *, fold: int | None = None, seed: int | None = None) -> None:
    command = [sys.executable, str(Path(__file__).resolve()), "--bundle-root", str(bundle_root), "--output-root", str(output_root), "--stage", stage]
    if fold is not None:
        command.extend(["--fold", str(fold)])
    if seed is not None:
        command.extend(["--seed", str(seed)])
    print("RUN", " ".join(command), flush=True)
    process = subprocess.run(command)
    if process.returncode != 0:
        raise RuntimeError(f"worker failed with exit={process.returncode}: stage={stage}, fold={fold}, seed={seed}")


def capture_environment(output_root: Path) -> None:
    path = output_root / "environment.json"
    if path.exists():
        return
    torch_info = {}
    try:
        import torch
        torch_info = {"version": torch.__version__, "cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available()}
        if torch.cuda.is_available():
            torch_info["device"] = torch.cuda.get_device_name(0)
    except Exception as exc:
        torch_info = {"error": str(exc)}
    smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
    payload = {
        "python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
        "torch": torch_info, "nvidia_smi_exit": smi.returncode,
        "nvidia_smi": smi.stdout[:20000], "captured_at": time.time(),
    }
    output_root.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_dry_run_plan(bundle_root: Path, output_root: Path) -> dict:
    jobs = []
    for fold in FOLDS:
        yaml_path, val_rows = prepare_data_yaml(bundle_root, output_root, fold)
        rows = load_rows(bundle_root)
        train_rows = [row for row in rows if int(row["fold"]) != fold]
        for seed in SEEDS:
            jobs.append({
                "stage": "oof", "fold": fold, "seed": seed,
                "train_n": len(train_rows), "val_n": len(val_rows), "data_yaml": str(yaml_path),
            })
    full_yaml, _ = prepare_data_yaml(bundle_root, output_root, None)
    for seed in SEEDS:
        jobs.append({"stage": "final", "seed": seed, "train_n": 1100, "val_enabled": False, "data_yaml": str(full_yaml)})
    return {
        "ok": True, "gpu_work_started": False,
        "oof_jobs": 15, "calibration_jobs": 1, "final_jobs": 3,
        "jobs": jobs,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, default=Path("."))
    parser.add_argument("--output-root", type=Path, default=Path("/root/work/n3_runs"))
    parser.add_argument("--stage", choices=("verify", "dry-run", "oof", "calibrate", "final", "all", "worker-oof", "worker-final"), required=True)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args(argv)
    bundle_root = args.bundle_root.resolve()
    output_root = args.output_root.resolve()
    if args.stage == "worker-oof":
        if args.fold not in FOLDS or args.seed not in SEEDS:
            parser.error("worker-oof requires a registered --fold and --seed")
        return worker_oof(bundle_root, output_root, args.fold, args.seed)
    if args.stage == "worker-final":
        if args.seed not in SEEDS:
            parser.error("worker-final requires a registered --seed")
        return worker_final(bundle_root, output_root, args.seed)

    sys.path.insert(0, str(bundle_root))
    from scripts.n3_verify_bundle import verify_bundle
    if args.stage in ("verify", "dry-run", "all"):
        print(json.dumps(verify_bundle(bundle_root), ensure_ascii=False, indent=2))
        if args.stage == "verify":
            return 0
    output_root.mkdir(parents=True, exist_ok=True)
    if args.stage == "dry-run":
        plan = build_dry_run_plan(bundle_root, output_root)
        plan_path = output_root / "dry_run_plan.json"
        plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({key: plan[key] for key in ("ok", "gpu_work_started", "oof_jobs", "calibration_jobs", "final_jobs")}, indent=2))
        print(f"WROTE {plan_path}")
        return 0
    capture_environment(output_root)
    if args.stage in ("oof", "all"):
        for fold in FOLDS:
            for seed in SEEDS:
                run_subprocess(bundle_root, output_root, "worker-oof", fold=fold, seed=seed)
        if args.stage == "oof":
            return 0
    if args.stage in ("calibrate", "all"):
        calibration_dir = output_root / "calibration"
        frozen = calibration_dir / "frozen_calibration.json"
        if not frozen.exists():
            from scripts.n3_calibrate_oof import calibrate, write_outputs
            payload, pooled = calibrate(
                bundle_root / "manifests" / "official1100_grouped_folds.csv",
                output_root / "oof_predictions",
            )
            write_outputs(payload, pooled, calibration_dir)
            print(json.dumps({"threshold": payload["threshold"], **payload["pooled_oof_metrics"]}, indent=2))
        elif valid_calibration(frozen, bundle_root):
            print(f"REUSE {frozen}")
        else:
            raise ValueError(f"existing calibration failed its input/hash audit: {frozen}")
        if args.stage == "calibrate":
            return 0
    if args.stage in ("final", "all"):
        for seed in SEEDS:
            run_subprocess(bundle_root, output_root, "worker-final", seed=seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
