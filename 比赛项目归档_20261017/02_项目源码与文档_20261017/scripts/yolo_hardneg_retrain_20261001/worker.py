"""Single training + scoring worker; runs in its own Python process so CUDA
state is released afterwards.  Layout mirrors scripts/n3_cloud_runner.py."""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

from . import protocol as P
from .splits import (
    expected_train_count,
    hard_negatives_in_train,
    split_train_val,
    train_list_entries,
    val_list_entries,
)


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


def write_image_list(path: Path, entries: list[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(item.resolve().as_posix() for item in entries) + "\n", encoding="utf-8")


def write_data_yaml(path: Path, dataset_root: Path, train_list: Path, val_list: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"path: {dataset_root.resolve().as_posix()}\n"
        f"train: {train_list.resolve().as_posix()}\n"
        f"val: {val_list.resolve().as_posix()}\n"
        "names:\n  0: fire\n",
        encoding="utf-8",
    )


def score_predictions(weight: Path, val_rows: list[dict], config: dict, dataset_root: Path) -> dict[str, float]:
    from ultralytics import YOLO

    from .splits import image_path

    predictor = YOLO(str(weight))
    sources = [str(image_path(dataset_root, row["file_name"]).resolve()) for row in val_rows]
    results = predictor.predict(
        source=sources, imgsz=int(config["inference"]["imgsz"]),
        conf=float(config["inference"]["minimum_saved_confidence"]),
        device=config["training"]["device"], verbose=False, stream=False,
    )
    if len(results) != len(val_rows):
        raise ValueError(f"prediction count mismatch: {len(results)} != {len(val_rows)}")
    # Results keep input order; map positionally back to manifest rows.
    scores: dict[str, float] = {}
    for row, result in zip(val_rows, results):
        confidences = result.boxes.conf.detach().cpu().tolist() if result.boxes is not None else []
        scores[row["file_name"]] = max(confidences, default=0.0)
    if set(scores) != {row["file_name"] for row in val_rows}:
        raise ValueError("prediction members differ from validation fold")
    return scores


def run(fold: int, seed: int, arm: str, run_root: Path, smoke: bool = False, final_mode: bool = False) -> int:
    import shutil

    from ultralytics import YOLO

    import ultralytics
    import torch

    rows = P.load_fold_rows()
    oof_rows = P.load_authoritative_oof()
    hard_set = set(P.hard_negative_names(oof_rows))

    if final_mode:
        train_rows, val_rows = rows, rows
        hard_names = sorted(hard_set)  # every H image is in the final training set
    else:
        train_rows, val_rows = split_train_val(rows, fold)
        hard_names = hard_negatives_in_train(train_rows, hard_set)

    dataset_root = run_root / "dataset"
    train_entries = train_list_entries(dataset_root, train_rows, hard_names, arm)
    val_entries = val_list_entries(dataset_root, val_rows)
    expected_n = expected_train_count(train_rows, hard_names, arm)
    if len(train_entries) != expected_n:
        raise ValueError(f"train list size {len(train_entries)} != expected {expected_n}")
    if arm == "control" and any("__hn" in entry.name for entry in train_entries):
        raise ValueError("control arm must not contain duplicate entries")

    split_dir = run_root / "runtime_splits"
    tag = f"{arm}_fold{fold}"
    train_list = split_dir / f"{tag}_train.txt"
    val_list = split_dir / f"{tag}_val.txt"
    yaml_path = split_dir / f"{tag}.yaml"
    write_image_list(train_list, train_entries)
    write_image_list(val_list, val_entries)
    write_data_yaml(yaml_path, dataset_root, train_list, val_list)

    config = json.loads(P.BUNDLE_CONFIG.read_text(encoding="utf-8"))
    kwargs = training_kwargs(config, seed=seed)
    if smoke:
        kwargs["epochs"] = 1
        project = run_root / "engineering_smoke"
    elif final_mode:
        # N3 final-training protocol: validation disabled via the explicit
        # train() argument below; weights = last.pt after exactly 50 epochs.
        project = run_root / "final"
    else:
        project = run_root / arm
    run_dir = project / (f"final_seed{seed}" if final_mode else f"fold{fold}_seed{seed}")

    prediction_path = (run_root / ("engineering_smoke" if smoke else "predictions")) / f"{arm}_fold{fold}_seed{seed}.csv"
    if run_dir.exists():
        raise FileExistsError(f"refuse existing run directory: {run_dir}")
    run_dir.mkdir(parents=True)
    if not final_mode:
        prediction_path.parent.mkdir(parents=True, exist_ok=True)

    started = {
        "stage": "smoke" if smoke else ("final" if final_mode else arm), "arm": arm, "fold": fold, "seed": seed,
        "started_at": time.time(), "data_yaml": str(yaml_path),
        "config_sha256": P.sha256_file(P.BUNDLE_CONFIG),
        "fold_manifest_sha256": P.sha256_file(P.FOLDS_CSV),
        "pretrained_sha256": P.sha256_file(P.PRETRAINED),
        "authoritative_oof_sha256": P.sha256_file(P.AUTH_OOF_CSV),
        "train_n": len(train_entries), "val_n": len(val_entries),
        "hn_duplicate_copies": len(hard_names) if arm == "candidate" else 0,
        "epochs": kwargs["epochs"],
        "ultralytics_version": ultralytics.__version__,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(started, ensure_ascii=False, indent=2), encoding="utf-8")

    begin = time.time()
    try:
        model = YOLO(str(P.PRETRAINED))
        model.train(data=str(yaml_path), project=str(project), name=run_dir.name, exist_ok=True,
                    val=not final_mode, **kwargs)
        weight = run_dir / "weights" / "last.pt"
        if not weight.is_file():
            raise FileNotFoundError(f"last.pt missing: {weight}")
        complete = {
            **started, "completed_at": time.time(), "wall_seconds": time.time() - begin,
            "exit_code": 0,
            "weight_sha256": P.sha256_file(weight),
        }
        if final_mode:
            del complete["fold"], complete["seed"]
            complete["final_seed"] = seed
        else:
            scores = score_predictions(weight, val_rows, config, dataset_root)
            with prediction_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["file_name", "true_label", "fold", "seed", "max_conf"])
                writer.writeheader()
                for row in sorted(val_rows, key=lambda item: item["file_name"].casefold()):
                    writer.writerow({
                        "file_name": row["file_name"], "true_label": int(row["label"]),
                        "fold": fold, "seed": seed, "max_conf": f"{scores[row['file_name']]:.10f}",
                    })
            complete["prediction_sha256"] = P.sha256_file(prediction_path)
        (run_dir / "train_complete.json").write_text(json.dumps(complete, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"ok": True, "run_dir": str(run_dir), "wall_seconds": complete["wall_seconds"]}))
        return 0
    except BaseException as exc:  # noqa: BLE001 - record every failure mode
        (run_dir / "train_failed.json").write_text(json.dumps({
            "exit_code": 1, "error_type": type(exc).__name__, "error": str(exc), "time": time.time(),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arm", choices=("candidate", "control"), required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.seed not in P.SEEDS:
        raise SystemExit("seed is frozen to the N3 trio; new seeds are not allowed")
    return run(args.fold, args.seed, args.arm, P.RUN_ROOT, smoke=args.smoke)


if __name__ == "__main__":
    raise SystemExit(main())
