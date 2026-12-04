"""Resumable RTX 4090 runner for N5.0, N5.H and N5.R single-seed OOF."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path


CANDIDATE_FILES = {"N5.0": "n5_0.json", "N5.H": "n5_h.json", "N5.R": "n5_r.json"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def config_path(bundle_root: Path, candidate: str) -> Path:
    return bundle_root / "configs" / CANDIDATE_FILES[candidate]


def load_official(bundle_root: Path) -> list[dict[str, str]]:
    rows = read_csv(bundle_root / "manifests" / "official1100_grouped_folds.csv")
    if len(rows) != 1100 or len({row["file_name"] for row in rows}) != 1100:
        raise ValueError("official fold manifest must contain 1100 unique images")
    return rows


def write_image_list(path: Path, bundle_root: Path, names: list[str]) -> None:
    images = bundle_root / "dataset" / "images" / "all"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join((images / name).resolve().as_posix() for name in names) + "\n", encoding="utf-8")


def prepare_data_yaml(
    bundle_root: Path, output_root: Path, candidate: str, heldout: int
) -> tuple[Path, list[dict[str, str]], int]:
    official = load_official(bundle_root)
    val_rows = [row for row in official if int(row["fold"]) == heldout]
    if candidate == "N5.H":
        sampling = read_csv(bundle_root / "n5_data" / "fold_manifests" / f"fold{heldout}_train_h.csv")
        train_names = []
        for row in sampling:
            train_names.extend([row["file_name"]] * int(row["repeat_count"]))
        train_sources = {row["source_family"] for row in sampling}
    else:
        train_rows = [row for row in official if int(row["fold"]) != heldout]
        train_names = [row["file_name"] for row in train_rows]
        train_sources = {row["source_family"] for row in train_rows}
    val_names = [row["file_name"] for row in val_rows]
    val_sources = {row["source_family"] for row in val_rows}
    if set(train_names) & set(val_names):
        raise ValueError(f"member leakage in {candidate} fold {heldout}")
    if train_sources & val_sources:
        raise ValueError(f"source-family leakage in {candidate} fold {heldout}")

    split_dir = output_root / "runtime_splits" / candidate.replace(".", "_")
    train_list = split_dir / f"fold{heldout}_train.txt"
    val_list = split_dir / f"fold{heldout}_val.txt"
    write_image_list(train_list, bundle_root, train_names)
    write_image_list(val_list, bundle_root, val_names)
    yaml_path = split_dir / f"fold{heldout}.yaml"
    yaml_path.write_text(
        f"path: {bundle_root.resolve().as_posix()}\n"
        f"train: {train_list.resolve().as_posix()}\n"
        f"val: {val_list.resolve().as_posix()}\n"
        "names:\n  0: fire\n",
        encoding="utf-8",
    )
    return yaml_path, val_rows, len(train_names)


def training_kwargs(config: dict, seed: int) -> dict:
    training = config["training"]
    return {
        "imgsz": int(training["imgsz"]), "epochs": int(training["epochs"]),
        "batch": int(training["batch"]), "optimizer": training["optimizer"],
        "lr0": float(training["lr0"]), "mosaic": float(training["mosaic"]),
        "close_mosaic": int(training["close_mosaic"]), "mixup": float(training["mixup"]),
        "patience": int(training["patience"]), "deterministic": bool(training["deterministic"]),
        "workers": int(training["workers"]), "device": training["device"], "seed": seed,
        "save": True, "save_period": -1, "verbose": True,
    }


def completed(run_dir: Path, prediction_path: Path) -> bool:
    status = run_dir / "train_complete.json"
    weight = run_dir / "weights" / "last.pt"
    if not status.is_file() or not weight.is_file() or not prediction_path.is_file():
        return False
    payload = json.loads(status.read_text(encoding="utf-8"))
    return (
        payload.get("exit_code") == 0
        and payload.get("weight_sha256") == sha256_file(weight)
        and payload.get("prediction_sha256") == sha256_file(prediction_path)
    )


def verify_bundle(bundle_root: Path) -> None:
    manifest_path = bundle_root / "bundle_manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    for record in payload["files"]:
        path = bundle_root / record["path"]
        if not path.is_file() or path.stat().st_size != int(record["bytes"]) or sha256_file(path) != record["sha256"]:
            raise ValueError(f"bundle verification failed: {record['path']}")
    print(f"VERIFIED {len(payload['files'])} files")


def worker(bundle_root: Path, output_root: Path, candidate: str, fold: int) -> int:
    from ultralytics import YOLO

    config_file = config_path(bundle_root, candidate)
    config = json.loads(config_file.read_text(encoding="utf-8"))
    seed = int(config["seeds"][0])
    tag = candidate.lower().replace(".", "_")
    run_dir = output_root / "oof" / f"{tag}_fold{fold}_seed{seed}"
    prediction_path = output_root / "oof_predictions" / f"fold{fold}_seed{seed}.csv"
    if completed(run_dir, prediction_path):
        print(f"REUSE {run_dir}")
        return 0
    if run_dir.exists():
        raise FileExistsError(f"incomplete run exists; inspect before retry: {run_dir}")
    yaml_path, val_rows, effective_train = prepare_data_yaml(bundle_root, output_root, candidate, fold)
    run_dir.mkdir(parents=True)
    started = {
        "candidate": candidate, "fold": fold, "seed": seed, "started_at": time.time(),
        "config_sha256": sha256_file(config_file), "pretrained_sha256": sha256_file(bundle_root / "yolo11n.pt"),
        "validation_members": len(val_rows), "effective_train_members": effective_train,
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(started, indent=2) + "\n", encoding="utf-8")
    begin = time.time()
    try:
        model = YOLO(str(bundle_root / "yolo11n.pt"))
        model.train(
            data=str(yaml_path), project=str(run_dir.parent), name=run_dir.name,
            exist_ok=True, val=True, **training_kwargs(config, seed),
        )
        weight = run_dir / "weights" / "last.pt"
        if not weight.is_file():
            raise FileNotFoundError(f"missing last.pt: {weight}")
        predictor = YOLO(str(weight))
        sources = [str(bundle_root / "dataset" / "images" / "all" / row["file_name"]) for row in val_rows]
        results = predictor.predict(
            source=sources, imgsz=int(config["inference"]["imgsz"]),
            conf=float(config["inference"]["minimum_saved_confidence"]),
            device=config["training"]["device"], verbose=False, stream=False,
        )
        if len(results) != len(val_rows):
            raise ValueError(f"prediction count mismatch: {len(results)} != {len(val_rows)}")
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for manifest, result in zip(val_rows, results):
            confidences = result.boxes.conf.detach().cpu().tolist() if result.boxes is not None else []
            rows.append(
                {
                    "file_name": manifest["file_name"], "true_label": manifest["label"],
                    "fold": fold, "source_family": manifest["source_family"],
                    "score": f"{max(confidences, default=0.0):.12g}", "bbox_count": len(confidences),
                }
            )
        with prediction_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        complete = {
            **started, "exit_code": 0, "elapsed_seconds": time.time() - begin,
            "weight_sha256": sha256_file(weight), "prediction_sha256": sha256_file(prediction_path),
        }
        (run_dir / "train_complete.json").write_text(json.dumps(complete, indent=2) + "\n", encoding="utf-8")
        return 0
    except BaseException as exc:
        (run_dir / "train_failed.json").write_text(
            json.dumps({**started, "exit_code": 1, "error_type": type(exc).__name__, "error": str(exc)}, indent=2) + "\n",
            encoding="utf-8",
        )
        raise


def launch_oof(bundle_root: Path, output_root: Path, candidate: str) -> None:
    for fold in range(5):
        command = [
            sys.executable, str(Path(__file__).resolve()), "--bundle-root", str(bundle_root),
            "--output-root", str(output_root), "--candidate", candidate,
            "--stage", "worker", "--fold", str(fold),
        ]
        subprocess.run(command, check=True)


def launch_evaluation(bundle_root: Path, output_root: Path, candidate: str) -> None:
    command = [
        sys.executable, str(bundle_root / "scripts" / "n5_evaluate_candidate.py"),
        "--candidate", candidate, "--prediction-dir", str(output_root / "oof_predictions"),
        "--manifest", str(bundle_root / "manifests" / "official1100_grouped_folds.csv"),
        "--reference", str(bundle_root / "reference" / "n3_pooled_oof_predictions.csv"),
        "--review", str(bundle_root / "reference" / "n4_semantic_review.csv"),
        "--config", str(config_path(bundle_root, candidate)),
        "--output-dir", str(output_root / "evaluation"),
    ]
    subprocess.run(command, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--candidate", choices=tuple(CANDIDATE_FILES), required=True)
    parser.add_argument("--stage", choices=("verify", "oof", "evaluate", "all", "worker"), default="all")
    parser.add_argument("--fold", type=int)
    args = parser.parse_args()
    bundle_root = args.bundle_root.resolve()
    output_root = args.output_root.resolve()
    if args.stage == "worker":
        if args.fold not in range(5):
            raise ValueError("worker requires --fold 0..4")
        return worker(bundle_root, output_root, args.candidate, args.fold)
    if args.stage in {"verify", "all"}:
        verify_bundle(bundle_root)
    if args.stage in {"oof", "all"}:
        launch_oof(bundle_root, output_root, args.candidate)
    if args.stage in {"evaluate", "all"}:
        launch_evaluation(bundle_root, output_root, args.candidate)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
