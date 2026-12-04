#!/usr/bin/env python3
"""N6.B 部署模式全量 1100 训练（云端 4090）。

前提：五折 OOF 已完成且本地双门槛裁决的部署分支需要全量权重（协议 §5.3）。
清单：full1100_train_h.csv（官方 864 正例 + 236 负例确定性过采样至 1:1，无 RNG）。
形式权重：last.pt（与 N3 final 训练一致）；val=False，不产生任何训练集泛化声明。

用法（云端）：
  python scripts/n6b_full_train.py --bundle-root . --output-root /root/work/n6b_runs --seed 20260723
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-root", type=Path, required=True)
    ap.add_argument("--output-root", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20260723)
    args = ap.parse_args()
    output_root = args.output_root.resolve()
    bundle = args.bundle_root.resolve()

    from ultralytics import YOLO

    sampling = list(csv.DictReader(open(bundle / "full1100_train_h.csv", encoding="utf-8-sig")))
    train_names = []
    for row in sampling:
        train_names.extend([row["file_name"]] * int(row["repeat_count"]))
    if len(train_names) != 1728:
        raise ValueError(f"effective train size {len(train_names)} != 1728")

    split_dir = output_root / "runtime_splits" / "full1100_balanced"
    split_dir.mkdir(parents=True, exist_ok=True)
    images = bundle / "dataset" / "images" / "all"
    train_list = split_dir / "full_train.txt"
    train_list.write_text("\n".join((images / n).resolve().as_posix() for n in train_names) + "\n",
                          encoding="utf-8")
    yaml_path = split_dir / "full.yaml"
    yaml_path.write_text(
        f"path: {bundle.resolve().as_posix()}\n"
        f"train: {train_list.resolve().as_posix()}\n"
        f"val: {train_list.resolve().as_posix()}\n"
        "names:\n  0: fire\n",
        encoding="utf-8",
    )

    run_dir = output_root / "final" / f"n6b_full1100_balanced_seed{args.seed}"
    if (run_dir / "train_complete.json").is_file():
        print(f"REUSE {run_dir}")
        return 0
    if run_dir.exists():
        raise FileExistsError(f"incomplete run exists; inspect before retry: {run_dir}")
    run_dir.mkdir(parents=True)
    started = {
        "stage": "n6b_final_full1100_balanced", "seed": args.seed, "started_at": time.time(),
        "unique_members": 1100, "effective_train_occurrences": len(train_names),
        "validation_enabled": False, "formal_weight": "last.pt",
        "sampling_sha256": sha256_file(bundle / "full1100_train_h.csv"),
        "pretrained_sha256": sha256_file(bundle / "yolo11n.pt"),
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(started, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    begin = time.time()
    model = YOLO(str(bundle / "yolo11n.pt"))
    model.train(
        data=str(yaml_path), project=str(run_dir.parent), name=run_dir.name,
        exist_ok=True, val=False,
        imgsz=640, epochs=50, batch=16, optimizer="auto", lr0=0.01, momentum=None,
        mosaic=1.0, close_mosaic=10, mixup=0.0, patience=0, deterministic=True,
        seed=args.seed, workers=4, device=0,
    )
    weight = run_dir / "weights" / "last.pt"
    if not weight.is_file():
        raise FileNotFoundError(weight)
    results_csv = run_dir / "results.csv"
    if not results_csv.is_file():
        raise FileNotFoundError(results_csv)
    with results_csv.open(newline="", encoding="utf-8-sig") as handle:
        epoch_rows = list(csv.DictReader(handle))
    if len(epoch_rows) != 50:
        raise ValueError(f"expected 50 epochs, got {len(epoch_rows)}")
    (run_dir / "train_complete.json").write_text(json.dumps({
        **started, "completed_at": time.time(), "wall_seconds": time.time() - begin,
        "exit_code": 0, "weight_sha256": sha256_file(weight),
        "important_boundary": "No training-set metric is reported as generalization evidence.",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE {run_dir} in {time.time()-begin:.0f}s")
    return 0


if __name__ == "__main__":
    main()
