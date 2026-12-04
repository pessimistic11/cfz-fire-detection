"""P3 估时用吞吐探针（工程测量，不参与正式矩阵）。

目的：在正式协议（协议同参数、FP32、batch16、imgsz640、deterministic）下测量
YN/YS 单图-epoch训练吞吐，用于付费阶段估时。做法：把冒烟32图列表重复N次构成
长列表（纯吞吐测量；重复文件对CPU增强/显存占用同构），epochs=1，读取 results.csv
的 epoch time 与 worker 墙钟。本模块不写正式任务目录、不产生可用于选择的权重。

产出：run_root/environment/throughput_probe/probe_results.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from . import detector_train, protocol
from .protocol import ProtocolError, dump_json

REPEAT = 16          # 32图×16=512条目=32个batch（batch16）
PROBE_EPOCHS = 1


def _probe_dataset(run_root: Path, images_src: Path, tag: str) -> Path:
    smoke_dir = run_root / "environment" / "yolo_smoke"
    base_train = smoke_dir / "dataset" / "train.txt"
    if not base_train.exists():
        raise ProtocolError("吞吐探针依赖冒烟数据集（先运行 smoke）")
    lines = [ln.strip() for ln in base_train.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) != protocol.SMOKE_IMAGE_COUNT:
        raise ProtocolError(f"冒烟列表不是{protocol.SMOKE_IMAGE_COUNT}行")
    probe_dir = run_root / "environment" / "throughput_probe" / tag
    ds_dir = probe_dir / "dataset"
    ds_dir.mkdir(parents=True, exist_ok=True)
    (ds_dir / "train.txt").write_text("\n".join(lines * REPEAT) + "\n", encoding="utf-8")
    (ds_dir / "data.yaml").write_text(
        f"path: {ds_dir.as_posix()}\ntrain: {(ds_dir / 'train.txt').as_posix()}\n"
        f"val: {(ds_dir / 'train.txt').as_posix()}\nnc: 1\nnames:\n  0: fire\n", encoding="utf-8")
    return ds_dir


def run_probe(run_root: Path, *, repeat: int = REPEAT) -> int:
    global REPEAT
    REPEAT = repeat
    run_root = Path(run_root)
    protocol.require_stage(run_root, "freeze")
    resolved = protocol.load_json(run_root / "input" / "resolved_paths.json")
    images_src = Path(resolved["images_dir_resolved"])
    weights_dir = Path(protocol.load_json(run_root / "protocol" / "weights_lock.json")["yolo_assets_dir"])

    results = {}
    for arch, branch in (("yolo11n", "YN"), ("yolo11s", "YS")):
        init_w = weights_dir / ("yolo11n.pt" if arch == "yolo11n" else "yolo11s.pt")
        ds_dir = _probe_dataset(run_root, images_src, branch)
        spec = {
            "task_id": f"PROBE_{branch}",
            "arch": arch, "seed": protocol.SMOKE_SEED,
            "initial_weights": str(init_w),
            "initial_weights_sha256": protocol.load_json(
                run_root / "protocol" / "weights_lock.json")["yolo_assets"][init_w.name]["sha256"],
            "train_members_n": protocol.SMOKE_IMAGE_COUNT * repeat,
            "val_members_n": 0,
            "train_members_sha256": {},
            "overrides": {
                **protocol.DETECTOR_OVERRIDES,
                "model": str(init_w),
                "data": str(ds_dir / "data.yaml"),
                "project": str(ds_dir.parent), "name": "run", "exist_ok": True,
                "seed": protocol.SMOKE_SEED,
                "epochs": PROBE_EPOCHS,
            },
            "run_dir": str(ds_dir.parent),
        }
        t0 = time.time()
        code = detector_train._run_worker(spec, "train", ds_dir.parent / "train.log")
        wall = time.time() - t0
        csv_p = ds_dir.parent / "run" / "results.csv"
        if code != 0 or not csv_p.exists():
            raise ProtocolError(f"{branch} 吞吐探针失败 code={code}")
        import csv as _csv

        rows = list(_csv.DictReader(open(csv_p, encoding="utf-8")))
        epoch_time = float(rows[-1]["time"])
        n_batches = -(-(protocol.SMOKE_IMAGE_COUNT * repeat) // 16)
        per_img = epoch_time / (protocol.SMOKE_IMAGE_COUNT * repeat)
        results[branch] = {
            "arch": arch,
            "n_images_epoch": protocol.SMOKE_IMAGE_COUNT * repeat,
            "n_batches": n_batches,
            "batch": 16, "imgsz": 640, "amp": False, "deterministic": True,
            "epoch_time_s": epoch_time,
            "wall_seconds": round(wall, 1),
            "s_per_image_epoch": per_img,
            "note": "工程吞吐测量；列表为32图重复；正式估时以正式机器P3入口实测为准",
        }
        print(f"[throughput-probe] {branch}: {epoch_time:.1f}s / {protocol.SMOKE_IMAGE_COUNT*repeat}图 "
              f"= {per_img*1000:.1f} ms/图-epoch (batch16 FP32)")

    out = {
        "gpu": None, "torch": None,
        "results": results,
        "usage": "总工作量 = Σ_任务 训练成员数 × 50 epochs；用本表 s/图-epoch × 机器折算系数估时",
    }
    import torch

    if torch.cuda.is_available():
        out["gpu"] = torch.cuda.get_device_name(0)
    out["torch"] = torch.__version__
    probe_out = run_root / "environment" / "throughput_probe" / "probe_results.json"
    dump_json(out, probe_out)
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(run_probe(Path(sys.argv[1]), repeat=int(sys.argv[2]) if len(sys.argv) > 2 else REPEAT))
