"""Reproduce and benchmark frozen YOLO members on an NVIDIA GPU.

The script deliberately performs no training and no threshold search.  It runs
one or more Ultralytics-compatible model files on an immutable image directory,
compares image-level predictions with frozen reference JSON files, and records
latency, throughput, peak CUDA memory, model hashes, and per-image scores.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


class ProcessGpuMemorySampler:
    """Sample this process' NVML memory without affecting model outputs."""

    def __init__(self, interval_seconds: float = 0.02) -> None:
        self.interval_seconds = interval_seconds
        self.samples_mb: list[float] = []
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> None:
        try:
            import pynvml

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            while not self._stop.is_set():
                processes = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
                used = next(
                    (p.usedGpuMemory for p in processes if p.pid == os.getpid()),
                    0,
                )
                self.samples_mb.append(float(used) / (1024 * 1024))
                self._stop.wait(self.interval_seconds)
            pynvml.nvmlShutdown()
        except Exception as exc:  # pragma: no cover - platform-dependent fallback
            self.error = f"{type(exc).__name__}: {exc}"

    def start(self) -> None:
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        return {
            "sample_count": len(self.samples_mb),
            "baseline_mb": self.samples_mb[0] if self.samples_mb else None,
            "peak_mb": max(self.samples_mb) if self.samples_mb else None,
            "error": self.error,
        }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_inventory(root: Path) -> tuple[list[Path], str]:
    images = sorted(
        (p for p in root.iterdir() if p.is_file() and p.suffix.casefold() in IMAGE_SUFFIXES),
        key=lambda p: p.name.casefold(),
    )
    payload = [
        [p.name, p.stat().st_size, sha256_file(p)]
        for p in images
    ]
    encoded = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode()
    return images, hashlib.sha256(encoded).hexdigest()


def metrics(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    tp = sum(r["pred"] == 1 and r["true_label"] == 1 for r in rows)
    fp = sum(r["pred"] == 1 and r["true_label"] == 0 for r in rows)
    fn = sum(r["pred"] == 0 and r["true_label"] == 1 for r in rows)
    tn = sum(r["pred"] == 0 and r["true_label"] == 0 for r in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def load_references(paths: list[Path]) -> tuple[list[str], dict[str, dict[str, Any]], list[dict[str, float]]]:
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    reference_rows = [payload["per_image"] for payload in payloads]
    names = [[str(row["file_name"]) for row in rows] for rows in reference_rows]
    if not names or any(current != names[0] for current in names[1:]):
        raise ValueError("reference members or ordering differ")
    metadata: dict[str, dict[str, Any]] = {}
    for row in reference_rows[0]:
        metadata[str(row["file_name"])] = {
            "true_label": int(row["true_label"]),
            "min_bbox_area": row.get("min_bbox_area"),
        }
    scores = [
        {str(row["file_name"]): float(row["max_conf"]) for row in rows}
        for rows in reference_rows
    ]
    return names[0], metadata, scores


def cuda_sync(torch_module: Any) -> None:
    if torch_module.cuda.is_available():
        torch_module.cuda.synchronize()


def result_score(result: Any) -> float:
    conf = result.boxes.conf
    return float(conf.max().item()) if conf is not None and len(conf) else 0.0


def predict_scores(
    model: Any,
    images: list[Path],
    *,
    imgsz: int,
    batch: int,
    torch_module: Any,
) -> tuple[dict[str, float], dict[str, Any]]:
    source_dir = images[0].parent
    cuda_sync(torch_module)
    if torch_module.cuda.is_available():
        torch_module.cuda.empty_cache()
        torch_module.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    results = list(model.predict(
        source=str(source_dir),
        conf=0.001,
        imgsz=imgsz,
        batch=batch,
        device=0,
        save=False,
        verbose=False,
        stream=True,
    ))
    cuda_sync(torch_module)
    elapsed = time.perf_counter() - started
    if len(results) != len(images):
        raise RuntimeError(
            f"backend returned {len(results)} results for {len(images)} images"
        )
    score_map = {Path(result.path).name: result_score(result) for result in results}
    expected_names = {path.name for path in images}
    if set(score_map) != expected_names:
        missing = sorted(expected_names - set(score_map))
        extra = sorted(set(score_map) - expected_names)
        raise RuntimeError(
            f"backend member mismatch: missing={missing[:10]}, extra={extra[:10]}"
        )
    peak_mb = (
        torch_module.cuda.max_memory_allocated() / (1024 * 1024)
        if torch_module.cuda.is_available() else 0.0
    )
    return score_map, {
        "batch_size": batch,
        "wall_seconds": elapsed,
        "images_per_second": len(images) / elapsed,
        "peak_cuda_allocated_mb": peak_mb,
    }


def latency_samples(
    model: Any,
    images: list[Path],
    *,
    imgsz: int,
    torch_module: Any,
    warmup: int,
) -> dict[str, Any]:
    for path in images[:warmup]:
        model.predict(source=str(path), conf=0.001, imgsz=imgsz, device=0, save=False, verbose=False)
    cuda_sync(torch_module)
    samples: list[float] = []
    for path in images:
        cuda_sync(torch_module)
        started = time.perf_counter()
        model.predict(source=str(path), conf=0.001, imgsz=imgsz, device=0, save=False, verbose=False)
        cuda_sync(torch_module)
        samples.append((time.perf_counter() - started) * 1000.0)
    return {
        "sample_count": len(samples),
        "mean_ms": statistics.fmean(samples),
        "p50_ms": percentile(samples, 0.50),
        "p95_ms": percentile(samples, 0.95),
        "min_ms": min(samples),
        "max_ms": max(samples),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, nargs="+", required=True)
    parser.add_argument("--references", type=Path, nargs="+", required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.11)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args(argv)

    if args.output.exists():
        raise FileExistsError(f"refuse existing output: {args.output}")
    if len(args.weights) != len(args.references):
        parser.error("--weights and --references must have equal lengths")
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be in [0, 1]")
    for path in [*args.weights, *args.references]:
        if not path.is_file():
            parser.error(f"missing file: {path}")
    if not args.images.is_dir():
        parser.error(f"missing image directory: {args.images}")

    import torch
    import ultralytics
    from ultralytics import YOLO

    images, inventory_sha = image_inventory(args.images)
    reference_names, metadata, reference_scores = load_references(args.references)
    names = [path.name for path in images]
    if names != reference_names:
        missing = sorted(set(reference_names) - set(names))
        extra = sorted(set(names) - set(reference_names))
        raise ValueError(f"image/reference mismatch: missing={missing}, extra={extra}")

    memory_sampler = ProcessGpuMemorySampler()
    memory_sampler.start()
    models = []
    member_scores: list[dict[str, float]] = []
    member_results = []
    for weight, expected in zip(args.weights, reference_scores):
        load_started = time.perf_counter()
        model = YOLO(str(weight))
        model.predict(source=str(images[0]), conf=0.001, imgsz=args.imgsz, device=0, save=False, verbose=False)
        cuda_sync(torch)
        cold_start = time.perf_counter() - load_started
        scores, throughput = predict_scores(
            model, images, imgsz=args.imgsz, batch=args.batch, torch_module=torch,
        )
        latency = latency_samples(
            model, images, imgsz=args.imgsz, torch_module=torch, warmup=args.warmup,
        )
        score_diffs = [abs(scores[name] - expected[name]) for name in names]
        member_results.append({
            "weight": str(weight),
            "weight_bytes": weight.stat().st_size,
            "weight_sha256": sha256_file(weight),
            "cold_start_seconds": cold_start,
            "throughput": throughput,
            "latency_batch1": latency,
            "reference_score_max_abs_diff": max(score_diffs),
        })
        member_scores.append(scores)
        models.append(model)

    rows = []
    reference_rows = []
    for name in names:
        score = statistics.fmean(member[name] for member in member_scores)
        reference_score = statistics.fmean(member[name] for member in reference_scores)
        common = {
            "file_name": name,
            "true_label": metadata[name]["true_label"],
            "min_bbox_area": metadata[name]["min_bbox_area"],
        }
        rows.append({**common, "max_conf": score, "pred": int(score >= args.threshold)})
        reference_rows.append({
            **common,
            "max_conf": reference_score,
            "pred": int(reference_score >= args.threshold),
        })

    current_metrics = metrics(rows)
    reference_metrics = metrics(reference_rows)
    prediction_differences = [
        {
            "file_name": row["file_name"],
            "reference_pred": ref["pred"],
            "current_pred": row["pred"],
            "reference_score": ref["max_conf"],
            "current_score": row["max_conf"],
        }
        for row, ref in zip(rows, reference_rows)
        if row["pred"] != ref["pred"]
    ]
    ensemble_latency = {
        key: sum(float(member["latency_batch1"][key]) for member in member_results)
        for key in ("mean_ms", "p50_ms", "p95_ms", "min_ms", "max_ms")
    }
    ensemble_latency["method"] = "sum_of_sequential_member_latency"
    ensemble_throughput = len(images) / sum(
        float(member["throughput"]["wall_seconds"]) for member in member_results
    )

    process_gpu_memory = memory_sampler.stop()
    output = {
        "schema_version": 1,
        "kind": "n0_yolo_nvidia_benchmark",
        "created_unix": time.time(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "process_gpu_memory": process_gpu_memory,
        },
        "protocol": {
            "threshold": args.threshold,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "member_count": len(args.weights),
            "fusion": "equal arithmetic mean of max detection confidence",
        },
        "dataset": {
            "images": str(args.images),
            "member_count": len(images),
            "inventory_sha256": inventory_sha,
        },
        "members": member_results,
        "aggregate": {
            "metrics": current_metrics,
            "reference_metrics": reference_metrics,
            "prediction_difference_count": len(prediction_differences),
            "prediction_differences": prediction_differences,
            "score_max_abs_diff": max(
                abs(row["max_conf"] - ref["max_conf"])
                for row, ref in zip(rows, reference_rows)
            ),
            "sequential_latency": ensemble_latency,
            "sequential_images_per_second": ensemble_throughput,
        },
        "per_image": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "metrics": current_metrics,
        "reference_metrics": reference_metrics,
        "prediction_difference_count": len(prediction_differences),
        "score_max_abs_diff": output["aggregate"]["score_max_abs_diff"],
        "sequential_latency": ensemble_latency,
        "sequential_images_per_second": ensemble_throughput,
    }, ensure_ascii=False, indent=2))
    return 0 if not prediction_differences else 2


if __name__ == "__main__":
    raise SystemExit(main())
