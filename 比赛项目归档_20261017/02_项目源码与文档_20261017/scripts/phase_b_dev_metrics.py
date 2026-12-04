"""Phase B dev-metrics + paired comparison + bootstrap CI.

Reads each phase_b seed run, runs the official 220 dev set through
best.pt, computes image-level TP/FP/FN/TN at the pre-registered
threshold 0.11, then computes paired bootstrap CIs across seeds.

Outputs:
  * per-seed JSON at <run_dir>/dev_metrics.json
  * combined JSON at <output_root>/phase_b_dev_metrics.json
"""
from __future__ import annotations

import argparse
import csv
import json
import hashlib
import random
import statistics
import subprocess
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

# Pre-registered per docs/coordination/项目执行计划.md §8.2.3.
PUBLIC_THRESHOLD = 0.11
SEEDS = (20260721, 20260722, 20260723)
VAL_IMAGES_DIR = Path(r"F:\AI\fire_project\datasets\fire_yolo\images\val")
VAL_IMAGE_JSON = Path(r"C:\Users\34756\Desktop\人工智能挑战赛\train\train_image.json")
PYTHON_BIN = Path(r"F:\AI\fire_yolo\Scripts\python.exe")
OUTPUT_ROOT = Path(r"F:\AI\fire_project\runs\phase_b_20260810")
BOOTSTRAP_RESAMPLES = 2000
EXPECTED_DEV_COUNT = 220
PREDICTION_DIR_NAME = "predict_dev_full220_v2"
SUPPORTED_IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})


@dataclass
class SeedMetrics:
    seed: int
    run_dir: str
    best_pt: str
    best_pt_sha256: str | None
    threshold: float
    inference_imgsz: int
    n: int
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    f1: float
    positive_rate: float
    per_image_f1_min: float
    per_image_max_conf_max: float
    per_image_max_conf_min: float


def _sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _iter_image_files(directory: Path) -> list[Path]:
    """Return every supported image file in deterministic name order."""
    return sorted(
        (path for path in directory.iterdir()
         if path.is_file() and path.suffix.casefold() in SUPPORTED_IMAGE_SUFFIXES),
        key=lambda path: path.name.casefold(),
    )


def _inventory_sha256(paths: Iterable[Path]) -> str:
    """Fingerprint the exact evaluation member names and contents."""
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update((_sha256_file(path) or "").encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _run_predict(best_pt: Path, output_dir: Path, *, imgsz: int = 640) -> dict:
    if output_dir.exists():
        return {
            "exit_code": 2,
            "stderr_tail": f"refuse existing prediction directory: {output_dir}",
            "stdout_tail": "",
        }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(PYTHON_BIN), "-c",
        f"""
import os
os.environ.setdefault('YOLO_CONFIG_DIR', r'{output_dir / "_ultralytics_cfg"}')
from ultralytics import YOLO
m = YOLO(r'{best_pt}')
m.predict(
    source=r'{VAL_IMAGES_DIR}',
    conf=0.001, imgsz={imgsz}, save=False, save_txt=True, save_conf=True,
    project=r'{output_dir.parent}', name=r'{output_dir.name}',
    exist_ok=False, device=0, verbose=False,
)
"""
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    return {
        "exit_code": proc.returncode,
        "stderr_tail": proc.stderr[-1500:],
        "stdout_tail": proc.stdout[-500:],
    }


def _minimum_bbox_area(label_path: Path) -> float | None:
    if not label_path.is_file():
        return None
    areas: list[float] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            areas.append(float(parts[3]) * float(parts[4]))
        except ValueError:
            continue
    return min(areas) if areas else None


def _aggregate_predictions(
    predict_dir: Path,
    threshold: float,
    *,
    image_paths: list[Path] | None = None,
    gt_index: dict[str, int] | None = None,
    gt_label_dir: Path | None = None,
    expected_count: int = EXPECTED_DEV_COUNT,
) -> dict:
    """Walk ultralytics' labels/ dir, build per-image max conf, then
    threshold to 0/1."""
    label_dir = predict_dir / "labels"
    if not label_dir.exists():
        return {"error": f"labels dir missing: {label_dir}"}
    if gt_index is None:
        with VAL_IMAGE_JSON.open(encoding="utf-8-sig") as handle:
            gt_index = json.load(handle)
    if image_paths is None:
        image_paths = _iter_image_files(VAL_IMAGES_DIR)
    if len(image_paths) != expected_count:
        return {
            "error": f"dev member count must be {expected_count}, got {len(image_paths)}",
        }
    names = [path.name for path in image_paths]
    if len({path.stem.casefold() for path in image_paths}) != len(image_paths):
        return {"error": "dev image stems must be unique across file extensions"}
    unknown_gt = sorted(set(names) - set(gt_index))
    if unknown_gt:
        return {"error": f"dev images missing from GT index: {unknown_gt}"}
    per_image = []
    tp = fp = fn = tn = 0
    f1_per_image_cache = []
    for image_path in image_paths:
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
        true_label = int(gt_index[name])
        if pred == 1 and true_label == 1: tp += 1
        elif pred == 1 and true_label == 0: fp += 1
        elif pred == 0 and true_label == 1: fn += 1
        else: tn += 1
        per_image.append({
            "file_name": name, "true_label": true_label,
            "max_conf": round(max_conf, 6), "pred": pred,
            "min_bbox_area": (
                _minimum_bbox_area(gt_label_dir / f"{image_path.stem}.txt")
                if gt_label_dir is not None else None
            ),
        })
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    positive_rate = (tp + fp) / (tp + fp + fn + tn) if (tp + fp + fn + tn) else 0.0
    return {
        "threshold": threshold,
        "n": tp + fp + fn + tn,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1,
        "positive_rate": positive_rate,
        "per_image": per_image,
    }


def _per_seed_f1_from_image_labels(per_image: list[dict]) -> float:
    """Single-image F1 per §7.6.7 dev bucket. Not directly meaningful,
    but provided as a diagnostic."""
    tp = sum(1 for r in per_image if r["pred"] == 1 and r["true_label"] == 1)
    fp = sum(1 for r in per_image if r["pred"] == 1 and r["true_label"] == 0)
    fn = sum(1 for r in per_image if r["pred"] == 0 and r["true_label"] == 1)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if (p + r) else 0.0


def _metrics_from_rows(rows: list[dict]) -> dict[str, float | int]:
    tp = sum(1 for row in rows if row["pred"] == 1 and row["true_label"] == 1)
    fp = sum(1 for row in rows if row["pred"] == 1 and row["true_label"] == 0)
    fn = sum(1 for row in rows if row["pred"] == 0 and row["true_label"] == 1)
    tn = sum(1 for row in rows if row["pred"] == 0 and row["true_label"] == 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1,
    }


def _paired_image_bootstrap(
    predictions_by_seed: list[list[dict]],
    n_resamples: int = BOOTSTRAP_RESAMPLES,
) -> dict:
    """Resample shared image indices and average each seed's recomputed metric."""
    if not predictions_by_seed:
        raise ValueError("at least one seed prediction set is required")
    names = [[row["file_name"] for row in rows] for rows in predictions_by_seed]
    if any(current != names[0] for current in names[1:]):
        raise ValueError("paired bootstrap requires identical ordered image members")
    n_images = len(names[0])
    if n_images == 0:
        raise ValueError("paired bootstrap requires non-empty predictions")
    rng = random.Random(20260810)
    samples: dict[str, list[float]] = {key: [] for key in ("f1", "precision", "recall", "fp", "fn")}
    for _ in range(n_resamples):
        indices = [rng.randrange(n_images) for _ in range(n_images)]
        seed_metrics = [
            _metrics_from_rows([rows[index] for index in indices])
            for rows in predictions_by_seed
        ]
        for key in samples:
            samples[key].append(statistics.fmean(float(metrics[key]) for metrics in seed_metrics))
    result = {}
    for key, values in samples.items():
        values.sort()
        result[key] = {
            "ci_low": values[int(0.025 * n_resamples)],
            "ci_high": values[int(0.975 * n_resamples) - 1],
            "n_resamples": n_resamples,
            "unit": "paired_image",
        }
    return result


def _seed_disagreement(predictions_by_seed: list[list[dict]]) -> dict:
    names = [[row["file_name"] for row in rows] for rows in predictions_by_seed]
    if not names or any(current != names[0] for current in names[1:]):
        raise ValueError("seed disagreement requires aligned predictions")
    rows = []
    for index, name in enumerate(names[0]):
        predictions = [seed_rows[index]["pred"] for seed_rows in predictions_by_seed]
        if len(set(predictions)) > 1:
            rows.append({"file_name": name, "predictions": predictions})
    return {"count": len(rows), "items": rows}


def _bbox_bucket_recall(rows: list[dict]) -> dict:
    buckets = {
        "le_0.001": lambda area: area <= 0.001,
        "0.001_to_0.005": lambda area: 0.001 < area <= 0.005,
        "gt_0.005": lambda area: area > 0.005,
    }
    output = {}
    for name, predicate in buckets.items():
        members = [row for row in rows if row["true_label"] == 1 and row["min_bbox_area"] is not None and predicate(row["min_bbox_area"])]
        output[name] = {
            "n": len(members),
            "recall": (sum(row["pred"] == 1 for row in members) / len(members)) if members else None,
        }
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    parser.add_argument("--threshold", type=float, default=PUBLIC_THRESHOLD)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--run-template", default="yolo11n_official880_seed{seed}",
        help="Run directory name template; must contain {seed}.",
    )
    parser.add_argument(
        "--combined-output-name", default="phase_b_dev_metrics.json",
        help="Combined metrics JSON filename under --output-root.",
    )
    args = parser.parse_args(argv)
    if "{seed}" not in args.run_template:
        parser.error("--run-template must contain {seed}")
    if Path(args.combined_output_name).name != args.combined_output_name:
        parser.error("--combined-output-name must be a filename")
    if args.imgsz <= 0 or args.imgsz % 32 != 0:
        parser.error("--imgsz must be a positive multiple of 32")

    summaries: list[SeedMetrics] = []
    predictions_by_seed: list[list[dict]] = []
    image_paths = _iter_image_files(VAL_IMAGES_DIR)
    if len(image_paths) != EXPECTED_DEV_COUNT:
        print(f"FAIL: expected {EXPECTED_DEV_COUNT} dev images, got {len(image_paths)}", file=sys.stderr)
        return 1
    with VAL_IMAGE_JSON.open(encoding="utf-8-sig") as handle:
        gt_index: dict[str, int] = json.load(handle)
    gt_label_dir = VAL_IMAGES_DIR.parent.parent / "labels" / "val"
    inventory_sha256 = _inventory_sha256(image_paths)
    for seed in args.seeds:
        run_dir = args.output_root / args.run_template.format(seed=seed)
        best_pt = run_dir / "weights" / "best.pt"
        if not best_pt.exists():
            print(f"SKIP seed={seed}: best.pt not found at {best_pt}", file=sys.stderr)
            continue
        predict_dir = run_dir / PREDICTION_DIR_NAME
        proc = _run_predict(best_pt, predict_dir, imgsz=args.imgsz)
        if proc["exit_code"] != 0:
            print(f"FAIL seed={seed}: predict exit={proc['exit_code']}", file=sys.stderr)
            print(proc["stderr_tail"], file=sys.stderr)
            return 1
        agg = _aggregate_predictions(
            predict_dir,
            args.threshold,
            image_paths=image_paths,
            gt_index=gt_index,
            gt_label_dir=gt_label_dir,
        )
        if "error" in agg:
            print(f"FAIL seed={seed}: {agg['error']}", file=sys.stderr)
            return 1
        per_image = agg["per_image"]
        max_confs = [r["max_conf"] for r in per_image]
        summary = SeedMetrics(
            seed=seed,
            run_dir=str(run_dir),
            best_pt=str(best_pt),
            best_pt_sha256=_sha256_file(best_pt),
            threshold=args.threshold,
            inference_imgsz=args.imgsz,
            n=agg["n"],
            tp=agg["tp"], fp=agg["fp"], fn=agg["fn"], tn=agg["tn"],
            precision=agg["precision"], recall=agg["recall"], f1=agg["f1"],
            positive_rate=agg["positive_rate"],
            per_image_f1_min=_per_seed_f1_from_image_labels(per_image),
            per_image_max_conf_max=max(max_confs) if max_confs else 0.0,
            per_image_max_conf_min=min(max_confs) if max_confs else 0.0,
        )
        # Persist per-seed JSON
        per_seed_json = run_dir / "dev_metrics.json"
        per_seed_json.write_text(
            json.dumps({
                "seed": asdict(summary),
                "per_image": per_image,
            }, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        evaluation_manifest = {
            "kind": "phase_b_evaluation_manifest",
            "seed": seed,
            "threshold": args.threshold,
            "inference_imgsz": args.imgsz,
            "dev_member_count": len(image_paths),
            "dev_inventory_sha256": inventory_sha256,
            "best_pt_sha256": summary.best_pt_sha256,
            "prediction_dir": str(predict_dir),
            "evaluation_script_sha256": _sha256_file(Path(__file__)),
        }
        evaluation_manifest_path = run_dir / "evaluation_manifest_full220_v2.json"
        evaluation_manifest_path.write_text(
            json.dumps(evaluation_manifest, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        evaluation_complete = {
            "kind": "phase_b_evaluation_complete",
            "exit_code": 0,
            "evaluation_manifest_sha256": _sha256_file(evaluation_manifest_path),
            "dev_metrics_sha256": _sha256_file(per_seed_json),
        }
        (run_dir / "evaluation_complete_full220_v2.json").write_text(
            json.dumps(evaluation_complete, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        summaries.append(summary)
        predictions_by_seed.append(per_image)
        print(json.dumps(asdict(summary), ensure_ascii=False, indent=2))

    if not summaries:
        print("NO_SUMMARIES", file=sys.stderr)
        return 1

    combined = {
        "kind": "phase_b_dev_metrics",
        "threshold": args.threshold,
        "inference_imgsz": args.imgsz,
        "dev_member_count": len(image_paths),
        "dev_inventory_sha256": inventory_sha256,
        "seeds": [s.seed for s in summaries],
        "summaries": [asdict(s) for s in summaries],
        "seed_mean": {
            key: statistics.fmean(float(getattr(summary, key)) for summary in summaries)
            for key in ("f1", "precision", "recall", "positive_rate", "fp", "fn")
        },
        "seed_std": {
            key: statistics.pstdev(float(getattr(summary, key)) for summary in summaries)
            for key in ("f1", "precision", "recall", "positive_rate", "fp", "fn")
        },
        "paired_image_bootstrap": _paired_image_bootstrap(predictions_by_seed),
        "seed_disagreement": _seed_disagreement(predictions_by_seed),
        "bbox_bucket_recall_by_seed": {
            str(summary.seed): _bbox_bucket_recall(rows)
            for summary, rows in zip(summaries, predictions_by_seed)
        },
    }
    out_path = args.output_root / args.combined_output_name
    out_path.write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WROTE {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
