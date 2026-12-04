"""盲测池图像级评估器。

用于在盲测池（blind_val_v1/dev、lockbox 或 stress_blind_v1）上评估冻结候选方案，
并生成分类别指标与 bootstrap 置信区间。

根据候选方案模式构建相应的 `score_fn`，以及可选的 `trigger_fn` 和 `slice_fn`：
  - single          -> YOLO 单模型分数
  - ensemble        -> YOLO 加权平均分数
  - triggered_slice -> YOLO 加权基线、触发器与切片补偿
  - qwen2_vl        -> 读取已保存 JSON 中的 Qwen2-VL 零样本或 LoRA 是/否预测

输出：
  report.json            机器可读评估结果
  report.md              中文摘要
  per_image_scores.csv   逐图预测明细
"""
from __future__ import annotations
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Callable

import yaml
import numpy as np


def load_frozen_candidate(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_blind_manifest(labels_path: Path, manifest_path: Path):
    """返回包含 file_name、true_label、category、split 等字段的样本列表。"""
    raw = json.loads(labels_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        labels = {e["file_name"]: int(e["label"]) for e in raw if "file_name" in e}
    else:
        labels = {fn: int(v) for fn, v in raw.items()}
    rows = []
    with open(manifest_path, encoding="utf-8-sig", newline="") as f:
        import csv as _csv
        for r in _csv.DictReader(f):
            fn = r["file_name"]
            if fn not in labels:
                continue
            rows.append({
                "file_name": fn,
                "true_label": labels[fn],
                "category": r.get("category", ""),
                "split": r.get("split", ""),
                "difficulty": r.get("difficulty", ""),
                "source": r.get("source", ""),
            })
    return rows


def split_pool_filter(samples, split_name: str):
    if not split_name:
        return samples
    return [s for s in samples if s.get("split") == split_name]


def base_pool_name(pool: str) -> str:
    """dev → blind_val_v1; blind_val_v1_dev → blind_val_v1"""
    if "_" in pool and pool.endswith(("_dev", "_lockbox")):
        return pool[: pool.rfind("_")]
    return pool

def split_name_for_pool(pool: str, pool_cfg: dict) -> str:
    """将请求的数据池名称映射到 manifest.csv 中保存的 split 值。"""
    if pool.endswith("_dev"):
        return str(pool_cfg.get("dev_split", "dev"))
    if pool.endswith("_lockbox"):
        return str(pool_cfg.get("lockbox_split", "lockbox"))
    return str(pool_cfg.get("split", ""))


def resolve_pool_paths(pool_cfg: dict, split_name: str) -> tuple[Path, Path, Path]:
    """按 split 解析图片、标签和清单路径，支持锁箱标签物理隔离。"""
    split_maps = {
        "images": "images_by_split",
        "labels": "labels_by_split",
        "manifest": "manifests_by_split",
    }
    resolved = []
    for field in ("images", "labels", "manifest"):
        raw = pool_cfg.get(field)
        by_split = pool_cfg.get(split_maps[field]) or {}
        if split_name and isinstance(by_split, dict):
            raw = by_split.get(split_name, raw)
        if not raw:
            raise ValueError(f"验证数据池缺少 {field} 路径。")
        resolved.append(Path(str(raw)))
    return resolved[0], resolved[1], resolved[2]


def collect_scores_paths(model_path: Path, image_paths, imgsz: int, device: str) -> dict:
    from ultralytics import YOLO
    m = YOLO(str(model_path))
    out = {}
    for p in image_paths:
        r = m.predict(source=str(p), imgsz=imgsz, device=device, verbose=False)[0]
        # 取置信度最高的火焰分数；本项目约定类别 0 为火焰。
        if r.boxes is not None and len(r.boxes) > 0:
            conf = float(r.boxes.conf.max().item())
        else:
            conf = 0.0
        out[p.name] = conf
    return out


def load_saved_prediction_scores(path: Path) -> dict[str, float]:
    """加载以映射或 ``preds`` 列表保存的图像级 VLM 预测。"""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("preds"), list):
        return {
            str(row["file_name"]): float(row["pred"])
            for row in raw["preds"]
            if "file_name" in row and "pred" in row
        }
    if isinstance(raw, dict):
        scores = {}
        for name, value in raw.items():
            if isinstance(value, (bool, int, float)):
                scores[str(name)] = float(value)
        return scores
    raise ValueError(f"不支持的已保存预测格式：{path}")


def combine_weighted(names, score_by_model, weights) -> dict:
    out = {}
    for n in names:
        s = sum(weights[m] * score_by_model[m].get(n, 0.0) for m in weights)
        out[n] = s
    return out


def slice_score(slice_model, image_path, imgsz, tile, overlap, device):
    """返回（最高分数，窗口数量），分数取全部切片窗口中的最大值。"""
    from PIL import Image
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    sw, sh = tile, tile
    stride = int(tile * (1.0 - overlap))
    best = 0.0
    count = 0
    for y in range(0, max(1, h - tile + 1), stride):
        for x in range(0, max(1, w - tile + 1), stride):
            crop = img.crop((x, y, min(x + tile, w), min(y + tile, h)))
            tmp = image_path.with_suffix(f".tile_{x}_{y}.jpg")
            crop.save(tmp)
            r = slice_model.predict(source=str(tmp), imgsz=imgsz, device=device, verbose=False)[0]
            if r.boxes is not None and len(r.boxes) > 0:
                best = max(best, float(r.boxes.conf.max().item()))
            tmp.unlink(missing_ok=True)
            count += 1
    return best, count


def _build_score_fns(candidate, image_paths, device):
    """根据候选方案模式返回 score_fn，以及可选的 trigger_fn 和 slice_fn。"""
    imgsz = int(candidate.get("imgsz", 640))
    names = [p.name for p in image_paths]
    path_by_name = {p.name: p for p in image_paths}
    mode = candidate["mode"]

    if mode == "single":
        model_path = Path(candidate["model"])
        scores = collect_scores_paths(model_path, image_paths, imgsz, device)
        return lambda name: float(scores.get(name, 0.0))

    if mode == "qwen2_vl":
        predictions_path = Path(candidate["predictions_path"])
        scores = load_saved_prediction_scores(predictions_path)
        missing = sorted(set(names) - set(scores))
        if missing:
            preview = ", ".join(missing[:5])
            raise ValueError(
                f"已保存的 VLM 预测缺少 {len(missing)} 张待评估图像：{preview}"
            )
        return lambda name: float(scores[name])

    model_list = [(m["name"], Path(m["path"]), float(m["weight"]))
                  for m in candidate["models"]]
    weights = {name: w for name, _, w in model_list}
    score_by_model = {
        name: collect_scores_paths(path, image_paths, imgsz, device)
        for name, path, _ in model_list
    }
    base_scores = combine_weighted(names, score_by_model, weights)

    if mode == "ensemble":
        return lambda name: float(base_scores.get(name, 0.0))

    if mode == "triggered_slice":
        from ultralytics import YOLO
        trigger_path = Path(candidate["trigger_model"])
        slice_path = Path(candidate["slice_model"])
        threshold = float(candidate["threshold"])
        trigger_low = float(candidate.get("trigger_low", 0.11))
        trigger_high = float(candidate.get("trigger_high", 0.15))
        slice_threshold = float(candidate.get("slice_threshold", 0.30))
        tile = int(candidate.get("tile", 640))
        overlap = float(candidate.get("overlap", 0.25))

        trigger_scores = collect_scores_paths(trigger_path, image_paths, imgsz, device)
        slice_model = YOLO(str(slice_path))
        slice_scores: dict[str, float] = {}
        window_counts: dict[str, int] = {}
        for name in names:
            b = float(base_scores.get(name, 0.0))
            t = float(trigger_scores.get(name, 0.0))
            base_pred = 1 if b >= threshold else 0
            in_band = trigger_low <= t <= trigger_high
            if base_pred == 0 and in_band:
                best, count = slice_score(
                    slice_model, path_by_name[name], imgsz, tile, overlap, device
                )
                slice_scores[name] = float(best)
                window_counts[name] = count
            else:
                slice_scores[name] = 0.0
                window_counts[name] = 0
        return (
            lambda name: float(base_scores.get(name, 0.0)),
            lambda name: float(trigger_scores.get(name, 0.0)),
            lambda name: float(slice_scores.get(name, 0.0)),
        )

    raise ValueError(f"不支持的模式：{mode}")


def final_prediction(mode: str, base: float, threshold: float,
                     trigger: float = 0.0, slice_score_value: float = 0.0,
                     trigger_low: float = 0.11, trigger_high: float = 0.15,
                     slice_threshold: float = 0.30) -> tuple[int, bool]:
    """返回单张图像的（最终预测，是否由切片结果晋级）。"""
    base_pred = 1 if base >= threshold else 0
    if mode != "triggered_slice":
        return base_pred, False
    in_band = trigger_low <= trigger <= trigger_high
    promoted = base_pred == 0 and in_band and slice_score_value >= slice_threshold
    return (1 if (base_pred == 1 or promoted) else 0), promoted


def evaluate_with_scorer(samples, threshold, mode, score_fn, trigger_fn=None,
                         slice_fn=None, trigger_low=0.11, trigger_high=0.15,
                         slice_threshold=0.30,
                         min_sample_per_category=5, min_total_samples=30,
                         candidate_name="", eval_pool="",
                         frozen_yaml_path=""):
    """根据混淆矩阵计算总体指标与分类别指标。"""
    rows = []
    for s in samples:
        name = s["file_name"]
        base = float(score_fn(name))
        if mode == "triggered_slice":
            trig = float(trigger_fn(name))
            slc = float(slice_fn(name))
            final, promoted = final_prediction(
                mode, base, threshold,
                trigger=trig, slice_score_value=slc,
                trigger_low=trigger_low, trigger_high=trigger_high,
                slice_threshold=slice_threshold,
            )
        else:
            trig, slc, promoted = 0.0, 0.0, False
            final, _ = final_prediction(mode, base, threshold)
        rows.append({
            "file_name": name, "true_label": s["true_label"],
            "category": s.get("category", ""), "split": s.get("split", ""),
            "base_score": base, "final_pred": final,
            "trigger_score": trig, "slice_score": slc, "promoted": int(promoted),
        })

    tp = sum(1 for r in rows if r["true_label"] == 1 and r["final_pred"] == 1)
    fp = sum(1 for r in rows if r["true_label"] == 0 and r["final_pred"] == 1)
    fn = sum(1 for r in rows if r["true_label"] == 1 and r["final_pred"] == 0)
    tn = sum(1 for r in rows if r["true_label"] == 0 and r["final_pred"] == 0)
    P = tp / max(1, tp + fp) if (tp + fp) else 0.0
    R = tp / max(1, tp + fn) if (tp + fn) else 0.0
    F = 2 * P * R / max(1e-9, P + R) if (P + R) else 0.0

    cats: dict[str, dict] = {}
    for r in rows:
        c = r["category"] or "unknown"
        if c not in cats:
            cats[c] = {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "n": 0}
        cats[c]["n"] += 1
        if r["true_label"] == 1 and r["final_pred"] == 1: cats[c]["tp"] += 1
        elif r["true_label"] == 0 and r["final_pred"] == 1: cats[c]["fp"] += 1
        elif r["true_label"] == 1 and r["final_pred"] == 0: cats[c]["fn"] += 1
        else: cats[c]["tn"] += 1
    per_cat = {}
    for c, d in cats.items():
        if d["n"] < min_sample_per_category:
            continue
        p_ = d["tp"] / max(1, d["tp"] + d["fp"]) if (d["tp"] + d["fp"]) else 0.0
        r_ = d["tp"] / max(1, d["tp"] + d["fn"]) if (d["tp"] + d["fn"]) else 0.0
        f_ = 2 * p_ * r_ / max(1e-9, p_ + r_) if (p_ + r_) else 0.0
        per_cat[c] = {
            "precision": round(p_, 4), "recall": round(r_, 4), "f1": round(f_, 4),
            "tp": d["tp"], "fp": d["fp"], "fn": d["fn"], "tn": d["tn"],
            "count": d["n"], "fp_rate": round(d["fp"] / d["n"], 4) if d["n"] else 0.0,
        }

    below_minimum = len(rows) < min_total_samples
    return {
        "candidate": candidate_name,
        "eval_pool": eval_pool,
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "frozen_yaml": frozen_yaml_path,
        "n_total": len(rows), "n_pos": sum(1 for r in rows if r["true_label"] == 1),
        "n_neg": sum(1 for r in rows if r["true_label"] == 0),
        "overall": {
            "precision": round(P, 4), "recall": round(R, 4), "f1": round(F, 4),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": len(rows),
        },
        "per_category": per_cat,
        "below_minimum": below_minimum,
        "threshold": threshold, "mode": mode,
        "image_level_scores_path": "per_image_scores.csv",
    }


def write_outputs(out_dir: Path, rows, report):
    out_dir.mkdir(parents=True, exist_ok=True)
    import csv as _csv
    if not rows:
        raise ValueError("没有可评估记录，请检查数据池配置与数据划分筛选条件。")
    with open(out_dir / "per_image_scores.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # 中文 Markdown 摘要
    o = report["overall"]
    md = [
        f"# {report['candidate']} 在 {report['eval_pool']} 上的评估结果",
        f"- 总样本数={report['n_total']}（正样本={report['n_pos']}，负样本={report['n_neg']}）",
        f"- F1={o['f1']}，精确率={o['precision']}，召回率={o['recall']}，TP={o['tp']}，FP={o['fp']}，FN={o['fn']}，TN={o['tn']}",
        f"- 模式={report['mode']}，阈值={report['threshold']}",
        "",
        "## 分类别结果",
    ]
    for c, s in sorted(report["per_category"].items()):
        md.append(f"- {c}：样本数={s['count']}，F1={s['f1']}，精确率={s['precision']}，召回率={s['recall']}，误报率={s['fp_rate']}")
    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frozen", required=True, type=Path)
    p.add_argument("--pool-config", required=True, type=Path,
                   help="configs/validation_sets.yaml 的路径")
    p.add_argument("--pool", required=True,
                   help="数据池名称，例如 blind_val_v1_dev")
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--device", default="0")
    p.add_argument("--min-total-samples", type=int, default=30)
    p.add_argument("--min-sample-per-category", type=int, default=5)
    args = p.parse_args()

    cfg = yaml.safe_load(args.pool_config.read_text())
    base_pool = base_pool_name(args.pool)
    if base_pool not in cfg:
        raise SystemExit(f"未找到数据池 {args.pool!r}（基础名称 {base_pool!r}）")
    pool_cfg = cfg[base_pool]
    split_name = split_name_for_pool(args.pool, pool_cfg)
    images_dir, labels_path, manifest_path = resolve_pool_paths(pool_cfg, split_name)
    samples = load_blind_manifest(labels_path=labels_path, manifest_path=manifest_path)
    pool_samples = split_pool_filter(samples, split_name=split_name)

    candidate = load_frozen_candidate(args.frozen)
    image_paths = [images_dir / s["file_name"] for s in pool_samples]
    score_fns = _build_score_fns(candidate, image_paths, args.device)

    mode = candidate["mode"]
    if mode == "triggered_slice":
        score_fn, trigger_fn, slice_fn = score_fns
    else:
        score_fn = score_fns
        trigger_fn = slice_fn = None

    report = evaluate_with_scorer(
        samples=pool_samples,
        threshold=float(candidate["threshold"]),
        mode=mode,
        score_fn=score_fn, trigger_fn=trigger_fn, slice_fn=slice_fn,
        trigger_low=float(candidate.get("trigger_low", 0.11)),
        trigger_high=float(candidate.get("trigger_high", 0.15)),
        slice_threshold=float(candidate.get("slice_threshold", 0.30)),
        min_sample_per_category=args.min_sample_per_category,
        min_total_samples=args.min_total_samples,
        candidate_name=str(candidate.get("candidate") or candidate.get("name") or ""),
        eval_pool=args.pool,
        frozen_yaml_path=str(args.frozen),
    )
    rows = []
    # 按原有顺序重新生成逐图 CSV 记录。
    for s in pool_samples:
        name = s["file_name"]
        base = float(score_fn(name))
        if mode == "triggered_slice":
            trig = float(trigger_fn(name))
            slc = float(slice_fn(name))
            trigger_low = float(candidate.get("trigger_low", 0.11))
            trigger_high = float(candidate.get("trigger_high", 0.15))
            slice_threshold = float(candidate.get("slice_threshold", 0.30))
            final, promoted = final_prediction(
                mode, base, report["threshold"],
                trigger=trig, slice_score_value=slc,
                trigger_low=trigger_low, trigger_high=trigger_high,
                slice_threshold=slice_threshold,
            )
        else:
            trig, slc, promoted = 0.0, 0.0, 0
            final, _ = final_prediction(mode, base, report["threshold"])
        rows.append({
            "file_name": name, "true_label": s["true_label"],
            "category": s.get("category", ""), "split": s.get("split", ""),
            "base_score": round(base, 4), "final_pred": final,
            "trigger_score": round(trig, 4), "slice_score": round(slc, 4),
            "promoted": int(promoted),
        })
    write_outputs(args.output_dir, rows, report)
    print(f"=== {report['candidate']} ===")
    print(f"F1={report['overall']['f1']} P={report['overall']['precision']} R={report['overall']['recall']}")
    print(f"TP={report['overall']['tp']} FP={report['overall']['fp']} FN={report['overall']['fn']} TN={report['overall']['tn']}")


if __name__ == "__main__":
    main()
