#!/usr/bin/env python3
"""社区开源火灾检测模型云端(4090)诊断性评估 v2（逐图容错版）。

状态：DIAGNOSTIC ONLY。读取官方图片标签做阈值校准，只用于校赛消融表的
"开源社区模型对比"参照行，不用于晋升、排名或 ensemble 融合。

治理约束：
- 只在官方 1100 张上评估（其中约 47 张与 D-Fire 近重复，属轻微污染，需披露）。
- 禁止在 DFS 压力集或 DFS 负样本上评估（大概率在社区模型训练集内，必然污染）。

模式：
  run   --weights W --score-out S.csv     单模型逐图推理（每图独立 try/except）
  merge --models-dir D --out-dir O        合并各模型分数并计算指标
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

LIST_CSV = "/root/work/dfs_h25_runs/evaluation/pooled_oof_predictions.csv"
IMAGES_ROOT = "/root/work/dfs_h25_4090_bundle/dataset/images/all"
DEV_MANIFEST = "/root/work/community_models/dev220_manifest.csv"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def calibrate_max_f1(scores, labels):
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    npos = sum(labels)
    best = (-1.0, -1.0, 0.0)
    for k in range(len(order) + 1):
        thr = 0.0 if k == len(order) else scores[order[k]]
        tp = sum(1 for i, s in enumerate(scores) if s >= thr and labels[i] == 1)
        fp = sum(1 for i, s in enumerate(scores) if s >= thr and labels[i] == 0)
        fn = npos - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / npos if npos else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        cand = (f1, rec, thr)
        if cand > best:
            best = cand
    f1, rec, thr = best
    tp = sum(1 for i, s in enumerate(scores) if s >= thr and labels[i] == 1)
    fp = sum(1 for i, s in enumerate(scores) if s >= thr and labels[i] == 0)
    fn = npos - tp
    tn = len(scores) - tp - fp - fn
    prec = tp / (tp + fp) if tp + fp else 0.0
    return {"threshold": round(thr, 6), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(prec, 6), "recall": round(rec, 6), "f1": round(f1, 6)}


def load_list():
    rows = list(csv.DictReader(open(LIST_CSV, encoding="utf-8-sig")))
    files = [r["file_name"] for r in rows]
    labels = [int(r["true_label"]) for r in rows]
    folds = [r.get("fold", "") for r in rows]
    fams = [r.get("source_family", "") for r in rows]
    dev_names = {r["file_name"] for r in csv.DictReader(open(DEV_MANIFEST, encoding="utf-8-sig"))}
    return files, labels, folds, fams, [f in dev_names for f in files]


def run_mode(weights: str, score_out: str, imgsz: int, conf: float) -> int:
    import torch
    from ultralytics import YOLO

    files, _, _, _, _ = load_list()
    w = Path(weights)
    model = YOLO(str(w))
    names = {str(k): str(v) for k, v in model.names.items()}
    fire_idx = {int(k) for k, v in model.names.items() if str(v).strip().lower() == "fire"}
    if not fire_idx:
        raise RuntimeError(f"no fire class in names: {names}")
    print(f"{w.stem}: classes={names} fire_idx={sorted(fire_idx)}")

    _ = list(model.predict(source=[str(Path(IMAGES_ROOT) / f) for f in files[:8]],
                           imgsz=imgsz, conf=conf, verbose=False))
    torch.cuda.empty_cache()

    scores, errors = [], []
    t0 = time.time()
    for i, fn in enumerate(files):
        try:
            r = model.predict(source=str(Path(IMAGES_ROOT) / fn), imgsz=imgsz, conf=conf,
                              verbose=False, stream=True).__next__()
            if r.boxes is None or len(r.boxes) == 0:
                scores.append(0.0)
            else:
                confs = [float(c) for c, cls in zip(r.boxes.conf.tolist(), r.boxes.cls.tolist())
                         if int(cls) in fire_idx]
                scores.append(max(confs) if confs else 0.0)
        except Exception as exc:  # noqa: BLE001
            scores.append(0.0)
            errors.append({"file_name": fn, "error": repr(exc)[:200]})
            torch.cuda.empty_cache()
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(files)} elapsed={time.time()-t0:.0f}s")
    elapsed = time.time() - t0

    with open(score_out, "w", newline="", encoding="utf-8") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["file_name", f"score_{w.stem}"])
        wcsv.writerows(zip(files, scores))
    meta = {"alias": w.stem, "weights": str(w), "weight_sha256": sha256(w),
            "size_bytes": w.stat().st_size, "class_names": names,
            "throughput_imgs_per_s": round(len(files) / elapsed, 2),
            "wall_time_s": round(elapsed, 1), "per_image_errors": errors}
    with open(score_out.replace(".csv", "_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"{w.stem}: done {len(files)} imgs in {elapsed:.0f}s ({meta['throughput_imgs_per_s']} img/s), errors={len(errors)}")
    return 0


def merge_mode(models_dir: str, out_dir: str) -> int:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files, labels, folds, fams, is_dev = load_list()
    n = len(files)

    per_model, columns = {}, ["file_name", "true_label", "fold", "source_family", "is_dev220"]
    summary = {"status": "DIAGNOSTIC_ONLY_reads_official_labels", "n_images": n, "models": []}

    for meta_path in sorted(Path(models_dir).glob("*_meta.json")):
        meta = json.load(open(meta_path, encoding="utf-8"))
        alias = meta["alias"]
        srow = list(csv.DictReader(open(Path(models_dir) / f"{alias}_scores.csv", encoding="utf-8")))
        if len(srow) != n:
            print(f"skip {alias}: row mismatch {len(srow)} != {n}")
            continue
        scores = [float(r[f"score_{alias}"]) for r in srow]
        columns.append(f"score_{alias}")
        per_model[alias] = scores

        full = calibrate_max_f1(scores, labels)
        dev_idx = [i for i in range(n) if is_dev[i]]
        dev = calibrate_f1_dev(scores, labels, dev_idx)
        neg = sorted((s for s, lb in zip(scores, labels) if lb == 0), reverse=True)
        entry = {k: meta.get(k) for k in ["alias", "weight_sha256", "size_bytes", "class_names",
                                          "throughput_imgs_per_s", "wall_time_s", "per_image_errors"]}
        entry.update({
            "metrics_full1100_at_dev_max_f1": full,
            "metrics_dev220_at_dev_max_f1": dev,
            "negative_score_top10": [round(x, 4) for x in neg[:10]],
            "negative_score_median": round(sorted(neg)[len(neg) // 2], 6),
        })
        summary["models"].append(entry)
        print(f"{alias}: full1100 F1={full['f1']:.6f} TP/FP/FN/TN={full['tp']}/{full['fp']}/{full['fn']}/{full['tn']} "
              f"thr={full['threshold']:.4f} | dev220 F1={dev['f1']:.6f}")

    table = [columns]
    for i in range(n):
        table.append([files[i], labels[i], folds[i], fams[i], int(is_dev[i])]
                     + [per_model[a][i] for a in per_model])
    with open(out / "per_image_scores.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(table)
    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"saved: {out/'per_image_scores.csv'}")
    print(f"saved: {out/'metrics.json'}")
    return 0


def calibrate_f1_dev(scores, labels, dev_idx):
    ds = [scores[i] for i in dev_idx]
    dl = [labels[i] for i in dev_idx]
    return calibrate_max_f1(ds, dl)


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("run")
    r.add_argument("--weights", required=True)
    r.add_argument("--score-out", required=True)
    r.add_argument("--imgsz", type=int, default=640)
    r.add_argument("--conf", type=float, default=0.001)
    m = sub.add_parser("merge")
    m.add_argument("--models-dir", required=True)
    m.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    if args.mode == "run":
        return run_mode(args.weights, args.score_out, args.imgsz, args.conf)
    return merge_mode(args.models_dir, args.out_dir)


if __name__ == "__main__":
    main()
