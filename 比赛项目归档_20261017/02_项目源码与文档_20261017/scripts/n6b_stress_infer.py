#!/usr/bin/env python3
"""N6.B 部署门槛专用：五折 last.pt 对 328 张 DFS 压力集的本地推理。

协议：docs/coordination/N6B平衡负样本双模式训练计划.md §5.2。
约束：压力集图片不上传云端；本脚本只在本地运行（RTX 4060 或 CPU）。
权重：每折 `oof/n5_h_fold{k}_seed20260723/weights/last.pt`（与云端 OOF 评分路径一致，
runner 第 150-153 行显式使用 last.pt）。

用法：
  F:/AI/fire_yolo/Scripts/python.exe scripts/n6b_stress_infer.py \
    --runs-root F:/AI/fire_project/runs/n6b_20260829/n6b_runs \
    --out F:/AI/fire_project/runs/n6b_20260829/stress_scores.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

STRESS_CSV = Path(r"C:\Users\34756\Desktop\人工智能挑战赛\runs\dfs_reliability_20260829\baseline_stress\n3_seed23_stress_predictions.csv")
DFS_IMAGES = Path(r"F:\AI\火灾\数据集\DFS\fireDetectVOCfinal\JPEGImages")
IMGSZ = 640
CONF = 0.001


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--stress-csv", default=str(STRESS_CSV))
    ap.add_argument("--images-root", default=str(DFS_IMAGES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--conf", type=float, default=CONF)
    args = ap.parse_args()

    from ultralytics import YOLO

    stress = list(csv.DictReader(open(args.stress_csv, encoding="utf-8-sig")))
    files = [r["file_name"] for r in stress]
    subtypes = [r["negative_subtype"] for r in stress]
    print(f"stress images: {len(files)} (smoke-only={sum(1 for s in subtypes if s=='smoke-only')}, "
          f"other-only={sum(1 for s in subtypes if s=='other-only')})")

    fold_scores = []
    for fold in range(5):
        weight = (Path(args.runs_root) / "oof" / f"n5_h_fold{fold}_seed20260723" / "weights" / "last.pt")
        if not weight.is_file():
            raise FileNotFoundError(weight)
        model = YOLO(str(weight))
        scores = []
        results = model.predict(source=[str(Path(args.images_root) / f) for f in files],
                                imgsz=args.imgsz, conf=args.conf, verbose=False, stream=True)
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                scores.append(0.0)
                continue
            confs = [float(c) for c, cls in zip(r.boxes.conf.tolist(), r.boxes.cls.tolist())
                     if int(cls) == 0]
            scores.append(max(confs) if confs else 0.0)
        fold_scores.append(scores)
        n_pos = sum(1 for s in scores if s >= 0.0061644616)
        print(f"fold{fold}: done, score>=0.00616 on {n_pos}/{len(files)}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = ["file_name", "negative_subtype"] + [f"score_fold{k}" for k in range(5)] + ["score_mean"]
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i, (fn, sub) in enumerate(zip(files, subtypes)):
            vals = [fold_scores[k][i] for k in range(5)]
            w.writerow([fn, sub] + [f"{v:.12g}" for v in vals] + [f"{sum(vals)/5:.12g}"])
    print(f"saved: {out}")
    return 0


if __name__ == "__main__":
    main()
