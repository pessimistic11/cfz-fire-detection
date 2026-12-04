"""FP/FN 错误样本分析器。

读取包含 file_name、true_label、pred、category 的 per_image_scores.csv，
生成带注释的错误表，并使用简单启发式规则推测每个 FP 和 FN 的根因。

用于人工审核盲测结果，在决定重训、重新调参或回退前分析候选方案的错误结构。
"""
from __future__ import annotations
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


ROOT_CAUSE_HEURISTICS = [
    ("small_far_fire", "目标较小或距离较远，可能可见信息不足"),
    ("smoke_with_flame", "烟雾遮挡火焰，模型置信度不足"),
    ("smoke_no_flame", "烟雾或夕阳混淆，非火焰外观接近火焰"),
    ("clear_flame", "清晰火焰漏检，可能存在编码或标注不一致"),
    ("clear_background", "背景误报，模型置信度过高"),
]


def cause_guess(category: str, is_fp: bool) -> str:
    for cat, msg in ROOT_CAUSE_HEURISTICS:
        if cat == category:
            return ("FP：" if is_fp else "FN：") + msg
    return "?"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scores", required=True, type=Path,
                   help="逐图分数 CSV，需包含 file_name、true_label、pred、category")
    p.add_argument("--out", required=True, type=Path,
                   help="输出 Markdown 表格的路径")
    args = p.parse_args()

    rows = list(csv.DictReader(open(args.scores, encoding="utf-8-sig")))
    fps, fns = [], []
    for r in rows:
        t = int(r.get("true_label", r.get("true", 0)))
        pr = int(r.get("pred", r.get("final_pred", 0)))
        if pr == t: continue
        rec = {
            "file_name": r["file_name"],
            "true": t, "pred": pr,
            "category": r.get("category", "?"),
            "raw_answer": r.get("raw_answer", "") if "raw_answer" in r else "",
            "score": r.get("base_score", r.get("score", "")),
            "cause_guess": cause_guess(r.get("category", "?"), is_fp=(pr == 1)),
        }
        if pr == 1: fps.append(rec)
        else: fns.append(rec)

    by_cat = defaultdict(lambda: {"fp": 0, "fn": 0})
    for r in fps: by_cat[r["category"]]["fp"] += 1
    for r in fns: by_cat[r["category"]]["fn"] += 1

    md = [f"# 错误样本（{len(fps)} 个 FP，{len(fns)} 个 FN）", "",
          "## 分类别统计",
          "| 类别 | FP | FN |", "|---|---:|---:|"]
    for c in sorted(by_cat):
        md.append(f"| {c} | {by_cat[c]['fp']} | {by_cat[c]['fn']} |")
    md.append("")
    md.append("## FP（预测为火焰，实际不是）")
    md.append("| 文件名 | 类别 | 原因推测 |", "|---|---|---|")
    for r in fps:
        md.append(f"| {r['file_name']} | {r['category']} | {r['cause_guess']} |")
    md.append("")
    md.append("## FN（实际为火焰，但被漏检）")
    md.append("| 文件名 | 类别 | 原因推测 |", "|---|---|---|")
    for r in fns:
        md.append(f"| {r['file_name']} | {r['category']} | {r['cause_guess']} |")
    args.out.write_text("\n".join(md), encoding="utf-8")
    print(f"已写入 {args.out}（{len(fps)} 个 FP，{len(fns)} 个 FN）")


if __name__ == "__main__":
    main()
