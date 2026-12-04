"""并排比较多个盲测池候选方案报告。

读取多个 report.json 文件，对齐后输出 Markdown 对比表与 JSON 差异文件，
同时计算逐图预测的找回、丢失、新增误报和共同正确负样本数量。

用法：
    python -m scripts.compare_candidates_blind \\
        --pool blind_val_v1_dev \\
        --reports r1.json r2.json r3.json \\
        --out comparison.md
"""
from __future__ import annotations
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def load_report(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def per_image_scores_path(report: dict, report_path: Path) -> Path:
    # 默认约定：report.json 与 per_image_scores.csv 位于同一目录。
    return report_path.parent / "per_image_scores.csv"


def compare(reports: dict[str, dict], report_paths: dict[str, Path]) -> dict:
    """返回按 file_name 对齐的 {candidate: per_image_scores}。"""
    per_image = {}
    for cand, rpt in reports.items():
        p = per_image_scores_path(rpt, report_paths[cand])
        if not p.exists():
            print(f"  [警告] 候选方案 {cand} 缺少逐图分数文件：{p}", flush=True)
            continue
        for row in csv.DictReader(open(p, encoding="utf-8-sig")):
            fn = row["file_name"]
            per_image.setdefault(fn, {})[cand] = {
                "pred": int(row.get("final_pred", row.get("pred", 0))),
                "true": int(row.get("true_label", row.get("label", 0))),
            }
    return per_image


def overlap_stats(per_image: dict, base: str, others: list[str]) -> dict:
    """计算其他候选方案在相同图像上相对于基线候选方案的变化。"""
    res = {}
    for other in others:
        recovered = lost = new_fp = true_neg_agree = 0
        for fn, scores in per_image.items():
            if base not in scores or other not in scores:
                continue
            b_pred = scores[base]["pred"]
            o_pred = scores[other]["pred"]
            t = scores[base]["true"]
            if b_pred == 0 and o_pred == 1 and t == 1:
                recovered += 1
            elif b_pred == 1 and o_pred == 0 and t == 1:
                lost += 1
            elif b_pred == 0 and o_pred == 1 and t == 0:
                new_fp += 1
            elif b_pred == 0 and o_pred == 0 and t == 0:
                true_neg_agree += 1
        res[other] = {
            "recovered_fns": recovered,
            "lost_tps": lost,
            "new_fps": new_fp,
            "true_neg_agree": true_neg_agree,
        }
    return res


def write_markdown(out: Path, reports: dict[str, dict], overlaps: dict):
    md = ["# 盲测池候选方案对比"]
    md.append("")
    md.append("| 候选方案 | 总样本数 | 正样本数 | 负样本数 | F1 | 精确率 | 召回率 | TP | FP | FN | TN |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cand, rpt in reports.items():
        o = rpt["overall"]
        md.append(f"| {cand} | {rpt['n_total']} | {rpt['n_pos']} | {rpt['n_neg']} | "
                 f"{o['f1']} | {o['precision']} | {o['recall']} | "
                 f"{o['tp']} | {o['fp']} | {o['fn']} | {o['tn']} |")
    md.append("")
    md.append("## 各候选方案的分类别结果")
    for cand, rpt in reports.items():
        md.append(f"### {cand}")
        md.append("| 类别 | 样本数 | F1 | 精确率 | 召回率 | 误报率 |")
        md.append("|---|---:|---:|---:|---:|---:|")
        for c, s in sorted(rpt.get("per_category", {}).items()):
            md.append(f"| {c} | {s.get('count', s.get('n', 0))} | {s['f1']} | "
                     f"{s['precision']} | {s['recall']} | {s.get('fp_rate', 0)} |")
        md.append("")
    md.append("## 相对于基线候选方案的预测变化")
    for base, ov in overlaps.items():
        md.append(f"### 基线 = {base}")
        for other, st in ov.items():
            md.append(f"- 对比 **{other}**：找回 FN = {st['recovered_fns']}，"
                     f"丢失 TP = {st['lost_tps']}，新增 FP = {st['new_fps']}，"
                     f"共同正确负样本 = {st['true_neg_agree']}")
        md.append("")
    out.write_text("\n".join(md), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pool", required=True)
    p.add_argument("--reports", required=True, nargs="+", type=Path,
                   help="一个或多个 report.json 文件；候选方案名取自各报告的 candidate 字段。")
    p.add_argument("--out", default="comparison.md", type=Path)
    args = p.parse_args()

    report_paths = {}
    reports = {}
    for r in args.reports:
        d = load_report(r)
        cand = d.get("candidate") or r.stem
        report_paths[cand] = r
        reports[cand] = d

    per_image = compare(reports, report_paths)
    if len(reports) >= 2:
        base = next(iter(reports))
        others = [c for c in reports if c != base]
        overlaps = overlap_stats(per_image, base, others)
    else:
        overlaps = {}

    write_markdown(args.out, reports, overlaps)
    json_out = args.out.with_suffix(".json")
    json_out.write_text(json.dumps(
        {"reports": {c: r["overall"] for c, r in reports.items()},
         "overlap_vs_" + next(iter(reports)): overlaps},
        indent=2), encoding="utf-8")
    print(f"已写入 {args.out}")
    print(f"已写入 {json_out}")


if __name__ == "__main__":
    main()
