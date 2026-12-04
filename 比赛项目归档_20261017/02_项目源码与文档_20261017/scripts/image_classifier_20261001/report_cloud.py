"""Write a factual report only after independent local result verification."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from .common import N4_REVIEW, read_csv, read_json, verified_stage, write_csv, write_json


def value(number):
    return "N/A" if number is None else f"{number:.6f}"


def report(recovered, output):
    recovered, output = Path(recovered), Path(output)
    if output.exists():
        raise FileExistsError("report already exists; do not overwrite facts")
    verified_stage(recovered/"local_verification")
    verified = read_json(recovered/"local_verification/local_verification.json")
    root = recovered/"unpacked/results"
    original = read_json(root/"evaluation/verdict.json")
    environment = read_json(root/"environment.json")
    smoke = read_json(root/"smoke/smoke.json")
    performance = read_json(root/"features/performance.json")
    status = read_json(root/"run_status.json")
    migrations = read_csv(root/"evaluation/error_migration.csv")
    reviews = {r["file_name"]: r for r in read_csv(N4_REVIEW)}
    tagged = []
    for row in migrations:
        if row["transition"] in {"FP_to_TN", "TN_to_FP", "FN_to_TP", "TP_to_FN"}:
            old_review = reviews.get(row["file_name"], {})
            tagged.append({**row, "historical_semantic_category": old_review.get("semantic_category", "not_previously_reviewed"),
                           "historical_secondary_tags": old_review.get("secondary_tags", ""),
                           "claim": "historical AI pre-review where available; no new human labels"})
    write_csv(recovered/"paired_changed_images.csv", tagged)
    categories = Counter((r["transition"], r["historical_semantic_category"]) for r in tagged)
    write_csv(recovered/"paired_semantic_summary.csv", [{"transition": kind, "historical_semantic_category": name, "n": count}
                                                        for (kind, name), count in sorted(categories.items())])
    a, b = original["candidate"], original["n3_reference"]
    lines = ["# DINOv2整图分类来源隔离内部验证事实报告", "", "日期：2026-10-01。已完成云端运行、结果回收与本地独立核验。", "",
             f"裁决：**{verified['verdict']}**。N3默认提交入口与冻结资产保留。", "", "## 冻结协议与证据边界", "",
             "facebook/dinov2-base，revision=f9e44c814b77203eaa57a6bdbbd535f21ede1415；RGB完整画面按比例缩放并补边518，ImageNet标准化。",
             "骨干FP32/eval/关闭梯度与TF32，最后层CLS768维；训练侧StandardScaler加固定C=1的L2逻辑回归。无外部数据、裁剪、增强、融合或骨干微调。",
             "五个来源族：20次inner fit、5次outer fit；每个outer阈值只由训练侧inner OOF在Recall≥94%约束下选择。1100张每张恰好一次。",
             "这是来源隔离内部验证，数据已经被历史实验反复研究。N3使用历史pooled OOF全局阈值，新候选使用内层校准，比较不构成严格同协议显著性证明。", "",
             "## 正式外层结果", "", "| 模型 | F1 | Recall | Specificity | ROC-AUC | PR-AUC | TP | FP | FN | TN |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|" ]
    for name, m in [("N3冻结基线", b), ("DINOv2固定分类配置", a)]:
        lines.append("| "+name+" | "+" | ".join(value(m[k]) for k in ["f1", "recall", "specificity", "roc_auc", "pr_auc"])+" | "+" | ".join(str(m[k]) for k in ["tp", "fp", "fn", "tn"])+" |")
    lines += ["", f"ΔF1={a['f1']-b['f1']:+.6f}；ΔRecall={a['recall']-b['recall']:+.6f}。", "", "## 候选门槛", "",
              "| 检查 | 结果 |", "|---|---|"]
    descriptions = {"f1": "F1≥0.894130", "recall": "Recall≥0.940000", "fewer_fp": "FP<158", "families": "4个混合来源至少3个F1不低于N3"}
    lines += [f"| {descriptions[k]} | {'PASS' if passed else 'FAIL'} |" for k, passed in original["gates"].items()]
    lines += [f"| 1100覆盖、25次来源/scaler/阈值与SHA核验 | PASS |", "",
              "## 逐来源与阈值", "", "| 来源 | n | 正/负 | N3 F1 | 分类F1 | 分类Recall | 分类Specificity | 分类ROC-AUC | outer阈值 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for family in original["families"]:
        current, old, fold = family["candidate"], family["n3"], family["fold"]
        threshold = read_json(root/f"evaluation/fold{fold}/calibration.json")["threshold"]
        lines.append(f"| {family['source_family']} | {current['n']} | {current['positive']}/{current['negative']} | {value(old['f1'])} | {value(current['f1'])} | {value(current['recall'])} | {value(current['specificity'])} | {value(current['roc_auc'])} | {threshold:.12g} |")
    lines += ["", "全负来源的F1/Recall/AUC不适用，报告FP/TN/Specificity，不以零值加入混合来源比较。", "",
              "## 配对错误迁移与敏感性", ""]
    for key, n in original["transitions"].items(): lines.append(f"- {key}：{n}")
    sensitive = original["excluding_label_disputes"]
    lines += ["", f"保留官方标签正式评分；排除两张既有争议样本后的F1：分类{value(sensitive['candidate']['f1'])}、N3{value(sensitive['n3']['f1'])}；Recall：分类{value(sensitive['candidate']['recall'])}、N3{value(sensitive['n3']['recall'])}。",
              f"来源族重采样2000次ΔF1的95%描述区间：{original['source_bootstrap']['delta_f1_95_ci']}。只有五个来源族，且协议不同，区间仅作辅助证据。",
              "逐图迁移见回收目录paired_changed_images.csv；按既有语义聚合见paired_semantic_summary.csv。未被历史N4预审核的新增错误标记unknown，不补造人工审核事实。", "",
              "## 支持和不支持的结论", ""]
    if a["roc_auc"] > b["roc_auc"]:
        lines.append("本配置汇总ROC-AUC高于N3，说明这次内部验证的排序指标改善；不能据此保证来源迁移后的固定阈值达到Recall门槛。")
    else:
        lines.append("本配置汇总ROC-AUC没有优于N3；本次证据仅限制冻结CLS特征、输入和逻辑回归组合，不能否定整个整图分类方向。")
    if original["metric_gates_pass"]:
        lines.append("指标门槛通过；是否具备独立候选资格以真实推理一致性及本地核验裁决为准。最终全量训练和生产校准分数不作为泛化成绩。")
    else:
        failed = [descriptions[k] for k, passed in original["gates"].items() if not passed]
        lines.append("未通过："+"；".join(failed)+"。按冻结规则保留N3，不追加正则搜索、融合、微调或新seed。")
    lines += ["", "## 工程、环境与预算", "",
              f"RTX3090，显存{environment['vram_bytes']/1024**3:.2f}GiB，驱动{environment['driver']}，Python{environment['python']}，CUDA运行时{environment['cuda']}。",
              f"实际主要依赖：{environment['packages']}。pip check、安装报告和完整freeze已回收。",
              f"8图CUDA冒烟通过，单张/批量特征最大差{smoke['max_batch_single_feature_difference']:.8g}。",
              f"1100图特征提取{performance['seconds']:.2f}秒，final batch={performance['final_batch']}，OOM记录={performance['oom_events']}。",
              f"预算耗时{status['gpu_seconds_used']/60:.2f}分钟，含开机/上传/安装且启动估计另加5分钟余量；不是纯GPU计算时间或精确平台账单。",
              "实际新实例为30GB系统盘、50GB数据盘，工作区放数据盘；截图的100GB选择未用于实际资源判断。",
              "基础Python3.12不在默认PATH；同一官方Python3.11.13安装包分别经uv慢下载和本地补发安装，最终运行使用补发副本。没有修改系统驱动或放宽模型协议。",
              "结果回收、哈希与逐图复算完成后按计划关机；关机执行记录见回收目录。", "",
              "## 产物", "",
              f"回收根目录：`{recovered.as_posix()}`。云端结果位于unpacked/results，local_verification记录独立复算。",
              "features保存矩阵及成员SHA；evaluation保存25次fit成员/scaler、inner分数/阈值、outer预测、逐图错误迁移和裁决。",
              "若门槛通过，final与candidate_package保存独立候选冻结件，final_inference保存整数JSON和推理一致性；未通过不生成最终候选。",
              "N3三权重、冻结配置和官方图像标签均未作为本次输出覆盖。没有推理官方隐藏测试集。", ""]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    write_json(recovered/"report_summary.json", {"verdict": verified["verdict"], "candidate": a, "n3": b, "report": str(output)})
    return {"report": str(output), "verdict": verified["verdict"]}


if __name__ == "__main__":
    import argparse, json, sys
    if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--recovered", type=Path, required=True); p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(); print(json.dumps(report(a.recovered, a.output), ensure_ascii=False, indent=2))
