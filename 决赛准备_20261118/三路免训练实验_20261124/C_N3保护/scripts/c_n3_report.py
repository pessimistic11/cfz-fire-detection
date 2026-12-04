"""C / N3 protection: render the R1 report from the frozen evaluation artefacts."""
import hashlib
import json
from pathlib import Path

BASE = Path("F:/AI/决赛准备_20261118")
ROOT = BASE / "三路免训练实验_20261124/C_N3保护"
OUT = ROOT / "out"
SCHEMES = ("visual", "hsv", "light", "n3")
NAMES = {"visual": "纯 0.55", "hsv": "最高版", "light": "只查光源", "n3": "N3 保护"}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def main():
    evaluation = json.load(open(OUT / "C_N3评估_20261124.json", encoding="utf-8"))
    frozen = json.load(open(OUT / "C_N3规则冻结_20261124.json", encoding="utf-8"))
    protect = json.load(open(OUT / "C_N3保护回执_20261124.json", encoding="utf-8"))
    extraction = json.load(open(OUT / "C_N3提框回执_run01.json", encoding="utf-8"))
    smoke = json.load(open(OUT / "smoke/C_N3_R0冒烟回执_20261124.json", encoding="utf-8"))
    rows = {row["image_id"]: row for row in
            read_jsonl(OUT / "C_N3保护配对_20261124.jsonl")}
    labels = {}
    for group, path in (
            ("historical_D", BASE / "光源定位复判实施_20261124/C/historical_D/private_labels/labels.jsonl"),
            ("independent_49", BASE / "光源定位复判实施_20261124/C/independent_01/private_labels/labels.jsonl")):
        for row in read_jsonl(path):
            labels[row["image_id"]] = row

    boxes_rows = read_jsonl(OUT / "C_N3三种子火焰框_20261124.jsonl")
    seed_counts = []
    for seed in (20260721, 20260722, 20260723):
        count = 0
        for row in boxes_rows:
            for entry in row["seeds"]:
                if entry["seed"] == seed and any(box["conf"] >= 0.25
                                                 for box in entry["boxes"]):
                    count += 1
                    break
        seed_counts.append(f"{seed} 有 {count} 张图出可用框")
    seed_text = "；".join(seed_counts)
    not_restored_rows = {row["image_id"]: row for row in
                         read_jsonl(OUT / "C_N3保护配对_20261124.jsonl")}
    reason_text = "、".join(
        f"{reason} {count}"
        for reason, count in sorted({
            reason: sum(1 for row in not_restored_rows.values()
                        if row["candidate_prediction"] == 0 and row["reason"] == reason)
            for reason in {row["reason"] for row in not_restored_rows.values()
                           if row["candidate_prediction"] == 0}} .items()))
    real_boxes_text = ", ".join(
        f"{item['image_id']}:{item['boxes']}" for item in smoke["checks"]["real_boxes"])
    lines = [
        "# C / N3 火焰框保护：R1 独立结果（2026-11-24）",
        "",
        "## 状态摘要",
        "",
        "**诊断结论为阳性，但不能单独构成换包依据。** 固定的「三种子两框」规则从「只查光源」的撤回面里，"
        "在历史 D 组救回 **14/14** 张被撤回的真火（其中 7 张人工确认小火），只放回 **2/7** 张灯光误报；"
        "外部 49 张里救回 **4/4** 张真小火、零新增误报。代价是历史 D 组加权 F1 只到 "
        f"**{evaluation['schemes']['historical_D']['n3']['weighted']['f1']:.6f}**，仍低于最高版的 "
        f"**{evaluation['schemes']['historical_D']['hsv']['weighted']['f1']:.6f}**；"
        "按任务书单路不得拼接，N3 保护只能作为「只查光源」分支的纠错层，不作为本轮的换包候选。",
        "",
        "## 范围与口径",
        "",
        "- 只处理 `纯 0.55=1 且 只查光源=0` 的图：历史 D 21 张、外部 49 张中的 4 张，共 25 张。"
        "其余图沿用「只查光源」冻结结果，因此 N3 路只可能出现 `0→1`。",
        "- 冻结规则：至少两个不同 seed 的火焰框各自 `conf ≥ 0.25`，两框 `IoU ≥ 0.30`，"
        "两框中心均落在主模型最高分视图的原图半开范围内；边界含等号；类别固定 0（fire）。",
        "- 前向几何：Ultralytics 8.4.78，逐图 `imgsz=640, rect=False`、FP32、"
        "关闭 matmul 与 cuDNN 两处 TF32、三 seed 串行，NMS `conf=0.001, iou=0.7, max_det=300`。"
        "该几何与历史依赖全批次尺寸的评分口径不同，本轮只做定位诊断，不做图像级阈值比较。",
        "- 输入按 EXIF 转正并显式转 BGR 传入；每图原图 SHA-256 与清单双键核对。"
        "规则、代码、权重、输入与环境锁在读取任何评估标签前冻结（见文末哈希）。",
        "- **样本声明**：历史 D 与外部 49 张都是已有样本回顾。49 张已被反复查看，"
        "灰度火样本中存在同场多机位。这些数字只作机制诊断，不能当作新的留出证据；"
        "正式换包需要 A 汇总的新独立场景组。",
        "",
        "## R0 工程校验",
        "",
        f"- 权重三份 SHA-256 与冻结协议逐位一致；类别名 `fire`；环境 "
        f"torch {extraction['environment']['torch']}、ultralytics {extraction['environment']['ultralytics']}、"
        f"opencv 4.13、CUDA {extraction['environment']['cuda_device']}。",
        f"- 4 张真实图全部出框（{real_boxes_text}）。"
        f"2 倍放大后框坐标按 2 倍还原，最大偏差 {smoke['checks']['scale_2x']['max_abs_deviation_px']:.3f} px。"
        f"PIL-RGB 与 BGR 数组输入逐框一致（{smoke['checks']['channel_rgb_vs_bgr']['pil_rgb_boxes']} 框）。"
        f"单图与正/反序目录结果一致；路径输入与数组输入一致。"
        f"坏图抛 `UnidentifiedImageError`；纯灰合成图成功返回 0 框。",
        f"- 冒烟单图耗时约 0.011 秒（首图含加载 {smoke['timings'][0]['seconds']:.2f} 秒），峰值显存 "
        f"{smoke['timings'][0]['peak_mib']} MiB。",
        "- 三个 seed 各自在同一张真实图上复核：均出真实框、类别全为 0，2 倍放大偏差 "
        "0.30～0.40 px（[逐 seed 回执](out/smoke/C_N3逐seed冒烟_20261124.json)）。",
        "- 异常记录：25 图正式运行全部 `status=ok`、无非有限值、无缺图与哈希错配；"
        "负例（坏图抛错、纯灰图成功 0 框）记录在冒烟回执内。",
        "",
        "## 提框概况",
        "",
        f"- 25 图 × 3 seed = 75 次前向，合计 {extraction['elapsed_seconds']} 秒（含三次模型加载）。",
        f"- 每 seed 的可用框（`conf ≥ 0.25`）：{seed_text}。",
        f"- 配对结果：恢复 {protect['restored_candidate_positive']}/25；未恢复原因 {reason_text}。",
        "",
        "## 四方案指标",
        "",
    ]
    for group, title in (("historical_D", "历史 D 组 284 张（人工二元，含原抽样权重）"),
                         ("independent_49", "外部 49 张（4 个数据集）")):
        lines += [f"### {title}", "",
                  "| 方案 | TP | FP | FN | TN | F1 | 加权 F1 | 确认小火命中 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for scheme in SCHEMES:
            item = evaluation["schemes"][group][scheme]
            lines.append(
                f"| {NAMES[scheme]} | {item['unweighted']['tp']:.0f} | "
                f"{item['unweighted']['fp']:.0f} | {item['unweighted']['fn']:.0f} | "
                f"{item['unweighted']['tn']:.0f} | {item['unweighted']['f1']:.6f} | "
                f"{item['weighted']['f1']:.6f} | {item['small_hits']}/{item['small_total']} |")
        lines.append("")
    d = evaluation["schemes"]["historical_D"]
    e = evaluation["schemes"]["independent_49"]
    lines += [
        "## 救回真火与放回误报",
        "",
        f"**历史 D**：恢复 {d['n3_restored']['total']} 张 = 真火 {d['n3_restored']['true_fire']}"
        f"（含人工确认小火 {d['n3_restored']['small_fire']}、小火标签不确定 1 张）"
        f" + 误报 {d['n3_restored']['false_positive']}。未恢复 {d['n3_not_restored']['total']} 张，"
        f"其中真火 {d['n3_not_restored']['true_fire']} 张，全部是灯光误报。",
        f"**外部 49**：恢复 {e['n3_restored']['total']} 张全部为真火，其中人工确认小火 "
        f"{e['n3_restored']['small_fire']} 张，无新增误报。",
        "",
        "### 历史 D 恢复逐图",
        "",
        "| 图 | 真值 | 小火 | 色度组 | 基线 p | 各 seed 最高 conf | 判定 |",
        "| --- | ---: | ---: | --- | ---: | --- | --- |",
    ]
    for case in d["n3_restored"]["cases"]:
        seeds = ", ".join(f"{int(seed) % 1000}:{value['max_conf']:.2f}"
                          for seed, value in sorted(case["per_seed"].items()))
        verdict = "真火" if case["truth"] == 1 else "误报"
        lines.append(f"| {case['image_id']} | {case['truth']} | {case['small_fire_label']} | "
                     f"{case['color_group']} | {case['p_original']:.3f} | {seeds} | {verdict} |")
    lines += ["", "### 外部恢复逐图", "",
              "| 图 | 数据集 | 真值 | 小火 | 基线 p | 各 seed 最高 conf |",
              "| --- | --- | ---: | ---: | ---: | --- |"]
    for case in e["n3_restored"]["cases"]:
        seeds = ", ".join(f"{int(seed) % 1000}:{value['max_conf']:.2f}"
                          for seed, value in sorted(case["per_seed"].items()))
        lines.append(f"| {case['image_id']} | {case['dataset']} | {case['truth']} | "
                     f"{case['small_fire_label']} | {case['p_original']:.3f} | {seeds} |")
    not_restored = [row for row in rows.values() if row["candidate_prediction"] == 0]
    lines += ["", "### 未恢复的 5 张（全部为灯光误报）", "",
              "| 图 | 原因 | 各 seed 最高 conf | 未恢复依据 |",
              "| --- | --- | --- | --- |"]
    for row in not_restored:
        seeds = ", ".join(f"{int(seed) % 1000}:{value['max_conf']:.2f}"
                          for seed, value in sorted(row["per_seed"].items()))
        if row["reason"] == "n3_centres_outside_view":
            basis = f"跨 seed 最高 IoU {row['pair_detail']['max_iou_any_pair']:.2f}，但框中心不在最高分视图内"
        else:
            basis = "没有 seed 达到 conf ≥ 0.25"
        lines.append(f"| {row['image_id']} | {row['reason']} | {seeds} | {basis} |")
    lines += [
        "",
        "## 按来源拆分",
        "",
        "### 历史 D 按色度组（TP/FP）",
        "",
        "| 色度组 | 图数 | 有火 | 纯 0.55 | 最高版 | 只查光源 | N3 保护 |",
        "| --- | ---: | ---: | --- | --- | --- | --- |",
    ]
    for name, record in d["breakdown"].items():
        cells = " | ".join(f"{record[scheme]['tp']}/{record[scheme]['fp']}"
                           for scheme in SCHEMES)
        lines.append(f"| {name} | {record['visual']['n']} | {record['visual']['fires']} | "
                     f"{cells} |")
    lines += ["", "### 外部 49 按数据集（TP/FP）", "",
              "| 数据集 | 图数 | 有火 | 纯 0.55 | 最高版 | 只查光源 | N3 保护 |",
              "| --- | ---: | ---: | --- | --- | --- | --- |"]
    for name, record in e["breakdown"].items():
        cells = " | ".join(f"{record[scheme]['tp']}/{record[scheme]['fp']}"
                           for scheme in SCHEMES)
        lines.append(f"| {name} | {record['visual']['n']} | {record['visual']['fires']} | "
                     f"{cells} |")

    ceiling_weighted = 0.618211
    lines += [
        "",
        "## 与换版门槛的关系",
        "",
        f"- 任务书给出的上限：从「只查光源」出发、只允许恢复原主模型告警时，未加权 F1 上限 "
        f"0.717241、加权 F1 上限 0.618211。本轮 N3 达到加权 "
        f"{d['n3']['weighted']['f1']:.6f}（上限的 "
        f"{100 * d['n3']['weighted']['f1'] / ceiling_weighted:.1f}%），"
        f"说明规则几乎榨干了这条分支的可恢复空间。",
        f"- 历史 D 上 N3（{d['n3']['unweighted']['f1']:.4f}/{d['n3']['weighted']['f1']:.4f}）"
        f"低于最高版（{d['hsv']['unweighted']['f1']:.4f}/{d['hsv']['weighted']['f1']:.4f}），"
        "因为最高版在近灰度组消掉了全部 22 张灯光误报，而 N3 放回了 1 张（D724）。",
        f"- 外部 49 上 N3（{e['n3']['unweighted']['f1']:.4f}）高于最高版 "
        f"（{e['hsv']['unweighted']['f1']:.4f}），确认小火命中 {e['n3']['small_hits']}/"
        f"{e['n3']['small_total']} 对 {e['hsv']['small_hits']}/{e['hsv']['small_total']}，"
        "其中 FLAME-T 5/5 全数恢复（最高版 0/5），是真实红外/黑白小火的正向实测。",
        "- 但外部 49 已被反复查看且存在同场多机位，按任务书只算已有样本回顾；"
        "**不能据此判定换包**。要满足「按来源隔离的验证上比最高版更高 F1 + 真实黑白小火实测」，"
        "需要 A 汇总的新独立组按同一冻结规则复跑。",
        "- 单路拼接被明确禁止：N3 保护与最高版互补（前者救低色度小火，后者清近灰度灯光），"
        "组合需赛后另立协议。",
        "",
        "## 局限与风险",
        "",
        "- **饱和灯与饱和火焰同形**：D724 的过曝路灯被三个 seed 中的两个以 0.85/0.82 框出、"
        "IoU 0.94，规则无法区分；这是本路最实质的代价。",
        "- **近灰度组**：N3 在该组没有真火可救（1 张有火图基线已判 0），却放回 1 张误报，"
        "该组应由最高版负责。",
        "- **前向几何差异**：本轮用 `rect=False` 逐图前向，与历史 `rect=true` 全批次同尺寸口径不同，"
        "因此绝对值不能与历史 N3 图像级分数直接对比；本轮只用框的定位证据。",
        "- **同场重复未聚类**：本轮没有对 21 张做近重复或同场聚类，救回计数按图计，"
        "不等于独立事件数；任务书亦提醒历史样本中存在同场多帧。",
        "",
        "## 产物与哈希",
        "",
        "| 产物 | 说明 |",
        "| --- | --- |",
        "| [C_N3三种子火焰框_20261124.jsonl](out/C_N3三种子火焰框_20261124.jsonl) | 25 图 × 3 seed 全部框与置信 |",
        "| [C_N3保护配对_20261124.jsonl](out/C_N3保护配对_20261124.jsonl) | 逐图基线/候选/原因/配对细节 |",
        "| [C_N3评估_20261124.json](out/C_N3评估_20261124.json) | 四方案指标、来源拆分、基线校验 |",
        "| [C_N3规则冻结_20261124.json](out/C_N3规则冻结_20261124.json) | 规则、代码、权重、输入、环境锁哈希 |",
        "| [C_N3_R0冒烟回执_20261124.json](out/smoke/C_N3_R0冒烟回执_20261124.json) | 冒烟七项检查 |",
        "| [overlays/](overlays/) | 25 张保护叠图 + 4 张冒烟叠图 |",
        "| [logs/C_N3环境锁_20261124.txt](logs/C_N3环境锁_20261124.txt) | 完整 pip freeze |",
        "",
        "关键哈希：" + "；".join(f"`{name}` = `{value[:16]}…`"
                              for name, value in list(frozen["hashes"].items())[:6]) + "。",
        "",
        "基线四项在评估中逐项复现（TP/FP/FN/TN 与加权 F1 与任务书完全一致），"
        "评估脚本在复现失败时会拒绝出表。",
        "",
    ]
    (ROOT / "C_N3保护报告_20261124.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("written", ROOT / "C_N3保护报告_20261124.md")


if __name__ == "__main__":
    main()
