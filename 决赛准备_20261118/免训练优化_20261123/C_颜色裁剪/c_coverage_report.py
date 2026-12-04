"""Coverage report: do the frozen warm-colour crops see annotated small fires?

Reads the per-image candidate geometry and the official COCO boxes; writes the
`C_小火裁剪覆盖_20261123.md` table and a JSON summary.  No model scores are used.
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from c_geometry_audit import coverage, median

C_DIR = Path("F:/AI/决赛准备_20261118/免训练优化_20261123/C_颜色裁剪")
OFFICIAL = Path("F:/AI/比赛项目归档_20261017/01_最终模型与复现_20261017/data/official1100")
SMALL = 0.0025
TARGET = 0.80


def load():
    rows = [json.loads(line) for line in open(
        C_DIR / "C_候选裁剪_官方1100_20261123.jsonl", encoding="utf-8")]
    if len(rows) != 1100:
        raise SystemExit(f"candidate geometry incomplete: {len(rows)}/1100")
    coco = json.load(open(OFFICIAL / "train_coco.json", encoding="utf-8"))
    image_by_name = {record["file_name"]: record for record in coco["images"]}
    boxes_by_id = defaultdict(list)
    for annotation in coco["annotations"]:
        boxes_by_id[annotation["image_id"]].append(annotation["bbox"])
    folds = {record["file_name"]: record for record in
             csv.DictReader(open(OFFICIAL / "official1100_grouped_folds.csv",
                                 encoding="utf-8"))}
    return rows, image_by_name, boxes_by_id, folds


def buckets(values):
    edges = [0.0, 1e-9, 0.2, 0.4, 0.6, 0.8, 1.0000001]
    names = ["0", "(0,0.2]", "(0.2,0.4]", "(0.4,0.6]", "(0.6,0.8]", "(0.8,1]"]
    counts = Counter()
    for value in values:
        for index in range(len(edges) - 1):
            low, high = edges[index], edges[index + 1]
            if index == 0:
                if value == 0.0:
                    counts[names[0]] += 1
                    break
            elif low < value <= high:
                counts[names[index]] += 1
                break
    return {name: counts.get(name, 0) for name in names}


def main():
    rows, image_by_name, boxes_by_id, folds = load()
    small_images = []
    for row in rows:
        coco_image = image_by_name[row["file_name"]]
        boxes = boxes_by_id.get(coco_image["id"], [])
        area = row["width"] * row["height"]
        entry = {
            "file_name": row["file_name"],
            "source": row["source_family"],
            "label": row["label"],
            "candidate_count": row["candidate_count"],
            "width": row["width"],
            "height": row["height"],
        }
        if boxes:
            fractions = [(box[2] * box[3]) / area for box in boxes]
            largest = max(range(len(boxes)), key=lambda index: fractions[index])
            box = boxes[largest]
            entry["max_box_area_fraction"] = fractions[largest]
            entry["coverage_top1"] = coverage(box, row["candidates"], 1)
            entry["coverage_top2"] = coverage(box, row["candidates"], 2)
            entry["small"] = fractions[largest] < SMALL
        else:
            entry["small"] = False
        entry["side_over_short"] = ([crop["side_over_short"]
                                     for crop in row["candidates"]])
        entry["pixels_per_model_pixel"] = ([crop["original_pixels_per_model_pixel"]
                                            for crop in row["candidates"]])
        small_images.append(entry)

    small = [entry for entry in small_images if entry["small"]]
    by_source = {}
    for source in sorted({entry["source"] for entry in small}):
        group = [entry for entry in small if entry["source"] == source]
        by_source[source] = {
            "images": len(group),
            "top1_ge80": sum(1 for entry in group
                             if entry["coverage_top1"] >= TARGET),
            "top2_ge80": sum(1 for entry in group
                             if entry["coverage_top2"] >= TARGET),
            "no_candidate": sum(1 for entry in group if entry["candidate_count"] == 0),
            "median_top1": median([entry["coverage_top1"] for entry in group]),
            "median_top2": median([entry["coverage_top2"] for entry in group]),
        }
    overall = {
        "small_images": len(small),
        "top1_ge80": sum(1 for entry in small if entry["coverage_top1"] >= TARGET),
        "top2_ge80": sum(1 for entry in small if entry["coverage_top2"] >= TARGET),
        "median_top1": median([entry["coverage_top1"] for entry in small]),
        "median_top2": median([entry["coverage_top2"] for entry in small]),
        "no_candidate": sum(1 for entry in small if entry["candidate_count"] == 0),
        "coverage_top1_buckets": buckets([entry["coverage_top1"] for entry in small]),
        "coverage_top2_buckets": buckets([entry["coverage_top2"] for entry in small]),
    }
    no_fire = [entry for entry in small_images if entry["label"] == 0]
    fire = [entry for entry in small_images if entry["label"] == 1]
    candidate_stats = {
        "no_fire_images": len(no_fire),
        "no_fire_with_candidates": sum(1 for entry in no_fire
                                       if entry["candidate_count"] > 0),
        "no_fire_two_candidates": sum(1 for entry in no_fire
                                      if entry["candidate_count"] == 2),
        "fire_images": len(fire),
        "fire_with_candidates": sum(1 for entry in fire
                                    if entry["candidate_count"] > 0),
        "all_candidate_histogram": dict(sorted(Counter(
            entry["candidate_count"] for entry in small_images).items())),
    }
    sides = [value for entry in small_images for value in entry["side_over_short"]]
    ratios = [value for entry in small_images for value in entry["pixels_per_model_pixel"]]
    downscale = {
        "crops": len(sides),
        "median_side_over_short": median(sides),
        "median_pixels_per_model_pixel": median(ratios),
        "upscaled_fraction": sum(1 for value in ratios if value < 1.0) / len(ratios),
    }
    summary = {
        "small_fire_threshold_area_fraction": SMALL,
        "coverage_target": TARGET,
        "coverage_unit": "image; the annotated box used is the largest on that image",
        "overall": overall,
        "by_source": by_source,
        "candidates": candidate_stats,
        "downscale": downscale,
        "exif_note": "one official image (20250526_firesmoke_00845.jpg) has EXIF "
                     "orientation 8; COCO width/height match the exif-transposed "
                     "frame, so crop and box coordinates share one frame",
    }
    (C_DIR / "C_小火裁剪覆盖_20261123.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    def percent(numerator, denominator):
        return f"{100 * numerator / denominator:.1f}%" if denominator else "n/a"

    lines = [
        "# C 小火裁剪几何覆盖（官方 1,100 训练图，仅几何，未用模型分数）",
        "",
        "冻结几何 `C_H2_geometry_20261123`，模块 SHA-256 "
        "`e47289e4b02ab50e3140e0652ca717ea115822c9848bb08ae4a418aa26cc5d99`。"
        "常量在看本轮覆盖与模型结果前写死，本表只做诊断。",
        "",
        f"小火定义：该图最大 COCO 火框面积占原图 < {SMALL:.4%}；覆盖判据：前 1 或前 2 个裁剪"
        f"覆盖该框面积 ≥ {TARGET:.0%}。按图统计，每图取最大框。",
        "",
        "## 小火覆盖（按来源）",
        "",
        "| 来源 | 小火图 | 前1框≥80% | 前2框≥80% | 无候选 | 中位覆盖前1 | 中位覆盖前2 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for source, record in by_source.items():
        lines.append(
            f"| {source} | {record['images']} | {record['top1_ge80']} "
            f"({percent(record['top1_ge80'], record['images'])}) | "
            f"{record['top2_ge80']} ({percent(record['top2_ge80'], record['images'])}) | "
            f"{record['no_candidate']} | {record['median_top1']:.3f} | "
            f"{record['median_top2']:.3f} |")
    lines.append(
        f"| **合计** | {overall['small_images']} | {overall['top1_ge80']} "
        f"({percent(overall['top1_ge80'], overall['small_images'])}) | "
        f"{overall['top2_ge80']} ({percent(overall['top2_ge80'], overall['small_images'])}) | "
        f"{overall['no_candidate']} | {overall['median_top1']:.3f} | "
        f"{overall['median_top2']:.3f} |")
    lines += [
        "",
        "覆盖分布（小火图，前 1 框）：" + "，".join(
            f"{name} {count}" for name, count in
            overall["coverage_top1_buckets"].items()),
        "",
        "覆盖分布（小火图，前 2 框并集）：" + "，".join(
            f"{name} {count}" for name, count in
            overall["coverage_top2_buckets"].items()),
        "",
        "## 候选出现率与缩小倍率",
        "",
        f"- 官方无火图 {candidate_stats['no_fire_images']} 张，有候选 "
        f"{candidate_stats['no_fire_with_candidates']} 张"
        f"（{percent(candidate_stats['no_fire_with_candidates'], candidate_stats['no_fire_images'])}），"
        f"其中两候选 {candidate_stats['no_fire_two_candidates']} 张。",
        f"- 官方有火图 {candidate_stats['fire_images']} 张，有候选 "
        f"{candidate_stats['fire_with_candidates']} 张"
        f"（{percent(candidate_stats['fire_with_candidates'], candidate_stats['fire_images'])}）。",
        f"- 每图候选数分布：{candidate_stats['all_candidate_histogram']}。",
        f"- 裁剪共 {downscale['crops']} 个，中位边长/原图短边 "
        f"{downscale['median_side_over_short']:.3f}，中位「原图像素/模型像素」"
        f"{downscale['median_pixels_per_model_pixel']:.3f}；"
        f"{100 * downscale['upscaled_fraction']:.1f}% 的裁剪是上采样到 384。",
        "",
        "## 判读",
        "",
    ]
    verdict = []
    if overall["top1_ge80"] == 0:
        verdict.append("前 1 框没有覆盖到任何小火框的 80% 面积：几何方向对小火无效，"
                       "建议停在几何诊断，不进入模型复判。")
    elif overall["top2_ge80"] / max(1, overall["small_images"]) < 0.05:
        verdict.append("前 2 框覆盖 80% 的小火图不足 5%：几何收益面很窄，"
                       "建议只在确有救回证据时继续。")
    else:
        verdict.append(f"前 1/前 2 框分别覆盖 {overall['top1_ge80']}/"
                       f"{overall['top2_ge80']} 张小火图的至少 80% 标注面积"
                       f"（{percent(overall['top1_ge80'], overall['small_images'])} / "
                       f"{percent(overall['top2_ge80'], overall['small_images'])}），"
                       "中位覆盖为 0，收益面偏窄；是否换版必须由 D 组配对复判决定，"
                       "不能仅凭几何进入正式包。")
    sources_covered = [source for source, record in by_source.items()
                       if record["top1_ge80"] + record["top2_ge80"] > 0]
    if len(sources_covered) <= 1 and overall["top1_ge80"] + overall["top2_ge80"] > 0:
        verdict.append(f"覆盖只出现在 {sources_covered} 一个来源，按任务书应视为证据不足。")
    lines += verdict
    diag_path = C_DIR / "C_小火暖色诊断_官方1100_20261123.json"
    if diag_path.exists():
        diag = json.load(open(diag_path, encoding="utf-8"))["summary"]
        lines += [
            "",
            "## 未覆盖原因拆解（同一 418 张小火图，最大框）",
            "",
            "| 来源 | 小火图 | 框内有暖色 | 裁剪已覆盖(≥80%) | 框内有暖色但裁剪未覆盖 | 框内无暖色 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for source, record in diag["by_source"].items():
            lines.append(
                f"| {source} | {record['total']} | "
                f"{record.get('captured', 0) + record.get('crop_missed', 0)} "
                f"({100 * record['warm_in_box_rate']:.1f}%) | "
                f"{record.get('captured', 0)} ({100 * record['captured_rate']:.1f}%) | "
                f"{record.get('crop_missed', 0)} | {record.get('warm_absent', 0)} |")
        totals = diag["totals"]
        lines.append(
            f"| **合计** | {totals['total']} | "
            f"{totals['captured'] + totals['crop_missed']} "
            f"({100 * (totals['captured'] + totals['crop_missed']) / totals['total']:.1f}%) | "
            f"{totals['captured']} "
            f"({100 * totals['captured'] / totals['total']:.1f}%) | "
            f"{totals['crop_missed']} | {totals['warm_absent']} |")
        lines += [
            "",
            "拆解说明：封存规则先按连通区像素数取前两个区域，较大的暖色块（灯光、皮肤、"
            "砖墙、天空）常常挤掉火焰所在的小区域，因此多数失败属于「框内有暖色、裁剪却"
            "覆盖不到」，而不是暖色检测不到。几何常数本轮封存后不再改动，该限制随候选一同"
            "披露；是否值得换版只能由模型复判的 D 组配对结果决定。",
        ]
    lines += [
        "",
        "人工/模型分数的漏检子集覆盖需要折分数，A 尚未恢复 `role_scores`，"
        "该项待 A 交付后补算；本表不使用任何模型分数。",
    ]
    freeze_path = C_DIR / "C_H2_冻结配置_20261123.json"
    if freeze_path.exists():
        freeze = json.load(open(freeze_path, encoding="utf-8"))
        lines.append("")
        if freeze.get("d_group_improved_over_h0"):
            lines.append("模型复判：D 组人工主指标已优于 H0，配置已冻结，"
                         "等待技术 D 的留出评价。")
        else:
            lines.append("模型复判：D 组全部 κ 的人工加权 F1 低于 H0，本路线不入围，"
                         "几何覆盖只作赛后参考，见 `C_复判对照_20261123.md`。")
    (C_DIR / "C_小火裁剪覆盖_20261123.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
