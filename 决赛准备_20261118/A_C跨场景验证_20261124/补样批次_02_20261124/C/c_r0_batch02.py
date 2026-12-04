"""补样批次 02 的 R0 入口。调用已验收的 C 路光源复判并生成触发报告。"""
import argparse
import csv
from pathlib import Path
import subprocess
import sys

LEGACY = Path(__file__).resolve().parents[2] / "C"
sys.path.insert(0, str(LEGACY))
from c_cross_scene import (  # noqa: E402
    bound_stage, load_labels, load_light, pass_receipt, pinned, protectable,
    read_json, signature, verified,
)
from c_stage_adapter import normalize_manifest, normalize_labels  # noqa: E402


def markdown_link(label, path):
    return f"[{label}](<{Path(path).resolve().as_posix()}>)"


def report_table(coverage):
    lines = [
        "| 实际入口 | 确认真火 / 火事件 | 确认小火 / 火事件 | 灯光误报 / 来源机位 | 火灯同框 / 火事件 | 不确定图 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, key in (("A 可复判", "A_eligible"), ("C 可保护", "C_withdrawn")):
        row = coverage[key]

        def cell(category, source):
            item = row[category]
            return f"{item['images']} / {item[source]}"

        cells = [cell("fire", "fire_event_count"), cell("small_fire", "fire_event_count"),
                 cell("light_false_alarm", "source_camera_count"),
                 cell("fire_with_light", "fire_event_count"), str(row["uncertain"]["images"])]
        lines.append(f"| {name}（{row['all']['images']} 张） | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(folder, args, light_receipt, coverage, bindings):
    c = coverage["C_withdrawn"]
    fire = c["fire"]["images"]
    lamps = c["light_false_alarm"]["images"]
    small = c["small_fire"]["images"]
    gaps = []
    if not fire:
        gaps.append("C 缺实际被撤回的真火")
    elif not coverage["C_fire_events_ge_2"]:
        gaps.append("C 实际误撤真火仅覆盖一个事件，需核对其与已用烧除的关系并补独立事件")
    if not lamps:
        gaps.append("C 缺实际被撤回的灯光误报")
    elif not coverage["C_light_sources_or_cameras_ge_2"]:
        gaps.append("C 实际撤回的灯光误报仅来自一个来源或机位")
    if not c["fire_with_light"]["images"]:
        gaps.append("C 入口缺火灯同框")
    rates = " · ".join(f"{name}（分母 {count}）{'待 R1' if count else '不适用'}"
                       for name, count in (("真火恢复率", fire), ("小火恢复率", small), ("灯光放回率", lamps)))
    def sources(category, key):
        return "、".join(" / ".join(value) if isinstance(value, list) else value
                         for value in c[category][key]) or "无"

    links = " · ".join(markdown_link(title, bindings[key]["path"]) for title, key in (
        ("样本锁", "manifest"), ("标签锁", "labels"), ("来源及抽样回执", "sampling"),
        ("去重回执", "dedup"), ("A 公共视觉缓存", "visual")))
    pins = "\n".join(f"- {name} SHA-256 `{item['sha256']}`" for name, item in bindings.items()
                     if name != "task")
    title = {"challenge": "定向诊断", "natural": "自然来源"}[args.cohort]
    text = f"""# 补样批次 02 · R0 触发覆盖

2026 年 11 月 24 日，北京时间。{title}组冻结 {args.members} 张。纯 0.55 原告警 {light_receipt['detector_images']} 张，固定光源规则实际撤回 {c['all']['images']} 张。R0 待复核。

{report_table(coverage)}

C 错撤真火 {fire} 张，来自 {c["fire"]["fire_event_count"]} 个火事件、{c["fire"]["source_camera_count"]} 个来源机位。正确撤回灯光误报 {lamps} 张，来自 {c["light_false_alarm"]["source_camera_count"]} 个来源机位。另有 {c["uncertain"]["images"]} 张判为不确定的画面被撤回。

- C 真火事件 · {sources('fire', 'fire_event_ids')}
- C 确认小火事件 · {sources('small_fire', 'fire_event_ids')}
- C 灯光误报来源 / 机位 · {sources('light_false_alarm', 'source_cameras')}
- C 火灯同框事件 · {sources('fire_with_light', 'fire_event_ids')}

{rates}。

覆盖缺口：{"；".join(gaps) if gaps else "本批达到两类的独立来源数目标，仍需复核事件身份与标签"}。

{links}

{pins}

[逐图原分、低色度与撤回](逐图触发.tsv) · [实际撤回清单](C_实际撤回.jsonl) · [覆盖统计](coverage/coverage.json) · [光源框](light/light_boxes.jsonl) · [光源回执](light/receipt.json) · [总回执](receipt.json)

审核通过后使用同一光源与覆盖回执运行冻结 N3。模型输入继续沿用本批 A 公共视觉缓存和图像 SHA。
"""
    (folder / "R0_触发覆盖_20261124.md").write_text(text, encoding="utf-8", newline="\n")


def run(args):
    from c_cross_scene import rows, write_rows

    out = args.out.resolve()
    if not out.is_relative_to(Path(__file__).resolve().parent):
        raise ValueError("R0 输出须在批次 02 的 C 目录内")
    bindings = {name: pinned(getattr(args, name), getattr(args, f"{name}_sha256"))
                for name in ("manifest", "labels", "visual", "dedup", "sampling")}
    bindings["task"] = signature(LEGACY.parents[1] / "A压高光与C保护跨场景验证任务书_20261124.md")
    out.mkdir(parents=True, exist_ok=False)
    manifest = out / "manifest_blind_20261124.jsonl"
    write_rows(manifest, map(normalize_manifest, rows(args.manifest)))
    base = [sys.executable, "-B", "-X", "utf8", str(LEGACY / "c_cross_scene.py")]
    light_dir = out / "light"
    subprocess.run([*base, "light", "--out", str(light_dir), "--image-root", str(args.image_root),
                    "--manifest", str(manifest), "--manifest-sha256", signature(manifest)["sha256"],
                    "--members", str(args.members), "--visual", str(args.visual),
                    "--visual-sha256", args.visual_sha256], check=True)

    labels_path = out / "labels_20261124.jsonl"
    write_rows(labels_path, map(normalize_labels, rows(args.labels)))
    labels_digest = signature(labels_path)["sha256"]
    coverage_dir = out / "coverage"
    subprocess.run([*base, "coverage", "--out", str(coverage_dir), "--light", str(light_dir),
                    "--labels", str(labels_path), "--labels-sha256", labels_digest], check=True)

    light_receipt, data = load_light(light_dir)
    bound_stage(coverage_dir, "coverage")
    _, labels = load_labels(labels_path, labels_digest, data)
    trigger_fields = ("image_id", "image_sha256", "capture_component", "source", "camera_id", "event_id",
                      "imaging_type", "p_original", "gray_fraction", "pure_055", "light", "light_status",
                      "light_reasons", "A_eligible", "C_withdrawn", "fire_label", "small_fire_label",
                      "fire_with_light", "light_attribution")
    entries = []
    for image_id, row in data.items():
        item = {**row, **labels[image_id],
                "A_eligible": int(row["p_original"] >= 0.90 and row["gray_fraction"] >= 0.98),
                "C_withdrawn": int(protectable(row))}
        entries.append({field: item[field] for field in trigger_fields})
    with (out / "逐图触发.tsv").open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=trigger_fields, delimiter="\t")
        writer.writeheader()
        for item in entries:
            writer.writerow({**item, "light_reasons": " | ".join(item["light_reasons"])})
    write_rows(out / "C_实际撤回.jsonl", (item for item in entries if item["C_withdrawn"]))

    coverage = read_json(coverage_dir / "coverage.json")
    write_report(out, args, light_receipt, coverage, bindings)
    for record in bindings.values():
        verified(record)
    pass_receipt(out, "batch02_r0", cohort=args.cohort, members=len(data), clearance="pending_review",
                 inputs=bindings, light_receipt=signature(light_dir / "receipt.json"),
                 coverage_receipt=signature(coverage_dir / "receipt.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "labels", "visual", "dedup", "sampling"):
        parser.add_argument(f"--{name}", required=True, type=Path)
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--image-root", required=True, type=Path)
    parser.add_argument("--members", required=True, type=int)
    parser.add_argument("--cohort", required=True, choices=("challenge", "natural"))
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
