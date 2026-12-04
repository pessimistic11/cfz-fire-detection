"""从图像级 JSONL 中构建可复现、按标签和来源族分层的 QLoRA 试训清单。"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from scripts.experiment_manifest import sha256_file


KNOWN_FAMILY_PREFIXES = (
    "20250526_firesmoke",
    "20260116_fs_sjt",
    "20260320_sjt_fs",
    "raw_fire_relabel_dp",
)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def image_names_from_dir(path: Path) -> set[str]:
    if not path.is_dir():
        raise ValueError(f"排除图像目录不存在或不是目录：{path}")
    return {
        item.name
        for item in path.iterdir()
        if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES
    }


def derive_family(record: dict) -> str:
    explicit = record.get("family") or record.get("source_family")
    if explicit:
        return str(explicit)
    stem = Path(str(record["file_name"])).stem
    for prefix in KNOWN_FAMILY_PREFIXES:
        if stem.startswith(prefix + "_"):
            return prefix
    reduced = re.sub(r"[_-]?\d+$", "", stem)
    return reduced or str(record.get("source") or "unknown")


def _validate_records(records: Iterable[dict]) -> list[dict]:
    normalized = []
    seen = set()
    for index, raw in enumerate(records, start=1):
        if "file_name" not in raw or "label" not in raw:
            raise ValueError(f"第 {index} 条记录缺少 file_name 或 label")
        file_name = str(raw["file_name"])
        if file_name in seen:
            raise ValueError(f"输入清单存在重复文件名：{file_name}")
        seen.add(file_name)
        label = int(raw["label"])
        if label not in (0, 1):
            raise ValueError(f"标签必须为 0/1：{file_name}={label}")
        record = dict(raw)
        record["file_name"] = file_name
        record["label"] = label
        record["family"] = derive_family(record)
        normalized.append(record)
    return normalized


def _allocate_family_quotas(groups: dict[str, list[dict]], target: int) -> dict[str, int]:
    """每族至少覆盖一张，再按剩余容量比例分配名额。"""
    families = sorted(groups)
    if target == 0:
        return {family: 0 for family in families}
    if target < len(families):
        ranked = sorted(families, key=lambda family: (-len(groups[family]), family))
        selected_families = set(ranked[:target])
        return {family: int(family in selected_families) for family in families}

    quotas = {family: 1 for family in families}
    remaining = target - len(families)
    capacities = {family: len(groups[family]) - 1 for family in families}
    total_capacity = sum(capacities.values())
    if remaining > total_capacity:
        raise ValueError(f"分层容量不足：还需 {remaining}，剩余容量 {total_capacity}")
    if remaining == 0:
        return quotas

    exact = {
        family: remaining * capacities[family] / total_capacity
        for family in families
    }
    for family in families:
        quotas[family] += int(exact[family])
    leftover = target - sum(quotas.values())
    ranked_remainders = sorted(
        families,
        key=lambda family: (-(exact[family] - int(exact[family])), family),
    )
    for family in ranked_remainders:
        if leftover == 0:
            break
        if quotas[family] < len(groups[family]):
            quotas[family] += 1
            leftover -= 1
    if leftover:
        raise RuntimeError(f"分层配额分配失败，仍缺 {leftover} 个名额")
    return quotas


def select_stratified_pilot(
    records: Iterable[dict],
    *,
    positive_count: int,
    negative_count: int,
    seed: int,
    excluded_files: set[str] | None = None,
) -> tuple[list[dict], dict]:
    """在每个标签内部按 family 覆盖并按规模比例取样。"""
    if positive_count < 0 or negative_count < 0:
        raise ValueError("正负样本数量不能为负数")
    excluded_files = excluded_files or set()
    normalized = _validate_records(records)
    eligible = [r for r in normalized if r["file_name"] not in excluded_files]
    rng = random.Random(seed)
    selected: list[dict] = []

    for label, target in ((1, positive_count), (0, negative_count)):
        groups: dict[str, list[dict]] = defaultdict(list)
        for record in eligible:
            if record["label"] == label:
                groups[record["family"]].append(record)
        available = sum(len(group) for group in groups.values())
        if available < target:
            raise ValueError(
                f"标签 {label} 可用样本不足：需要 {target}，实际 {available}"
            )
        for group in groups.values():
            rng.shuffle(group)
        quotas = _allocate_family_quotas(groups, target)
        selected.extend(
            record
            for family in sorted(groups)
            for record in groups[family][:quotas[family]]
        )

    rng.shuffle(selected)
    input_counts = Counter(str(r["label"]) for r in normalized)
    selected_counts = Counter(str(r["label"]) for r in selected)
    selected_family_counts = Counter(
        f"label={r['label']}|family={r['family']}" for r in selected
    )
    input_family_counts = Counter(
        f"label={r['label']}|family={r['family']}" for r in normalized
    )
    summary = {
        "seed": seed,
        "input_records": len(normalized),
        "excluded_records": len(normalized) - len(eligible),
        "eligible_records": len(eligible),
        "requested": {"positive": positive_count, "negative": negative_count},
        "input_by_label": dict(sorted(input_counts.items())),
        "input_by_label_family": dict(sorted(input_family_counts.items())),
        "selected_by_label": dict(sorted(selected_counts.items())),
        "selected_by_label_family": dict(sorted(selected_family_counts.items())),
    }
    return selected, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--summary-out", required=True, type=Path)
    parser.add_argument("--positive-count", type=int, default=50)
    parser.add_argument("--negative-count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260715)
    parser.add_argument("--exclude-manifest", action="append", type=Path, default=[])
    parser.add_argument(
        "--exclude-images-dir",
        action="append",
        type=Path,
        default=[],
        help="排除目录内的图像文件名，可用于隔离官方验证 split",
    )
    parser.add_argument("--images-dir", type=Path)
    args = parser.parse_args()

    excluded_files = set()
    for path in args.exclude_manifest:
        excluded_files.update(r["file_name"] for r in load_jsonl(path))
    for path in args.exclude_images_dir:
        excluded_files.update(image_names_from_dir(path))

    selected, summary = select_stratified_pilot(
        load_jsonl(args.input),
        positive_count=args.positive_count,
        negative_count=args.negative_count,
        seed=args.seed,
        excluded_files=excluded_files,
    )
    if args.images_dir:
        missing = [
            record["file_name"]
            for record in selected
            if not (args.images_dir / record["file_name"]).is_file()
        ]
        if missing:
            preview = ", ".join(missing[:5])
            raise FileNotFoundError(f"试训图片缺失 {len(missing)} 张：{preview}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as handle:
        for record in selected:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary.update({
        "input_path": str(args.input.resolve()),
        "input_sha256": sha256_file(args.input),
        "output_path": str(args.output.resolve()),
        "output_sha256": sha256_file(args.output),
        "exclusion_manifests": [str(path.resolve()) for path in args.exclude_manifest],
        "exclusion_image_dirs": [str(path.resolve()) for path in args.exclude_images_dir],
        "images_dir_checked": str(args.images_dir.resolve()) if args.images_dir else None,
    })
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
