"""将通过审核和泄漏门禁的候选构建为 blind_val_v2。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from scripts.validation_sets import (
    DEFAULT_VALIDATION_SETS_PATH,
    resolve_blind_val_v2_paths,
)


POSITIVE_CATEGORIES = {
    "small_far_fire", "low_light_fire", "occluded_fire", "smoke_with_flame", "clear_flame"
}
NEGATIVE_CATEGORIES = {
    "smoke_no_flame", "clear_background", "sunset_glare", "strong_lamp",
    "neon_light", "reflection", "welding", "steam", "warm_object",
}

# 公开/私有产物分类（必须与 lockbox_custodian_protocol.md §1.3/§3.5 一致）
PUBLIC_OUTPUT_FILES = (
    "metadata/manifest_public.csv",
    "metadata/manifest_dev.csv",
    "metadata/labels_image_dev.json",
    "metadata/build_report.json",
)
PRIVATE_OUTPUT_FILES = (
    "manifest_lockbox_private.csv",
    "labels_image_lockbox_private.json",
    "split_plan_private.csv",
    "build_report_private.json",
)


def _truthy(value) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "t"}


def _falsey(value) -> bool:
    return str(value).strip().lower() in {"0", "false", "no", "n", "f"}


def _is_within(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _resolve_real(path: Path) -> Path:
    """规范化并解析符号链接，返回真实磁盘路径。"""
    return Path(os.path.realpath(path))


def _is_symlink_escape(passed: Path, resolved: Path) -> bool:
    """若 passed 解析后跳到其他位置则视为符号链接逃逸。

    Windows 上 `os.path.realpath` 不解析软链（NTFS 软链由 `os.path.islink` 探测），
    但 `passed.resolve()` 仍会展开；只要两者字面不等即视为逃逸。
    """
    if os.path.islink(str(passed)):
        return True
    return Path(passed) != resolved


def _assert_no_symlink_escape(label: str, path: Path) -> None:
    """R3: 拒绝 root 自身是符号链接，也拒绝任何已存在父组件是符号链接。

    必须保留用户传入的原始路径做检查，**不能**先 `.resolve()` 后再比对 — 一旦
    `.resolve()` 完成，原始符号链接信息已被消费，无法识别是否原本是软链。

    仅对已存在的父组件做检查；不存在的最终目录视为合法（构建期会创建）。
    """
    p = Path(path)
    if os.path.islink(str(p)):
        raise ValueError(
            f"{label}={p.as_posix()} 本身为符号链接，违反 lockbox 拓扑约束。"
        )
    cur = p
    while True:
        if cur.exists():
            if os.path.islink(str(cur)):
                raise ValueError(
                    f"{label}={p.as_posix()} 路径中父组件 {cur.as_posix()} 为符号链接，"
                    "违反 lockbox 拓扑约束。"
                )
            break
        parent = cur.parent
        if parent == cur:
            break
        cur = parent


def _relative_to_repo(path: Path) -> str:
    """R4: 用稳定的项目内相对路径作为公开哈希键；不可回退到绝对本机路径。

    若路径不在 output/custodian 根下，回退到稳定的 posix 形式（不带盘符前缀）。
    """
    for root in (Path.cwd(),):
        try:
            rel = path.relative_to(root)
            return rel.as_posix()
        except ValueError:
            continue
    return path.as_posix()


def validate_lockbox_source_invariants(rows: list[dict]) -> set[str]:
    rows_by_source: defaultdict[str, list[dict]] = defaultdict(list)
    for row in rows:
        rows_by_source[row["source_id"]].append(row)

    lockbox_sources = set()
    for source_id, source_rows in rows_by_source.items():
        reserved_values = {row.get("reserved_split", "") for row in source_rows}
        if "lockbox" not in reserved_values:
            continue
        if reserved_values != {"lockbox"}:
            raise ValueError(
                f"source_id={source_id!r} 预留为 lockbox 时，所有候选都必须预留为 lockbox。"
            )
        for row in source_rows:
            if not _truthy(row.get("lockbox_unranked")):
                raise ValueError(f"lockbox 来源 {source_id!r} 必须 lockbox_unranked=true。")
            if not _falsey(row.get("synthetic_aug")):
                raise ValueError(f"lockbox 来源 {source_id!r} 必须 synthetic_aug=false。")
            if not _truthy(row.get("no_model_probing")):
                raise ValueError(f"lockbox 来源 {source_id!r} 必须 no_model_probing=true。")
        lockbox_sources.add(source_id)
    return lockbox_sources


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def read_eligible_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    accepted = []
    for index, row in enumerate(rows, start=2):
        if row.get("review_status", "").strip() != "accepted":
            continue
        if row.get("leakage_status", "").strip() != "eligible":
            continue
        label = row.get("label", "").strip()
        category = row.get("category", "").strip()
        if label not in {"0", "1"}:
            raise ValueError(f"第 {index} 行 label 必须为 0 或 1。")
        if label == "1" and category not in POSITIVE_CATEGORIES:
            raise ValueError(f"第 {index} 行正标签与类别 {category!r} 冲突。")
        if label == "0" and category not in NEGATIVE_CATEGORIES:
            raise ValueError(f"第 {index} 行负标签与类别 {category!r} 冲突。")
        if not row.get("source_id", "").strip() or not row.get("family", "").strip():
            raise ValueError(f"第 {index} 行缺少 source_id 或 family。")
        source_path = Path(row.get("source_path", ""))
        if not source_path.is_absolute():
            source_path = (path.parent / source_path).resolve()
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        normalized = dict(row)
        normalized["source_path"] = str(source_path)
        normalized["label"] = label
        normalized["category"] = category
        normalized["reserved_split"] = row.get("reserved_split", "").strip()
        if normalized["reserved_split"] not in {"", "dev", "lockbox"}:
            raise ValueError(f"第 {index} 行 reserved_split 值无效。")
        accepted.append(normalized)
    if not accepted:
        raise ValueError("没有同时满足 accepted 与 leakage_status=eligible 的候选。")
    return accepted


def assign_group_splits(rows: list[dict], lockbox_ratio: float = 0.4, seed: int = 20260715) -> list[dict]:
    if not 0.0 < lockbox_ratio < 1.0:
        raise ValueError("lockbox_ratio 必须位于 0 和 1 之间。")
    groups: defaultdict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["source_id"]].append(row)

    target_by_stratum = Counter()
    total_by_stratum = Counter((row["label"], row["category"]) for row in rows)
    for stratum, count in total_by_stratum.items():
        target_by_stratum[stratum] = round(count * lockbox_ratio)
    target_total = round(len(rows) * lockbox_ratio)

    assignments: dict[str, str] = {}
    lock_counts = Counter()
    lock_total = 0
    flexible = []
    for key, group in groups.items():
        reserved = {row.get("reserved_split", "") for row in group} - {""}
        if len(reserved) > 1:
            raise ValueError(f"同一 source_id 出现冲突的 reserved_split：{key}")
        if reserved:
            split = next(iter(reserved))
            assignments[key] = split
            if split == "lockbox":
                lock_total += len(group)
                lock_counts.update((row["label"], row["category"]) for row in group)
        else:
            flexible.append((key, group))

    rng = random.Random(seed)
    decorated = [(key, group, rng.random()) for key, group in flexible]
    decorated.sort(key=lambda item: (-len(item[1]), item[2], item[0]))

    def penalty(counts: Counter, total: int) -> float:
        category_error = sum(
            abs(counts[stratum] - target) for stratum, target in target_by_stratum.items()
        )
        return category_error + 0.5 * abs(total - target_total)

    for key, group, _ in decorated:
        candidate_counts = lock_counts.copy()
        candidate_counts.update((row["label"], row["category"]) for row in group)
        lock_penalty = penalty(candidate_counts, lock_total + len(group))
        dev_penalty = penalty(lock_counts, lock_total)
        if lock_penalty < dev_penalty:
            split = "lockbox"
            lock_counts = candidate_counts
            lock_total += len(group)
        else:
            split = "dev"
        assignments[key] = split

    result = []
    for row in rows:
        item = dict(row)
        item["split"] = assignments[row["source_id"]]
        result.append(item)
    if {row["split"] for row in result} != {"dev", "lockbox"}:
        raise ValueError("划分结果必须同时包含 dev 与 lockbox。")
    return result


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_dataset(
    input_path: Path,
    output_dir: Path,
    custodian_dir: Path,
    lockbox_ratio: float = 0.4,
    seed: int = 20260715,
    copy_images: bool = False,
    minimum_images: int = 320,
    minimum_sources: int = 6,
    images_dir: Path | None = None,
    images_dir_lockbox: Path | None = None,
    *,
    validation_sets_path: Path | None = None,
) -> dict:
    """构建 blind_val_v2。

    路径权威性约束（R1+R2）：
    - 必须传 ``validation_sets_path``（默认 ``configs/validation_sets.yaml``）。
    - 从 YAML 推导唯一的公开输出根（``images_by_split.dev.parent``）与唯一的保管根
      （``images_by_split.lockbox`` / ``labels_by_split.lockbox`` / ``manifests_by_split.lockbox``
      三者的直接父目录必须相同）。
    - 实际传入的 ``output_dir`` / ``custodian_dir`` / ``images_dir`` / ``images_dir_lockbox``
      必须精确等于上述推导值；任一不一致立即 ``ValueError``。
    - YAML 缺失或结构不完整时同样 ``ValueError``，且**不**创建任何目录、不写入任何文件。
    - **不**存在任何绕过绑定的参数；单元测试通过临时 YAML 完成。
    """
    yaml_path = validation_sets_path or DEFAULT_VALIDATION_SETS_PATH
    yaml_paths = resolve_blind_val_v2_paths(yaml_path)

    # --- 推导唯一的输出根（output）与保管根（custodian），并做结构完整性校验。
    derived_output_root = yaml_paths["images_dev"].parent
    derived_dev_metadata_dir = derived_output_root / "metadata"
    derived_dev_labels_path = derived_dev_metadata_dir / "labels_image_dev.json"
    derived_dev_manifest_path = derived_dev_metadata_dir / "manifest_dev.csv"

    if not yaml_paths["labels_dev"]:
        raise ValueError(
            "configs/validation_sets.yaml 的 blind_val_v2.labels_by_split.dev 缺失，"
            "无法完成权威路径绑定。"
        )
    if not yaml_paths["manifest_dev"]:
        raise ValueError(
            "configs/validation_sets.yaml 的 blind_val_v2.manifests_by_split.dev 缺失，"
            "无法完成权威路径绑定。"
        )
    if yaml_paths["labels_dev"].resolve() != derived_dev_labels_path.resolve():
        raise ValueError(
            "configs/validation_sets.yaml 的 blind_val_v2.labels_by_split.dev 必须位于 "
            f"output 根的 metadata/ 下，且文件名必须为 labels_image_dev.json；实际 "
            f"{yaml_paths['labels_dev'].as_posix()}，期望 {derived_dev_labels_path.as_posix()}。"
        )
    if yaml_paths["manifest_dev"].resolve() != derived_dev_manifest_path.resolve():
        raise ValueError(
            "configs/validation_sets.yaml 的 blind_val_v2.manifests_by_split.dev 必须位于 "
            f"output 根的 metadata/ 下，且文件名必须为 manifest_dev.csv；实际 "
            f"{yaml_paths['manifest_dev'].as_posix()}，期望 {derived_dev_manifest_path.as_posix()}。"
        )

    # --- 推导唯一的保管根：images/labels/manifests 三者的直接父目录必须一致。
    derived_lockbox_images_parent = yaml_paths["images_lockbox"].parent
    derived_lockbox_labels_parent = yaml_paths["labels_lockbox"].parent
    derived_lockbox_manifests_parent = yaml_paths["manifest_lockbox"].parent
    if not (
        derived_lockbox_images_parent.resolve()
        == derived_lockbox_labels_parent.resolve()
        == derived_lockbox_manifests_parent.resolve()
    ):
        raise ValueError(
            "configs/validation_sets.yaml 的 blind_val_v2.images_by_split.lockbox / "
            "labels_by_split.lockbox / manifests_by_split.lockbox 三者直接父目录必须相同，"
            f"实际 images={derived_lockbox_images_parent.as_posix()}，"
            f"labels={derived_lockbox_labels_parent.as_posix()}，"
            f"manifests={derived_lockbox_manifests_parent.as_posix()}。"
        )
    derived_custodian_root = derived_lockbox_images_parent.resolve()

    # --- F1 修复：保存四个原始传入路径，**先**做软链检查，**后** .resolve() 与 YAML 对比。
    # 顺序：原始路径 → 软链 escape 检查 → resolve → YAML 一致性 → 拓扑检查 → 写入。
    # 注意：图片根的 fallback (output_dir / "images" 等) 必须从原始 output/custodian 派生，
    # **不得**先 .resolve()，否则传入"指向 YAML 权威根的符号链接"会被吞掉。
    raw_output_root = Path(output_dir)
    raw_custodian_root = Path(custodian_dir)
    raw_dev_images_dir = Path(images_dir) if images_dir is not None else raw_output_root / "images"
    raw_lk_images_dir = (
        Path(images_dir_lockbox) if images_dir_lockbox is not None else raw_custodian_root / "images"
    )

    for label, path in (
        ("output_dir", raw_output_root),
        ("custodian_dir", raw_custodian_root),
        ("dev_images_dir", raw_dev_images_dir),
        ("lk_images_dir", raw_lk_images_dir),
    ):
        _assert_no_symlink_escape(label, path)

    passed_output_root = raw_output_root.resolve()
    passed_custodian_root = raw_custodian_root.resolve()
    passed_dev_images_dir = raw_dev_images_dir.resolve()
    passed_lk_images_dir = raw_lk_images_dir.resolve()

    if passed_output_root != derived_output_root.resolve():
        raise ValueError(
            "output_dir 与 YAML 推导的公开输出根不一致："
            f"实际 {passed_output_root.as_posix()}，"
            f"权威（images_by_split.dev.parent）{derived_output_root.resolve().as_posix()}。"
        )
    if passed_dev_images_dir != yaml_paths["images_dev"].resolve():
        raise ValueError(
            "dev 图片目录与 configs/validation_sets.yaml 的 blind_val_v2."
            f"images_by_split.dev 不一致：实际 {passed_dev_images_dir.as_posix()}，"
            f"权威 {yaml_paths['images_dev'].resolve().as_posix()}。"
        )
    if passed_custodian_root != derived_custodian_root:
        raise ValueError(
            "custodian_dir 与 YAML 推导的 lockbox 保管根（images/labels/manifests 共同父目录）"
            "不一致："
            f"实际 {passed_custodian_root.as_posix()}，"
            f"权威 {derived_custodian_root.as_posix()}。"
        )
    if passed_lk_images_dir != yaml_paths["images_lockbox"].resolve():
        raise ValueError(
            "lockbox 图片目录与 configs/validation_sets.yaml 的 blind_val_v2."
            f"images_by_split.lockbox 不一致：实际 {passed_lk_images_dir.as_posix()}，"
            f"权威 {yaml_paths['images_lockbox'].resolve().as_posix()}。"
        )

    # --- R3: 符号链接防护已在上面 F1 修复中前置完成（在 .resolve() 之前），
    # 这里保留说明性注释，不重复检查。

    # --- 嵌套关系双重确认（防御性，对最终解析后的路径）。
    if _is_within(passed_custodian_root, passed_output_root) or _is_within(
        passed_output_root, passed_custodian_root
    ):
        raise ValueError("锁箱保管目录与公开数据目录必须互不嵌套。")
    if not _is_within(passed_lk_images_dir, passed_custodian_root):
        raise ValueError("lockbox 图片目录必须位于 custodian_dir 内。")
    if _is_within(passed_dev_images_dir, passed_custodian_root):
        raise ValueError("dev 图片目录必须位于 custodian_dir 外。")
    if _is_within(passed_lk_images_dir, passed_dev_images_dir) or _is_within(
        passed_dev_images_dir, passed_lk_images_dir
    ):
        raise ValueError("lockbox 图片目录必须与 dev 图片目录互不嵌套。")

    eligible_rows = read_eligible_rows(input_path)
    source_ids = {row["source_id"] for row in eligible_rows}
    if len(eligible_rows) < minimum_images:
        raise ValueError(f"有效候选不足：需要至少 {minimum_images} 张，实际 {len(eligible_rows)} 张。")
    if len(source_ids) < minimum_sources:
        raise ValueError(f"独立来源不足：需要至少 {minimum_sources} 个，实际 {len(source_ids)} 个。")
    positive_ratio = sum(row["label"] == "1" for row in eligible_rows) / len(eligible_rows)
    if not 0.35 <= positive_ratio <= 0.65:
        raise ValueError(f"正负样本严重失衡：正样本比例为 {positive_ratio:.3f}。")
    lockbox_reserved_sources = validate_lockbox_source_invariants(eligible_rows)
    if not lockbox_reserved_sources:
        raise ValueError("至少需要一个完整来源预留为 lockbox。")

    rows = assign_group_splits(eligible_rows, lockbox_ratio, seed)
    rows.sort(key=lambda row: (
        row["source_id"], row["family"], row.get("candidate_id", ""), row["source_path"]
    ))
    metadata_dir = derived_dev_metadata_dir
    metadata_dir.mkdir(parents=True, exist_ok=True)
    passed_custodian_root.mkdir(parents=True, exist_ok=True)
    passed_dev_images_dir.mkdir(parents=True, exist_ok=True)
    passed_lk_images_dir.mkdir(parents=True, exist_ok=True)

    for row in rows:
        suffix = Path(row["source_path"]).suffix.lower() or ".jpg"
        row["sha256"] = row.get("audit_sha256") or sha256_file(Path(row["source_path"]))
        row["file_name"] = f"bv2_{row['sha256'][:16]}{suffix}"
        row["image_root"] = str(
            passed_lk_images_dir if row["split"] == "lockbox" else passed_dev_images_dir
        )
        if copy_images:
            target_dir = (
                passed_lk_images_dir if row["split"] == "lockbox" else passed_dev_images_dir
            )
            target = target_dir / row["file_name"]
            if target.exists() and sha256_file(target) != row["sha256"]:
                raise FileExistsError(f"目标文件已存在且内容不同：{target}")
            if not target.exists():
                shutil.copy2(row["source_path"], target)

    full_fields = [
        "file_name", "category", "difficulty", "source_id", "family",
        "review_status", "reviewer", "split", "sha256", "image_root",
    ]
    # R4: 公开 manifest 仅保留最小字段；不含 source/source_id/family/lockbox 字符串。
    public_fields = ["file_name", "split", "sha256", "image_root"]
    dev_rows = [row for row in rows if row["split"] == "dev"]
    lockbox_rows = [row for row in rows if row["split"] == "lockbox"]
    public_rows = [
        {key: row[key] for key in public_fields}
        for row in dev_rows
    ]
    actual_lockbox_ratio = len(lockbox_rows) / len(rows)
    if abs(actual_lockbox_ratio - lockbox_ratio) > 0.10:
        raise ValueError(
            f"实际锁箱比例 {actual_lockbox_ratio:.3f} 偏离目标 {lockbox_ratio:.3f} 超过 0.10。"
        )
    # 物理隔离断言：dev 与 lockbox 的 file_name 集合必须互不相交（双保险）。
    dev_names = {row["file_name"] for row in dev_rows}
    lock_names = {row["file_name"] for row in lockbox_rows}
    if dev_names & lock_names:
        raise AssertionError("dev 与 lockbox 出现同名 file_name（违反物理隔离）。")
    write_csv(metadata_dir / "manifest_public.csv", public_rows, public_fields)
    write_csv(metadata_dir / "manifest_dev.csv", dev_rows, public_fields)
    write_csv(passed_custodian_root / "manifest_lockbox_private.csv", lockbox_rows, full_fields)
    write_csv(
        passed_custodian_root / "split_plan_private.csv",
        rows,
        [
            "candidate_id", "source_path", "source_id", "family", "file_name", "label",
            "category", "difficulty", "reviewer", "split", "sha256",
        ],
    )

    def labels_for_dev(selected: list[dict]) -> list[dict]:
        """R4: dev 标签仅含评估所需最小字段；不含 source/source_id/family。"""
        return [
            {
                "file_name": row["file_name"],
                "label": int(row["label"]),
                "category": row["category"],
                "difficulty": row.get("difficulty", ""),
                "review_status": "accepted",
                "used_for_training": False,
            }
            for row in selected
        ]

    def labels_for_lockbox(selected: list[dict]) -> list[dict]:
        """F2: lockbox 私有标签必须保留完整字段（含 source/source_id/family），与协议一致。"""
        return [
            {
                "file_name": row["file_name"],
                "label": int(row["label"]),
                "category": row["category"],
                "difficulty": row.get("difficulty", ""),
                "source": row.get("source", row.get("source_id", "")),
                "family": row.get("family", ""),
                "review_status": "accepted",
                "used_for_training": False,
            }
            for row in selected
        ]

    dev_labels_path = metadata_dir / "labels_image_dev.json"
    lockbox_labels_path = passed_custodian_root / "labels_image_lockbox_private.json"
    dev_labels_path.write_text(
        json.dumps(labels_for_dev(dev_rows), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lockbox_labels_path.write_text(
        json.dumps(labels_for_lockbox(lockbox_rows), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    public_files = [
        metadata_dir / "manifest_public.csv",
        metadata_dir / "manifest_dev.csv",
        dev_labels_path,
    ]
    private_files = [
        passed_custodian_root / "manifest_lockbox_private.csv",
        lockbox_labels_path,
        passed_custodian_root / "split_plan_private.csv",
    ]
    split_families: defaultdict[str, set[tuple[str, str]]] = defaultdict(set)
    for row in rows:
        split_families[row["split"]].add((row["source_id"], row["family"]))
    overlap = split_families["dev"] & split_families["lockbox"]
    if overlap:
        raise AssertionError(f"family 跨划分：{sorted(overlap)}")
    split_sources: defaultdict[str, set[str]] = defaultdict(set)
    for row in rows:
        split_sources[row["split"]].add(row["source_id"])
    source_overlap = split_sources["dev"] & split_sources["lockbox"]
    if source_overlap:
        raise AssertionError(f"source_id 跨划分：{sorted(source_overlap)}")

    public_summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "n_dev": len(dev_rows),
        "n_dev_images": len(dev_names),
        "n_positive": sum(row["label"] == "1" for row in dev_rows),
        "n_negative": sum(row["label"] == "0" for row in dev_rows),
        "dev_categories": dict(sorted(Counter(row["category"] for row in dev_rows).items())),
        "independent_dev_sources": len({row["source_id"] for row in dev_rows}),
        # R4: 公开报告不得含绝对本机路径；用稳定的项目内相对路径作为键。
        "controlled_file_sha256": {
            str(path.relative_to(derived_output_root)).replace("\\", "/"): sha256_file(path)
            for path in public_files
        },
    }
    (metadata_dir / "build_report.json").write_text(
        json.dumps(public_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    private_summary = {
        **public_summary,
        "input": str(input_path),
        "custodian_dir": passed_custodian_root.as_posix(),
        "output_dir": passed_output_root.as_posix(),
        "images_dir": passed_dev_images_dir.as_posix(),
        "images_dir_lockbox": passed_lk_images_dir.as_posix(),
        "seed": seed,
        "lockbox_ratio": lockbox_ratio,
        "actual_lockbox_ratio": actual_lockbox_ratio,
        "n_total": len(rows),
        "n_lockbox": len(lockbox_rows),
        "n_lockbox_images": len(lock_names),
        "lockbox_categories": dict(
            sorted(Counter(row["category"] for row in lockbox_rows).items())
        ),
        "source_overlap": len(source_overlap),
        "independent_sources": len(source_ids),
        "lockbox_reserved_sources": sorted(lockbox_reserved_sources),
        "private_file_sha256": {
            _relative_to_repo(path): sha256_file(path) for path in private_files
        },
    }
    (passed_custodian_root / "build_report_private.json").write_text(
        json.dumps(private_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return public_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--custodian-dir", required=True, type=Path)
    parser.add_argument("--lockbox-ratio", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=20260715)
    parser.add_argument("--copy-images", action="store_true")
    parser.add_argument("--minimum-images", type=int, default=320)
    parser.add_argument("--minimum-sources", type=int, default=6)
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=None,
        help="dev split 图片输出根；默认 <output-dir>/images。",
    )
    parser.add_argument(
        "--images-dir-lockbox",
        type=Path,
        default=None,
        help="lockbox split 图片输出根；默认 <custodian-dir>/images。",
    )
    parser.add_argument(
        "--validation-sets",
        type=Path,
        default=DEFAULT_VALIDATION_SETS_PATH,
        help="验证配置 YAML 路径；默认 configs/validation_sets.yaml。",
    )
    args = parser.parse_args(argv)
    summary = build_dataset(
        args.input,
        args.output_dir,
        args.custodian_dir,
        args.lockbox_ratio,
        args.seed,
        args.copy_images,
        args.minimum_images,
        args.minimum_sources,
        images_dir=args.images_dir,
        images_dir_lockbox=args.images_dir_lockbox,
        validation_sets_path=args.validation_sets,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
