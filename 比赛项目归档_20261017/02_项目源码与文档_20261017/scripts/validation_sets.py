"""集中读取 `configs/validation_sets.yaml` 并把盲集构建器需要的路径解析出来。

build_blind_val_v2.py 与将来需要 YAML 权威路径的下游脚本都从这里读取。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

DEFAULT_VALIDATION_SETS_PATH = Path("configs/validation_sets.yaml")


class ValidationSetsError(ValueError):
    """YAML 格式错误或缺失必填字段。"""


def load_validation_sets(path: Path = DEFAULT_VALIDATION_SETS_PATH) -> dict[str, Any]:
    """读取 YAML 并返回原始字典；找不到文件时抛 ValidationSetsError。"""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ValidationSetsError(f"找不到验证配置：{path}") from exc
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValidationSetsError(f"验证配置 YAML 解析失败：{path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValidationSetsError("验证配置顶层必须是 mapping。")
    return data


def _require_str(config: dict[str, Any], key: str) -> str:
    value = config.get(key)
    if not value or not isinstance(value, str):
        raise ValidationSetsError(f"盲集配置缺少字符串字段：{key!r}")
    return value


def resolve_blind_val_v2_paths(
    config_path: Path = DEFAULT_VALIDATION_SETS_PATH,
) -> dict[str, Path]:
    """从 YAML 中提取 blind_val_v2 的 dev/lockbox 权威路径。

    返回 dict 含：
    - ``images_dev``：dev split 图片根（公开根）
    - ``images_lockbox``：lockbox split 图片根（保管根内）
    - ``labels_dev``：dev 标签文件（公开）
    - ``labels_lockbox``：lockbox 私有标签文件（保管根内）
    - ``manifest_dev``：dev manifest（公开）
    - ``manifest_lockbox``：lockbox 私有 manifest（保管根内）

    所有路径都以 ``Path.as_posix()`` 序列化；解析后的 Path 用 ``.resolve()`` 归一化，
    比较时调用方应当同样 ``.resolve()`` 后再比较。
    """
    data = load_validation_sets(config_path)
    if "blind_val_v2" not in data:
        raise ValidationSetsError("验证配置缺少 blind_val_v2 节。")
    bv2 = data["blind_val_v2"]
    if "images_by_split" not in bv2:
        raise ValidationSetsError("blind_val_v2 缺少 images_by_split。")
    images = bv2["images_by_split"]
    if not isinstance(images, dict):
        raise ValidationSetsError("images_by_split 必须是 mapping。")

    images_dev = _require_str(images, "dev")
    images_lockbox = _require_str(images, "lockbox")

    labels = bv2.get("labels_by_split") or {}
    manifests = bv2.get("manifests_by_split") or {}
    labels_dev = labels.get("dev") or bv2.get("labels")
    labels_lockbox = labels.get("lockbox")
    manifest_dev = manifests.get("dev") or bv2.get("manifest")
    manifest_lockbox = manifests.get("lockbox")

    if not labels_lockbox:
        raise ValidationSetsError("blind_val_v2.labels_by_split.lockbox 缺失。")
    if not manifest_lockbox:
        raise ValidationSetsError("blind_val_v2.manifests_by_split.lockbox 缺失。")

    return {
        "config_path": config_path,
        "images_dev": Path(images_dev),
        "images_lockbox": Path(images_lockbox),
        "labels_dev": Path(labels_dev) if labels_dev else None,
        "labels_lockbox": Path(labels_lockbox),
        "manifest_dev": Path(manifest_dev) if manifest_dev else None,
        "manifest_lockbox": Path(manifest_lockbox),
    }


def lockbox_custodian_root(
    config_path: Path = DEFAULT_VALIDATION_SETS_PATH,
) -> Path:
    """从 lockbox 私有 manifest/标签路径反推保管根（共同祖先）。"""
    paths = resolve_blind_val_v2_paths(config_path)
    candidates = [paths["labels_lockbox"].parent, paths["manifest_lockbox"].parent,
                  paths["images_lockbox"].parent]
    resolved = [Path(os.path.commonpath([c.resolve() for c in candidates]))]
    return resolved[0]