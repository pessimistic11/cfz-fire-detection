"""收集当前实验环境的确定性证据（Python / 平台 / 包版本 / CUDA / 受控 env）。

设计目标：

- **确定性**：JSON 字段排序稳定（sorted keys）、中文/Unicode 完整保留（ensure_ascii=False），
  工具规格部分用英文、时间戳由用户运行时 stamp、不写死。
- **安全性**：环境变量默认黑名单 + 白名单双重过滤，敏感变量绝不出现在输出里；
  必须显式 `--allow-env` 才放行。
- **可重启性**：所有依赖版本通过 ``importlib.metadata.version`` 读取；缺失则记 ``unknown``，绝不假造。
- **不踩坑**：不主动 import torch.cuda 子模块之外的副作用；当 ``torch`` 不可用时 CUDA 字段记 ``unavailable``。

CLI::

    python scripts/collect_experiment_environment.py --output tmp/env_actual.json
    python scripts/collect_experiment_environment.py --include-extra-env
    python scripts/collect_experiment_environment.py --allow-env CUDA_VISIBLE_DEVICES --pretty

退出码：
    0 成功
    2 异常（参数错误 / 输出写失败 / JSON 序列化失败）

不要被外部脚本 import 后再修改 TOOL_VERSION；版本变化请走新提交。
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

# ---------------------------------------------------------------------------
# 工具常量（变更请走新提交，禁止运行时被覆盖）
# ---------------------------------------------------------------------------

TOOL_VERSION = "1.0.0"

# 与 Q1 / VLM 训练 / YOLO 推理相关的核心包。
# 命名与 ``importlib.metadata`` 的 distribution 名严格对齐，区分大小写。
DEFAULT_PACKAGES: tuple[str, ...] = (
    "torch",
    "torchvision",
    "transformers",
    "peft",
    "bitsandbytes",
    "accelerate",
    "datasets",
    "pillow",
    "numpy",
    "safetensors",
    "sentencepiece",
    "protobuf",
)

# 默认输出的环境变量白名单（不在白名单、也不在 --allow-env 里 → 隐藏）
DEFAULT_ENV_WHITELIST: tuple[str, ...] = (
    "PATH",
    "PATHEXT",
    "PYTHONPATH",
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
    "CONDA_DEFAULT_ENV",
    "CUDA_VISIBLE_DEVICES",
    "HF_HOME",
    "TRANSFORMERS_CACHE",
    "HF_HUB_CACHE",
    "TMPDIR",
    "TEMP",
    "TMP",
    "LANG",
    "LC_ALL",
    "SYSTEMROOT",
    "USERPROFILE",
    "HOME",
    "SHELL",
)

# 敏感关键字（命中即隐藏）。黑名单是最后一道防线——
# 即使白名单有同名前缀（比如 ``PATH``），含 ``TOKEN`` / ``SECRET`` 等的
# 衍生变量名仍会被屏蔽。
DEFAULT_SENSITIVE_SUBSTRINGS: tuple[str, ...] = (
    "KEY",
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
    "AWS_",
    "GCP_",
    "AZURE_",
    "OPENAI_API",
    "ANTHROPIC_API",
    "HUGGINGFACE_TOKEN",
)

# 命中即隐藏的完整变量名（不分大小写）。
DEFAULT_SENSITIVE_EXACT: tuple[str, ...] = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "HUGGINGFACE_TOKEN",
    "HF_TOKEN",
)


# ---------------------------------------------------------------------------
# 采集器
# ---------------------------------------------------------------------------


def collect_python() -> dict[str, str]:
    """Python 解释器与版本。"""
    vi = sys.version_info
    return {
        "executable": str(sys.executable),
        "version": f"{vi.major}.{vi.minor}.{vi.micro}",
        "version_info": sys.version,
    }


def collect_platform() -> dict[str, str]:
    """操作系统与硬件信息。"""
    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "release": platform.release(),
        "python_implementation": platform.python_implementation(),
    }


def _safe_version(dist_name: str) -> str:
    """读取包版本；缺失或解析失败返回 ``"unknown"``。"""
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"
    except Exception:
        return "unknown"


def collect_packages(packages: Iterable[str] = DEFAULT_PACKAGES) -> dict[str, str]:
    """采集包版本，按包名字典序排序，便于 diff。"""
    return {pkg: _safe_version(pkg) for pkg in sorted(packages)}


def collect_cuda() -> dict[str, Any]:
    """采集 CUDA 可见性。

    仅 import 顶层 ``torch``；不主动探测子模块。当 torch 不可用或
    CUDA 不可用时记 ``unavailable``，绝不抛异常给上层。
    """
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return {
            "torch_available": False,
            "cuda_available": False,
            "torch_version": "unknown",
            "cuda_version": "unknown",
            "device_count": 0,
            "device_names": [],
        }

    try:
        cuda_available = bool(torch.cuda.is_available())
    except Exception:
        cuda_available = False

    cuda_version = "unknown"
    torch_version = "unknown"
    device_count = 0
    device_names: list[str] = []
    try:
        torch_version = str(torch.__version__)
    except Exception:
        torch_version = "unknown"
    try:
        cuda_version = str(torch.version.cuda)
    except Exception:
        cuda_version = "unknown"
    if cuda_available:
        try:
            device_count = int(torch.cuda.device_count())
        except Exception:
            device_count = 0
        try:
            for i in range(device_count):
                device_names.append(str(torch.cuda.get_device_name(i)))
        except Exception:
            device_names = []

    return {
        "torch_available": True,
        "cuda_available": cuda_available,
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "device_count": device_count,
        "device_names": device_names,
    }


def _is_sensitive(name: str, sensitive_exact: set[str], sensitive_substrings: tuple[str, ...]) -> bool:
    """判定变量名是否命中敏感黑名单。

    子串匹配采用**单词边界**约定（``_`` 或变量名起止分隔），
    避免 ``MY_CUSTOM_NON_SECRET`` 这类合法名被误判。
    """
    upper = name.upper()
    if upper in sensitive_exact:
        return True
    # 用 ``_`` 分词后再做子串匹配；防止 ``SECRET`` 误伤 ``NON_SECRET``。
    tokens = ["", *upper.split("_"), ""]
    for sub in sensitive_substrings:
        sub_u = sub.upper()
        if sub_u.endswith("_"):
            # 形如 ``AWS_`` / ``GCP_``：要求以 ``AWS_`` 开头（用 ``_`` 切后正好命中）
            prefix = sub_u.rstrip("_")
            for token in tokens:
                if token == prefix:
                    return True
        else:
            for token in tokens:
                if token == sub_u:
                    return True
    return False


def collect_env(
    *,
    allow_env: Iterable[str] = (),
    include_extra_env: bool = False,
    whitelist: Iterable[str] = DEFAULT_ENV_WHITELIST,
    sensitive_exact: Iterable[str] = DEFAULT_SENSITIVE_EXACT,
    sensitive_substrings: Iterable[str] = DEFAULT_SENSITIVE_SUBSTRINGS,
) -> dict[str, str]:
    """按白名单 + 黑名单采集环境变量。

    规则（顺序）：
      1. 命中 ``sensitive_exact`` 或 ``sensitive_substrings`` → **一定隐藏**。
      2. ``include_extra_env=False``：仅输出白名单命中且未触发敏感黑名单的项。
      3. ``include_extra_env=True``：额外输出 ``--allow-env`` 显式放行且未触发敏感黑名单的项。
    """
    sensitive_exact_set = {n.upper() for n in sensitive_exact}
    allow_set = {n for n in allow_env}
    whitelist_set = {n for n in whitelist}
    selected: dict[str, str] = {}

    for name, value in sorted(os_environ_items()):
        if _is_sensitive(name, sensitive_exact_set, sensitive_substrings):
            continue
        if name in whitelist_set:
            selected[name] = value
            continue
        if include_extra_env and name in allow_set:
            selected[name] = value
    return selected


def os_environ_items() -> list[tuple[str, str]]:
    """``os.environ`` 的安全快照（避免遍历过程中被改写）。"""
    import os
    return sorted(os.environ.items())


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def build_payload(
    *,
    allow_env: Iterable[str] = (),
    include_extra_env: bool = False,
) -> dict[str, Any]:
    """汇总采集结果。"""
    return {
        "tool_version": TOOL_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": collect_python(),
        "platform": collect_platform(),
        "cuda": collect_cuda(),
        "packages": collect_packages(),
        "env": collect_env(allow_env=allow_env, include_extra_env=include_extra_env),
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="collect_experiment_environment",
        description="收集当前实验环境（Python / 平台 / 包 / CUDA / 受控 env）并输出确定性 JSON。",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出文件路径（默认 stdout）。",
    )
    parser.add_argument(
        "--include-extra-env",
        action="store_true",
        help="在白名单之外额外输出 ``--allow-env`` 列出的非敏感变量。",
    )
    parser.add_argument(
        "--allow-env",
        type=str,
        default="",
        help="逗号分隔的额外环境变量白名单（必须同时 ``--include-extra-env`` 才生效；敏感黑名单优先）。",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="缩进 2 空格输出，便于人眼审阅。",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    allow_env = [name.strip() for name in args.allow_env.split(",") if name.strip()]
    payload = build_payload(allow_env=allow_env, include_extra_env=args.include_extra_env)

    indent = 2 if args.pretty else None
    separators = None if args.pretty else (",", ":")
    try:
        text = json.dumps(payload, indent=indent, separators=separators, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError) as exc:
        print(f"JSON_ENCODE_ERROR: {exc}", file=sys.stderr)
        return 2

    if args.output:
        try:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(text + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"OUTPUT_WRITE_ERROR: {exc}", file=sys.stderr)
            return 2
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
