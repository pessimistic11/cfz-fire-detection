"""Read-only readiness probe for the official Ascend 910B training instance.

The probe deliberately uses only the standard library until each optional
package is inspected.  It never installs packages or prints environment
variable values, so its JSON report is safe to bring back into the project.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


REQUIRED_PACKAGES = (
    "torch",
    "torch-npu",
    "transformers",
    "peft",
    "accelerate",
    "safetensors",
    "Pillow",
    "numpy",
)
INSPECTED_PACKAGES = REQUIRED_PACKAGES + ("bitsandbytes",)
MINIMUM_VERSIONS = {
    "transformers": "4.45.0",
    "peft": "0.10.0",
    "accelerate": "0.26.0",
}


def package_versions(names: tuple[str, ...] = INSPECTED_PACKAGES) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def version_is_at_least(actual: str, minimum: str) -> bool:
    """Compare numeric release segments without importing packaging."""
    def release(value: str) -> tuple[int, ...]:
        match = re.match(r"^(\d+(?:\.\d+)*)", value)
        return tuple(int(part) for part in match.group(1).split(".")) if match else ()

    actual_release = release(actual)
    minimum_release = release(minimum)
    width = max(len(actual_release), len(minimum_release))
    return actual_release + (0,) * (width - len(actual_release)) >= (
        minimum_release + (0,) * (width - len(minimum_release))
    )


def _weight_files(model_dir: Path) -> list[Path]:
    patterns = ("*.safetensors", "pytorch_model*.bin")
    return sorted({p for pattern in patterns for p in model_dir.glob(pattern) if p.is_file()})


def inspect_model_dir(model_dir: Path) -> dict[str, Any]:
    model_dir = model_dir.expanduser().resolve()
    weights = _weight_files(model_dir) if model_dir.is_dir() else []
    required = {
        "config.json": (model_dir / "config.json").is_file(),
        "preprocessor_config.json": (model_dir / "preprocessor_config.json").is_file(),
        "tokenizer_config.json": (model_dir / "tokenizer_config.json").is_file(),
        "weights": bool(weights),
    }
    return {
        "path": str(model_dir),
        "exists": model_dir.is_dir(),
        "ready": all(required.values()),
        "required_files": required,
        "weight_file_count": len(weights),
        "weight_bytes": sum(p.stat().st_size for p in weights),
    }


def discover_model_dirs(explicit_model: str, cache_dirs: list[Path]) -> list[Path]:
    candidates: list[Path] = []
    if explicit_model:
        explicit = Path(explicit_model).expanduser()
        if explicit.is_dir():
            candidates.append(explicit)
    for cache_dir in cache_dirs:
        root = cache_dir.expanduser()
        candidates.append(root / "Qwen2-VL-2B-Instruct")
        snapshots = root / "models--Qwen--Qwen2-VL-2B-Instruct" / "snapshots"
        if snapshots.is_dir():
            candidates.extend(p for p in snapshots.iterdir() if p.is_dir())
    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate.resolve())
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return unique


def _npu_report() -> dict[str, Any]:
    result: dict[str, Any] = {
        "torch_imported": False,
        "torch_npu_imported": False,
        "npu_available": False,
    }
    try:
        import torch

        result["torch_imported"] = True
        result["torch_version"] = getattr(torch, "__version__", None)
        result["cuda_available"] = bool(torch.cuda.is_available())
        try:
            import torch_npu  # noqa: F401

            result["torch_npu_imported"] = True
        except Exception as exc:  # pragma: no cover - hardware image only
            result["torch_npu_error"] = f"{type(exc).__name__}: {exc}"
        npu = getattr(torch, "npu", None)
        if npu is not None:
            result["npu_available"] = bool(npu.is_available())
            if result["npu_available"]:
                result["npu_device_count"] = int(npu.device_count())
                result["npu_current_device"] = int(npu.current_device())
                try:
                    result["npu_device_name"] = str(npu.get_device_name(0))
                except Exception as exc:  # pragma: no cover - version-specific
                    result["npu_device_name_error"] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # pragma: no cover - hardware image only
        result["torch_error"] = f"{type(exc).__name__}: {exc}"
    return result


def _npu_smi_summary() -> dict[str, Any]:
    exe = shutil.which("npu-smi")
    if not exe:
        return {"available": False}
    try:
        proc = subprocess.run(
            [exe, "info"], capture_output=True, text=True, timeout=20, check=False
        )
        lines = (proc.stdout + proc.stderr).splitlines()
        return {
            "available": True,
            "returncode": proc.returncode,
            "output_first_80_lines": lines[:80],
        }
    except Exception as exc:  # pragma: no cover - hardware image only
        return {"available": True, "error": f"{type(exc).__name__}: {exc}"}


def build_report(
    work_dir: Path,
    explicit_model: str,
    cache_dirs: list[Path],
) -> dict[str, Any]:
    versions = package_versions()
    candidates = [inspect_model_dir(path) for path in discover_model_dirs(explicit_model, cache_dirs)]
    ready_models = [item for item in candidates if item["ready"]]
    npu = _npu_report()
    errors: list[str] = []
    warnings: list[str] = []

    for package in REQUIRED_PACKAGES:
        if versions[package] is None:
            errors.append(f"missing Python package: {package}")
    for package, minimum in MINIMUM_VERSIONS.items():
        actual = versions.get(package)
        if actual is not None and not version_is_at_least(actual, minimum):
            errors.append(
                f"{package} {actual} is too old; this smoke requires >= {minimum}"
            )
    if not npu.get("torch_npu_imported"):
        errors.append("torch_npu cannot be imported")
    if not npu.get("npu_available"):
        errors.append("torch.npu.is_available() is not True")
    if not ready_models:
        errors.append("no complete local Qwen2-VL-2B-Instruct model directory found")
    if versions.get("bitsandbytes"):
        warnings.append("bitsandbytes is not used by this Ascend BF16 smoke run")

    try:
        usage = shutil.disk_usage(work_dir)
        disk = {"total": usage.total, "used": usage.used, "free": usage.free}
    except Exception as exc:
        disk = {"error": f"{type(exc).__name__}: {exc}"}

    return {
        "schema_version": 1,
        "probe": "ascend910b_qwen2vl_readiness",
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
            "implementation": platform.python_implementation(),
        },
        "system": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cwd": os.getcwd(),
            "work_dir": str(work_dir.resolve()),
            "work_dir_disk": disk,
        },
        "packages": versions,
        "accelerator": npu,
        "npu_smi": _npu_smi_summary(),
        "model_candidates": candidates,
        "resolved_model_path": ready_models[0]["path"] if ready_models else None,
        "offline_flags_present": {
            "HF_HUB_OFFLINE": "HF_HUB_OFFLINE" in os.environ,
            "TRANSFORMERS_OFFLINE": "TRANSFORMERS_OFFLINE" in os.environ,
        },
        "ready_for_smoke": not errors,
        "errors": errors,
        "warnings": warnings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work-dir", type=Path, default=Path("/root/work"))
    parser.add_argument("--model", default="", help="Optional explicit local model directory.")
    parser.add_argument(
        "--cache-dir",
        action="append",
        type=Path,
        default=[],
        help="Additional exact Hugging Face cache root; repeat as needed.",
    )
    parser.add_argument("--output", type=Path, help="Also write the JSON report here.")
    parser.add_argument(
        "--strict", action="store_true", help="Return exit code 2 when readiness checks fail."
    )
    args = parser.parse_args()

    cache_dirs = args.cache_dir or [
        Path("/root/work/models"),
        Path("/root/hf_cache"),
        Path("/root/.cache/huggingface/hub"),
    ]
    report = build_report(args.work_dir, args.model, cache_dirs)
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    print(payload)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    return 2 if args.strict and not report["ready_for_smoke"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
