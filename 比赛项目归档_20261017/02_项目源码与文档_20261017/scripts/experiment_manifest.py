"""生成可审计、可复现的实验运行清单。"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_PACKAGES = (
    "torch",
    "transformers",
    "peft",
    "accelerate",
    "bitsandbytes",
    "Pillow",
    "numpy",
)
DEFAULT_LARGE_FILE_THRESHOLD = 128 * 1024 * 1024


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_identity(
    path: Path,
    *,
    hash_large_files: bool = False,
    large_file_threshold: int = DEFAULT_LARGE_FILE_THRESHOLD,
) -> dict[str, Any]:
    """记录文件或目录身份；大文件默认只记录路径和大小。"""
    path = path.resolve()
    if not path.exists():
        return {"path": str(path), "exists": False}

    def file_entry(file_path: Path, relative_path: str) -> dict[str, Any]:
        size = file_path.stat().st_size
        should_hash = hash_large_files or size <= large_file_threshold
        entry: dict[str, Any] = {
            "relative_path": relative_path,
            "size": size,
            "sha256": sha256_file(file_path) if should_hash else None,
            "hash_status": "complete" if should_hash else "skipped_large_file",
        }
        if file_path.is_symlink():
            entry["symlink_target"] = str(file_path.readlink())
        return entry

    if path.is_file():
        entry = file_entry(path, path.name)
        return {"path": str(path), "exists": True, "type": "file", **entry}

    files = [
        file_entry(item, item.relative_to(path).as_posix())
        for item in sorted(path.rglob("*"))
        if item.is_file()
    ]
    canonical = json.dumps(files, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return {
        "path": str(path),
        "exists": True,
        "type": "directory",
        "file_count": len(files),
        "total_size": sum(item["size"] for item in files),
        "identity_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "files": files,
    }


def _package_versions(packages: tuple[str, ...] = DEFAULT_PACKAGES) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _run_command(command: list[str], cwd: Path | None = None) -> str | None:
    try:
        result = subprocess.run(
            command,
            cwd=str(cwd) if cwd else None,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def collect_git_identity(repo_root: Path | None) -> dict[str, Any] | None:
    if repo_root is None:
        return None
    repo_root = repo_root.resolve()
    commit = _run_command(["git", "rev-parse", "HEAD"], repo_root)
    if commit is None:
        return None
    branch = _run_command(["git", "branch", "--show-current"], repo_root)
    status = _run_command(["git", "status", "--porcelain"], repo_root)
    return {
        "root": str(repo_root),
        "commit": commit,
        "branch": branch,
        "dirty": bool(status),
        "status_lines": status.splitlines() if status else [],
    }


def collect_gpu_identity() -> list[dict[str, str]] | None:
    output = _run_command([
        "nvidia-smi",
        "--query-gpu=index,name,uuid,driver_version,memory.total",
        "--format=csv,noheader,nounits",
    ])
    if output is None:
        return None
    gpus = []
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 5:
            continue
        gpus.append({
            "index": parts[0],
            "name": parts[1],
            "uuid": parts[2],
            "driver_version": parts[3],
            "memory_total_mib": parts[4],
        })
    return gpus


def build_experiment_manifest(
    *,
    kind: str,
    artifacts: dict[str, Path],
    parameters: dict[str, Any] | None = None,
    repo_root: Path | None = None,
    hash_large_files: bool = False,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "kind": kind,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": {
            "python_version": platform.python_version(),
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "packages": _package_versions(),
            "gpus": collect_gpu_identity(),
        },
        "git": collect_git_identity(repo_root),
        "parameters": parameters or {},
        "artifacts": {
            name: artifact_identity(path, hash_large_files=hash_large_files)
            for name, path in sorted(artifacts.items())
        },
        "hash_policy": {
            "hash_large_files": hash_large_files,
            "large_file_threshold_bytes": DEFAULT_LARGE_FILE_THRESHOLD,
        },
    }


def _parse_key_value(items: list[str], *, value_as_path: bool = False) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"参数必须使用 name=value 格式：{item!r}")
        key, value = item.split("=", 1)
        if not key:
            raise ValueError(f"参数名不能为空：{item!r}")
        parsed[key] = Path(value) if value_as_path else value
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--kind", required=True)
    parser.add_argument("--artifact", action="append", default=[], help="name=path，可重复")
    parser.add_argument("--parameter", action="append", default=[], help="name=value，可重复")
    parser.add_argument("--repo-root", type=Path)
    parser.add_argument("--hash-large-files", action="store_true")
    args = parser.parse_args()

    try:
        artifacts = _parse_key_value(args.artifact, value_as_path=True)
        parameters = _parse_key_value(args.parameter)
    except ValueError as exc:
        parser.error(str(exc))

    manifest = build_experiment_manifest(
        kind=args.kind,
        artifacts=artifacts,
        parameters=parameters,
        repo_root=args.repo_root,
        hash_large_files=args.hash_large_files,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
