"""Capture the immutable NVIDIA N0 environment and artifact inventory."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def command_output(command: list[str]) -> dict:
    process = subprocess.run(command, capture_output=True, text=True, check=False)
    return {
        "command": command,
        "exit_code": process.returncode,
        "stdout": process.stdout.strip(),
        "stderr": process.stderr.strip(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refuse existing output: {args.output}")
    names = [
        "torch", "torchvision", "ultralytics", "onnx", "onnxruntime-gpu",
        "tensorrt-cu13", "nvidia-modelopt", "numpy", "opencv-python",
    ]
    packages = {}
    for name in names:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    artifacts = []
    for path in sorted(args.root.rglob("*")):
        if path.is_file() and path.suffix.casefold() in {".pt", ".onnx", ".engine", ".json", ".py"}:
            artifacts.append({
                "path": path.relative_to(args.root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            })
    payload = {
        "schema_version": 1,
        "kind": "n0_nvidia_environment_and_artifacts",
        "created_unix": time.time(),
        "hostname": socket.gethostname(),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "nvidia_smi": command_output([
            "nvidia-smi",
            "--query-gpu=name,uuid,driver_version,memory.total",
            "--format=csv,noheader",
        ]),
        "artifacts": artifacts,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "artifact_count": len(artifacts),
        "packages": packages,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
