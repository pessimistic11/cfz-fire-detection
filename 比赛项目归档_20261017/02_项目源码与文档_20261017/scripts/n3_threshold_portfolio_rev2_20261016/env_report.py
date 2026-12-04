"""Environment report: exact interpreter/GPU/library identity for this platform."""
from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path

from .common import PYTHON_EXE, SCOPE, object_sha, utc_now, write_json
from .reference_io import library_identity


def build_environment_report(run_root: Path) -> dict:
    import cv2
    import numpy as np
    import PIL
    import torch
    import torchvision
    import ultralytics
    from ultralytics.utils.torch_utils import get_cpu_info

    from .bounded_predictor import apply_precision_profile

    applied_profile = apply_precision_profile()

    freeze = subprocess.run(
        [str(PYTHON_EXE), "-m", "pip", "freeze"], capture_output=True, text=True, timeout=600
    )
    check = subprocess.run(
        [str(PYTHON_EXE), "-m", "pip", "check"], capture_output=True, text=True, timeout=600
    )
    gpu = {}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu = {
            "name": props.name,
            "capability": f"{props.major}.{props.minor}",
            "total_memory_bytes": int(props.total_memory),
            "device_count": torch.cuda.device_count(),
            "cudnn_version": int(torch.backends.cudnn.version()),
        }
        try:
            smi = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                 "--format=csv,noheader"],
                capture_output=True, text=True, timeout=30,
            )
            gpu["nvidia_smi"] = smi.stdout.strip()
        except Exception as exc:  # pragma: no cover
            gpu["nvidia_smi"] = f"unavailable: {exc}"

    report = {
        "schema_version": 1,
        "created_at_utc": utc_now(),
        "scope": f"{SCOPE}_environment",
        "interpreter": {
            "executable": str(PYTHON_EXE),
            "python": sys.version,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        },
        "libraries": {
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "torchvision": torchvision.__version__,
            "ultralytics": ultralytics.__version__,
            "Pillow": PIL.__version__,
            "numpy": np.__version__,
            "opencv": cv2.__version__,
        },
        "cpu": get_cpu_info(),
        "gpu": gpu,
        "precision_flags_at_report_time": {
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
        },
        "applied_precision_profile": applied_profile,
        "ultralytics_reference_files": library_identity(),
        "pip_freeze": freeze.stdout.splitlines(),
        "pip_freeze_sha256": object_sha(freeze.stdout.splitlines()),
        "pip_check": {
            "exit_code": check.returncode,
            "output": check.stdout.strip(),
            "stderr": check.stderr.strip(),
        },
        "yolo_config_dir": str(Path(run_root) / "settings"),
        "notes": [
            "Old freeze book recorded torch 2.13+cu130; this platform is torch 2.11.0+cu128 by design and is the",
            "current-platform identity for this task; no historical environment is claimed to be identical.",
        ],
    }
    report["environment_sha256"] = object_sha(report)
    return report


def write_environment_report(run_root: Path) -> tuple[dict, Path]:
    report = build_environment_report(run_root)
    path = Path(run_root) / "engineering" / "environment_20261016.json"
    write_json(path, report)
    return report, path
