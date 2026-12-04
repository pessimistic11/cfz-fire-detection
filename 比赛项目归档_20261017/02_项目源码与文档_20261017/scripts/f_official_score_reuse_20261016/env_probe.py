# -*- coding: utf-8 -*-
"""Environment probe for the F_official run (executed with the task interpreter).

Records python / torch / CUDA / ultralytics / Pillow / numpy / OpenCV versions, GPU and
driver, pip check, and the Windows version under BOTH console code pages and the kernel
report (the established 26100/26200 reporting difference must be disclosed, not erased).
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path


def _pip_check() -> dict:
    proc = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    return {"exit_code": proc.returncode, "stdout": proc.stdout.strip()[:2000],
            "stderr": proc.stderr.strip()[:2000]}


def _cmd_ver(code_page: str) -> dict:
    try:
        proc = subprocess.run(["cmd", "/c", "chcp " + code_page + " >nul & ver"],
                              capture_output=True, text=True, encoding="gbk", errors="replace")
        return {"code_page": code_page, "output": proc.stdout.strip()}
    except Exception as exc:  # noqa: BLE001
        return {"code_page": code_page, "error": repr(exc)}


def main() -> int:
    out = Path(sys.argv[1])
    info: dict = {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "platform_version": platform.version(),
        "win32_ver": list(platform.win32_ver()),
        "windows_version_getwindowsversion": list(sys.getwindowsversion()),
        "console_cp": _cmd_ver("936"),
        "utf8_cp": _cmd_ver("65001"),
        "pip_check": _pip_check(),
    }
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["cuda_device_name"] = torch.cuda.get_device_name(0)
            info["cuda_capability"] = list(torch.cuda.get_device_capability(0))
            info["cuda_runtime_version"] = torch.version.cuda
            info["cudnn_version"] = torch.backends.cudnn.version()
    except Exception as exc:  # noqa: BLE001
        info["torch_error"] = repr(exc)
    for name in ("ultralytics", "PIL", "numpy", "cv2", "transformers"):
        try:
            module = __import__(name if name != "PIL" else "PIL.Image")
            version = getattr(module, "__version__", None)
            if name == "PIL":
                import PIL
                version = PIL.__version__
            info[name] = str(version)
        except Exception as exc:  # noqa: BLE001
            info[name + "_error"] = repr(exc)
    try:
        proc = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                               "--format=csv,noheader"], capture_output=True, text=True)
        info["nvidia_smi"] = proc.stdout.strip()
    except Exception as exc:  # noqa: BLE001
        info["nvidia_smi_error"] = repr(exc)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"env_probe_ok": True, "out": str(out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
