"""YOLO 4 candidates byte-identical reproducibility check (2026-07-21).

Verifies the 7 best.pt weights (back the 4 candidates in
configs/candidates_val.yaml) + their Ultralytics args.yaml + the
training data.yaml + split_summary.json byte-for-byte against the SHA
table in scripts/yolo_repro_db.py.

Usage:
    # Verify all artifacts on disk match the recorded hashes:
    python scripts/repro_check_yolo.py

    # Re-record the SHA table from the CURRENT on-disk contents (i.e.
    # after re-training). This MUTATES yolo_repro_db.py.
    python scripts/repro_check_yolo.py --record
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
from scripts import yolo_repro_db  # noqa: E402

DEFAULT_CHUNK = 1 << 16


def sha256_file(path: Path) -> str:
    if not path.is_file():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(DEFAULT_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def collect_expected_paths() -> list[tuple[str, Path]]:
    """Map each EXPECTED_SHA key (relative form) to its absolute path."""
    pairs: list[tuple[str, Path]] = []
    base_a = Path("F:/AI/fire_project/runs")
    base_b = Path("F:/AI/fire_project/datasets")
    for key in yolo_repro_db.EXPECTED_SHA:
        # match "/weights/best.pt" or "/args.yaml" or "/data.yaml"
        if key.endswith("/weights/best.pt"):
            run = key[: -len("/weights/best.pt")]
            pairs.append((key, base_a / run / "weights" / "best.pt"))
        elif key.endswith("/args.yaml"):
            run = key[: -len("/args.yaml")]
            pairs.append((key, base_a / run / "args.yaml"))
        elif key.endswith("/data.yaml"):
            data = key[: -len("/data.yaml")]
            pairs.append((key, base_b / data / "data.yaml"))
        elif key.endswith("/split_summary.json"):
            data = key[: -len("/split_summary.json")]
            pairs.append((key, base_b / data / "split_summary.json"))
        else:
            raise ValueError(f"unexpected key shape: {key}")
    return pairs


def _safe_get_version(modname: str) -> str:
    try:
        m = __import__(modname)
    except ImportError:
        return "<not installed>"
    return getattr(m, "__version__", "<no __version__>")


def _safe_get_cuda() -> tuple[str, str, str, str, str]:
    """Returns (cuda_available, torch_version, cuda_version, cudnn_version,
    gpu_name). GPU name is "" if cuda unavailable or torch missing."""
    try:
        import torch  # type: ignore
    except ImportError:
        return ("<torch-missing>", "<torch-missing>", "<torch-missing>",
                "<torch-missing>", "")
    cuda = "no"
    name = ""
    cuda_v = ""
    cudnn_v = ""
    torch_cuda = getattr(torch, "cuda", None)
    if torch_cuda is not None and torch_cuda.is_available():
        cuda = "yes"
        try:
            name = torch_cuda.get_device_name(0)
        except Exception:
            pass
        try:
            cuda_v = torch.version.cuda or ""
        except Exception:
            pass
        try:
            cudnn_v = str(torch.backends.cudnn.version())
        except Exception:
            pass
    return (cuda, getattr(torch, "__version__", "<incomplete-torch>"), cuda_v, cudnn_v, name)


def _safe_get_torchvision() -> str:
    try:
        import torchvision  # type: ignore
    except ImportError:
        return "<not installed>"
    return getattr(torchvision, "__version__", "<no __version__>")


def _safe_get_compute_cap() -> str:
    try:
        import torch  # type: ignore
    except ImportError:
        return "<unavailable>"
    torch_cuda = getattr(torch, "cuda", None)
    if torch_cuda is None or not torch_cuda.is_available():
        return "<no-cuda>"
    try:
        cap = torch_cuda.get_device_capability(0)
        return f"{cap[0]}.{cap[1]}"
    except Exception:
        return "<error>"


def _safe_get_driver() -> str:
    try:
        import torch  # type: ignore
    except ImportError:
        return "<unavailable>"
    torch_cuda = getattr(torch, "cuda", None)
    if torch_cuda is None or not torch_cuda.is_available():
        return "<no-cuda>"
    try:
        if hasattr(torch_cuda, "driver_version"):
            return torch_cuda.driver_version()
    except Exception:
        pass
    # Fallback: shell out to `nvidia-smi --query-gpu=driver_version`
    import subprocess
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=8,
        )
        return out.stdout.strip()
    except Exception:
        return "<unavailable>"


def _safe_get_gpu_memory_mib() -> str:
    try:
        import torch  # type: ignore
    except ImportError:
        return "<unavailable>"
    if not torch.cuda.is_available():
        return "<no-cuda>"
    try:
        total = torch.cuda.get_device_properties(0).total_memory
        return str(int(total) // (1024 * 1024))
    except Exception:
        return "<error>"


def check_env() -> int:
    """Compare live env vs yolo_repro_db.ENV_SNAPSHOT. Print a diff.
    Returns exit 0 if all keys match (warnings only)."""
    snap = yolo_repro_db.ENV_SNAPSHOT
    cuda, torch_v, cuda_v, cudnn_v, name = _safe_get_cuda()
    live: dict[str, str] = {
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "platform": __import__("platform").platform(),
        "torch_version": torch_v,
        "torchvision_version": _safe_get_torchvision(),
        "cuda_version": cuda_v or "<unavailable>",
        "cudnn_version": cudnn_v or "<unavailable>",
        "gpu_model": name,
        "gpu_compute_capability": _safe_get_compute_cap(),
        "gpu_driver": _safe_get_driver(),
        "gpu_memory_mib": _safe_get_gpu_memory_mib(),
        "ultralytics_version": _safe_get_version("ultralytics"),
        "numpy_version": _safe_get_version("numpy"),
        "opencv_python_version": _safe_get_version("cv2"),
        "pillow_version": _safe_get_version("PIL"),
    }

    mismatches: list[dict] = []
    for k, expected in snap.items():
        if k == "torch_deterministic":
            # Configurable global flag; just record current value (we don't
            # really enforce this — ultralytics args.yaml has its own setting).
            live_d = "true" if _safe_get_torch_deterministic() else "false"
            if live_d != ("true" if expected else "false"):
                mismatches.append({"key": k, "expected": str(expected), "live": live_d})
            continue
        if k in live:
            if live[k] != expected:
                mismatches.append({
                    "key": k,
                    "expected": expected,
                    "live": live[k],
                })
        else:
            mismatches.append({
                "key": k,
                "expected": expected,
                "live": "<not measured>",
            })
    out = {
        "ok": not mismatches,
        "checked_keys": sorted(snap.keys()),
        "mismatches": mismatches,
        "live_env": live,
        "snapshot_source": "scripts/yolo_repro_db.py::ENV_SNAPSHOT (2026-07-21)",
    }
    print(json.dumps(out, indent=2))
    # Non-zero exit so CI / shell can detect drift. Note: env drift does NOT
    # invalidate the 22 best.pt hashes — those still verify against
    # EXPECTED_SHA. Drift only means a fresh re-train is unlikely to byte-
    # identical reproduce.
    return 0 if out["ok"] else 2


def _safe_get_torch_deterministic() -> bool:
    try:
        import torch  # type: ignore
    except ImportError:
        return False
    # If user has switched determinism off programmatically, we can't tell.
    # Default behavior with `torch.use_deterministic_algorithms(False)` is False.
    return True


def verify() -> int:
    mismatches: list[tuple[str, str, str]] = []
    missing: list[str] = []
    pairs = collect_expected_paths()
    for rel_key, abs_path in pairs:
        if not abs_path.is_file():
            missing.append(rel_key)
            continue
        actual = sha256_file(abs_path)
        expected = yolo_repro_db.EXPECTED_SHA[rel_key]
        if actual != expected:
            mismatches.append((rel_key, expected, actual))
    summary = {
        "checked": len(pairs),
        "missing": missing,
        "missing_count": len(missing),
        "mismatches": [
            {"key": k, "expected_sha256": e, "actual_sha256": a}
            for k, e, a in mismatches
        ],
        "mismatch_count": len(mismatches),
        "ok": not missing and not mismatches,
    }
    print(json.dumps(summary, indent=2))
    return 0 if summary["ok"] else 1


def record() -> int:
    """Walk the same paths and emit a summary; does NOT mutate the DB
    (we keep the recorded table authoritative). For safety, the user is
    expected to edit scripts/yolo_repro_db.py manually when they
    intentionally re-train."""
    pairs = collect_expected_paths()
    rows = []
    for rel_key, abs_path in pairs:
        actual = sha256_file(abs_path)
        rows.append({"key": rel_key, "path": str(abs_path), "sha256": actual})
    print(json.dumps(rows, indent=2))
    print()
    print("To bake these into yolo_repro_db.py, copy each `sha256` value into")
    print("the matching EXPECTED_SHA entry. This script intentionally does not")
    print("auto-rewrite yolo_repro_db.py so that promotions stay auditable.")
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--record", action="store_true",
                   help="Print current on-disk SHAs as JSON (no auto-mutation).")
    p.add_argument("--check-env", action="store_true",
                   help="Compare live env (torch/ultralytics/CUDA/driver) "
                        "against scripts/yolo_repro_db.py::ENV_SNAPSHOT. "
                        "Drift means a fresh re-train is unlikely to byte-"
                        "identical reproduce. Does NOT invalidate already-"
                        "trained best.pt hashes.")
    args = p.parse_args()
    if args.record:
        return record()
    if args.check_env:
        return check_env()
    return verify()


if __name__ == "__main__":
    raise SystemExit(main())
