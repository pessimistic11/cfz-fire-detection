"""Repo-side wrappers for the isolated pack-only runner.

Every call to original pack code goes through ``pack_runner.py`` executed with
``PYTHONPATH=<pack>/code`` only, and every receipt's ``module_files`` paths are asserted
to live under the pack directory before they are accepted as evidence.
"""
from __future__ import annotations

import json
from pathlib import Path

from .common import (
    PACK_CODE_DIR,
    PACK_DIR,
    PACK_RUNNER,
    PYTHON_EXE,
    InputError,
    StateError,
    ensure_dir,
    read_json,
    run_logged,
    sha256_file,
    write_json,
)


def _assert_pack_paths(receipt: dict, where: str) -> None:
    files = receipt.get("module_files") or {}
    for key in ("predict", "detector", "detector_worker", "protocol", "f1_common"):
        value = str(files.get(key, ""))
        if not value:
            raise InputError(f"{where}: missing module file record for {key}")
        if not Path(value).is_relative_to(PACK_DIR):
            raise InputError(f"{where}: {key} did not import from the pack copy: {value}")
    if Path(str(files.get("python", ""))).name.lower() != PYTHON_EXE.name.lower():
        raise InputError(f"{where}: unexpected interpreter: {files.get('python')}")
    if receipt.get("pass") is not True:
        raise InputError(f"{where}: runner receipt did not pass")


def run_pack_runner(mode: str, spec: dict, *, work_dir: Path, log_path: Path) -> tuple[dict, dict]:
    """Run one isolated pack-only job; returns (run_log, receipt)."""
    work_dir = ensure_dir(work_dir)
    spec_path = Path(work_dir) / f"pack_runner_spec_{mode}.json"
    receipt_path = Path(work_dir) / f"pack_runner_receipt_{mode}.json"
    if spec_path.exists() or receipt_path.exists():
        raise StateError(f"pack runner artifacts already exist under {work_dir} (mode={mode})")
    write_json(spec_path, spec, refuse_existing=True)
    run = run_logged(
        [str(PYTHON_EXE), str(PACK_RUNNER), "--mode", mode, "--spec", str(spec_path),
         "--receipt", str(receipt_path)],
        cwd=work_dir,
        log_path=Path(log_path),
        pythonpath=str(PACK_CODE_DIR),
    )
    if run["exit_code"] != 0 or not receipt_path.is_file():
        raise StateError(f"pack runner failed (mode={mode}): exit={run['exit_code']} log={run['log']}")
    receipt = read_json(receipt_path)
    _assert_pack_paths(receipt, f"pack_runner[{mode}]")
    run["receipt"] = str(receipt_path)
    run["receipt_sha256"] = sha256_file(receipt_path)
    return run, receipt


def verify_pack(run_root: Path) -> dict:
    """Full original load_pack verification recorded as an input-stage artifact."""
    inputs_dir = ensure_dir(Path(run_root) / "inputs")
    receipt_path = inputs_dir / "pack_verify_20261016.json"
    if receipt_path.exists():
        raise StateError(f"pack verify receipt already exists: {receipt_path}")
    run, receipt = run_pack_runner(
        "verify",
        {"pack_dir": str(PACK_DIR)},
        work_dir=inputs_dir / "pack_verify_work_20261016",
        log_path=Path(run_root) / "logs" / "pack_verify.log",
    )
    result = {k: v for k, v in receipt.items() if k != "member_shas"}
    result["member_shas"] = receipt["member_shas"]
    result["run"] = {k: run[k] for k in ("command", "cwd", "exit_code", "seconds", "log", "log_sha256")}
    write_json(receipt_path, result, refuse_existing=True)
    return result


def verify_pack_again(run_root: Path) -> dict:
    """Independent re-verification of the pack for the verify stage (fresh process)."""
    work = ensure_dir(Path(run_root) / "engineering" / "verify_inputs_pack_20261016")
    run, receipt = run_pack_runner(
        "verify",
        {"pack_dir": str(PACK_DIR)},
        work_dir=work,
        log_path=Path(run_root) / "logs" / "verify_inputs_pack.log",
    )
    return {"pack_sha256": receipt["pack_sha256"], "member_shas": receipt["member_shas"],
            "receipt": str(run["receipt"]), "seconds": run["seconds"]}


def run_yn_worker(run_root: Path, *, seed: int, last_pt: Path, images: list[str],
                  out_dir: Path, device: int, task_id: str, label: str) -> dict:
    """One original score_images pass (one model load) for a shard or anchor group."""
    spec = {
        "last_pt": str(last_pt),
        "images": [str(p) for p in images],
        "out_dir": str(out_dir),
        "device": int(device),
        "task_id": task_id,
    }
    work_dir = ensure_dir(out_dir.parent / f"{out_dir.name}_spec")
    run, receipt = run_pack_runner(
        "yn", spec,
        work_dir=work_dir,
        log_path=Path(run_root) / "logs" / f"yn_{label}.log",
    )
    return {"run": run, "receipt": receipt}


def pixel_fingerprints(run_root: Path, images: list[str], *, label: str) -> dict:
    spec = {"images": [str(p) for p in images]}
    work_dir = ensure_dir(Path(run_root) / "engineering" / "pixels" / label)
    run, receipt = run_pack_runner(
        "pixels", spec,
        work_dir=work_dir,
        log_path=Path(run_root) / "logs" / f"pixels_{label}.log",
    )
    return {"run": run, "receipt": receipt}
