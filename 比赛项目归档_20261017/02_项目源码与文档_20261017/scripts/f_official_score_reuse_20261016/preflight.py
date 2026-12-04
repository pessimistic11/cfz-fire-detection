"""Live runtime preflight for the formal score entry (blocker B, 2026-10-16).

``run_score`` must verify the *live* dependencies before the first YN worker starts,
not only the recorded receipts: the current source member set and per-file shas vs the
sealed snapshot, the frozen protocol, the whole original pack (28 members + manifest/
config, re-verified through the original ``load_pack`` in an isolated pack-only process),
the visual CSV + reuse bridge, the member table/plan, the actual interpreter and key
package versions, and the current GPU model/driver/owner.  A failure refuses before any
new worker starts.  Each shard additionally re-hashes its explicit member image list
before its worker starts (``score_stage._verify_shard_images``).

Windows 26100/26200: the disclosed dual-report pair is accepted and both values are
recorded; any other version change is refused (no mechanical rejection, no forged
"identical environment" claim).
"""
from __future__ import annotations

import json
from pathlib import Path

from . import pack_io
from .common import (
    CHUNK_PLAN_SHA256,
    MEMBERS_SHA_EXPECTED,
    MODULE_DIR,
    PACK_CONFIG_FILE_SHA256,
    PACK_DIR,
    PACK_EXPECTED_MEMBERS,
    PACK_LOGICAL_SHA256,
    PACK_MANIFEST_SHA256,
    PROTOCOL_FILE_SHA256,
    PYTHON_EXE,
    SCOPE,
    SEEDS,
    StateError,
    TEST_COUNT,
    VISUAL_CSV,
    VISUAL_CSV_SHA256,
    V_OFFICIAL_JSON,
    V_OFFICIAL_JSON_SHA256,
    canonical_path_eq,
    ensure_dir,
    object_sha,
    read_json,
    run_logged,
    sealed_path,
    sha256_file,
    sha256_text,
    utc_now,
    write_json,
)
from .protocol_io import chunk_plan_members, load_chunk_plan, load_protocol

PREFLIGHT_CHECKS = ("source_live", "pack_live", "protocol_live", "visual_live",
                    "members_live", "environment_live", "gpu_live")

WINDOWS_DUAL_REPORT = {"10.0.26100", "10.0.26200"}


def _next_index(directory: Path, prefix: str) -> int:
    directory = Path(directory)
    if not directory.is_dir():
        return 1
    return sum(1 for entry in directory.iterdir() if entry.name.startswith(prefix)) + 1


def _live_module_files() -> dict[str, str]:
    files = {}
    for path in sorted(MODULE_DIR.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        files[path.relative_to(MODULE_DIR).as_posix()] = sha256_file(path)
    return files


def source_live_check(run_root: Path, inputs_manifest: dict) -> dict:
    """Current source member set + per-file shas vs the sealed snapshot (single revision)."""
    from .verify_stage import _verify_sealed  # shared guard implementation

    live_files = _live_module_files()
    live_release = object_sha(live_files)
    recorded_release = (inputs_manifest.get("sealed_inputs", {}).get("source") or {}).get("source_release_sha256")
    try:
        evidence = _verify_sealed(Path(run_root), inputs_manifest)
        sealed_ok = evidence["failures"] == [] and evidence["module_drift"] == []
    except StateError as exc:
        return {"ok": False, "error": str(exc)[:400], "live_source_release_sha256": live_release}
    ok = sealed_ok and str(recorded_release) == live_release
    return {"ok": ok, "module_files": len(live_files), "checked": evidence["checked"],
            "failures": evidence["failures"], "module_drift": evidence["module_drift"],
            "live_source_release_sha256": live_release,
            "recorded_source_release_sha256": recorded_release}


def pack_live_check(run_root: Path, inputs_manifest: dict) -> dict:
    """Manifest/config file shas + a fresh original-``load_pack`` verification of all members."""
    run_root = Path(run_root)
    checks = {
        "manifest_file_sha": sha256_file(PACK_DIR / "pack_manifest_20261007.json") == PACK_MANIFEST_SHA256,
        "config_file_sha": sha256_file(PACK_DIR / "pack_config.json") == PACK_CONFIG_FILE_SHA256,
    }
    index = _next_index(run_root / "engineering", "runtime_preflight_pack_")
    run, receipt = pack_io.run_pack_runner(
        "verify", {"pack_dir": str(PACK_DIR)},
        work_dir=ensure_dir(run_root / "engineering" / f"runtime_preflight_pack_20261016_attempt{index}"),
        log_path=run_root / "logs" / f"runtime_preflight_pack_attempt{index}.log",
    )
    checks["pack_logical_sha"] = (
        receipt["pack_sha256"] == PACK_LOGICAL_SHA256
        == str(inputs_manifest["pack_verify"]["pack_sha256"]))
    checks["member_count"] = int(receipt["member_count"]) == PACK_EXPECTED_MEMBERS
    checks["final_yn_seeds"] = [int(s) for s in receipt["final_yn_seeds"]] == list(SEEDS)
    checks["threshold_repr"] = str(receipt["threshold_repr"]) == str(inputs_manifest["pack_verify"]["threshold_repr"])
    sealed_manifest = read_json(sealed_path(run_root, inputs_manifest, "pack_manifest"))
    sealed_member_shas = {rel: info["sha256"] for rel, info in sealed_manifest["members"].items()}
    checks["member_shas_vs_sealed"] = receipt["member_shas"] == sealed_member_shas
    return {"ok": all(checks.values()), "checks": checks, "seconds": run["seconds"],
            "runner_receipt": run["receipt"]}


def protocol_live_check(run_root: Path, inputs_manifest: dict) -> dict:
    protocol, file_sha, obj_sha = load_protocol()
    checks = {
        "file_sha": file_sha == PROTOCOL_FILE_SHA256 == str(inputs_manifest["protocol"]["file_sha256"]),
        "object_sha": obj_sha == str(inputs_manifest["protocol"]["object_sha256"]),
    }
    return {"ok": all(checks.values()), "checks": checks}


def visual_live_check(run_root: Path, inputs_manifest: dict) -> dict:
    run_root = Path(run_root)
    csv_sha = sha256_file(VISUAL_CSV)
    bridge_path = Path(str(inputs_manifest["visual_bridge"]["path"]))
    if not bridge_path.is_file():
        bridge_path = run_root / "inputs" / "visual_reuse_bridge_20261016.json"
    bridge = read_json(bridge_path)
    checks = {
        "visual_csv_sha": csv_sha == VISUAL_CSV_SHA256 == str(bridge["evidence"]["visual_csv_sha256"]),
        "bridge_file_sha": sha256_file(bridge_path) == str(inputs_manifest["visual_bridge"]["sha256"]),
        "v_official_json_sha": sha256_file(V_OFFICIAL_JSON) == V_OFFICIAL_JSON_SHA256,
    }
    return {"ok": all(checks.values()), "checks": checks}


def members_live_check(run_root: Path, inputs_manifest: dict) -> dict:
    members_path = Path(str(inputs_manifest["members_file"]))
    if not members_path.is_file():
        members_path = Path(run_root) / "inputs" / "members_20261016.json"
    identity = read_json(members_path)
    plan, plan_sha = load_chunk_plan()
    plan_names, _, _ = chunk_plan_members(plan)
    checks = {
        "members_file_sha": sha256_file(members_path) == str(inputs_manifest["members_file_sha256"]),
        "members_identity_sha": sha256_text(json.dumps(identity["members"], ensure_ascii=False)) == MEMBERS_SHA_EXPECTED,
        "member_count": int(identity["count"]) == TEST_COUNT == len(identity["records"]),
        "plan_file_sha": plan_sha == CHUNK_PLAN_SHA256,
        "member_order_vs_plan": [rec["file_name"] for rec in identity["records"]] == plan_names,
    }
    return {"ok": all(checks.values()), "checks": checks}


def _driver_of(nvidia_smi_line: str) -> tuple[str | None, str | None]:
    parts = [part.strip() for part in str(nvidia_smi_line).split(",")]
    return (parts[0], parts[1]) if len(parts) >= 2 else (None, None)


def _windows_pair(document: dict) -> tuple[str | None, str | None]:
    version = document.get("windows_version_getwindowsversion") or []
    kernel = ".".join(str(part) for part in list(version)[:3]) if version else None
    return (document.get("platform_version"), kernel)


def environment_live_check(run_root: Path, inputs_manifest: dict) -> dict:
    """A fresh env_probe under the task interpreter compared against the recorded record."""
    run_root = Path(run_root)
    recorded = read_json(run_root / "inputs" / "environment_20261016.json")
    index = _next_index(run_root / "engineering", "runtime_env_probe_")
    probe_path = run_root / "engineering" / f"runtime_env_probe_attempt{index}_20261016.json"
    ensure_dir(run_root / "logs")
    run = run_logged(
        [str(PYTHON_EXE), str(MODULE_DIR / "env_probe.py"), str(probe_path)],
        cwd=run_root / "logs",
        log_path=run_root / "logs" / f"runtime_env_probe_attempt{index}.log",
        pythonpath=str(MODULE_DIR.parents[1]),
    )
    if run["exit_code"] != 0 or not probe_path.is_file():
        return {"ok": False, "error": f"env probe failed: exit={run['exit_code']}"}
    live = read_json(probe_path)
    checks: dict[str, bool] = {
        "python_executable": (
            bool(live.get("python_executable")) and bool(recorded.get("python_executable"))
            and canonical_path_eq(live["python_executable"], recorded["python_executable"])),
    }
    for field in ("python", "torch", "ultralytics", "PIL", "numpy", "cv2", "transformers",
                  "cudnn_version", "cuda_runtime_version", "cuda_device_name"):
        checks[field] = (
            recorded.get(field) not in (None, "", "None")
            and live.get(field) not in (None, "", "None")
            and live[field] == recorded[field])
    recorded_driver = _driver_of(recorded.get("nvidia_smi", ""))
    live_driver = _driver_of(live.get("nvidia_smi", ""))
    checks["gpu_name_driver"] = all(recorded_driver) and all(live_driver) and live_driver == recorded_driver
    recorded_pair = _windows_pair(recorded)
    live_pair = _windows_pair(live)
    recorded_set = {value for value in recorded_pair if value}
    checks["windows_version_dual_report"] = (
        all(recorded_pair) and all(live_pair)
        and (live_pair == recorded_pair
             or (recorded_set <= WINDOWS_DUAL_REPORT and all(value in recorded_set for value in live_pair))))
    return {"ok": all(checks.values()), "checks": checks,
            "recorded_windows_pair": list(recorded_pair), "live_windows_pair": list(live_pair),
            "live_pip_check_exit": (live.get("pip_check") or {}).get("exit_code"),
            "recorded_pip_check_exit": (recorded.get("pip_check") or {}).get("exit_code"),
            "probe": str(probe_path), "probe_log": run["log"],
            "note": ("26100/26200 is the disclosed Windows dual report of the same OS; both values are "
                     "recorded. The recorded prepare-time pip check exited 2 (disclosed tooling stack) and "
                     "was separately re-checked at exit 0; pip exit is recorded, not gated.")}


def gpu_live_check(run_root: Path, inputs_manifest: dict) -> dict:
    """Current GPU model/driver and owner (Windows/WDDM occupier semantics)."""
    from .anchor_stage import _TOTAL_USED_MIB_CAP, classify_gpu_apps
    import subprocess

    recorded = read_json(Path(run_root) / "inputs" / "environment_20261016.json")
    try:
        gpu_query = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout.strip()
        apps_query = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"nvidia-smi query failed: {exc!r}"}
    fields = [field.strip() for field in gpu_query.splitlines()[0].split(",")]
    gpu_name, driver, memory_total, memory_used, utilization = fields[:5]
    used_mib = int(memory_used.split()[0])
    apps = classify_gpu_apps(apps_query.splitlines())
    recorded_name, recorded_driver = _driver_of(recorded.get("nvidia_smi", ""))
    checks = {
        "gpu_name": gpu_name == recorded_name == recorded.get("cuda_device_name"),
        "driver": driver == recorded_driver,
        "idle_no_material_occupier": not apps["material"],
        "used_below_cap": used_mib < _TOTAL_USED_MIB_CAP,
    }
    return {"ok": all(checks.values()), "checks": checks,
            "gpu": {"name": gpu_name, "driver": driver, "memory_total": memory_total,
                    "memory_used": memory_used, "utilization": utilization},
            "used_mib": used_mib, "gpu_query": gpu_query, "compute_apps_query": apps_query,
            "material_apps": apps["material"], "apps": apps["entries"]}


def run_runtime_preflight(run_root: Path, inputs_manifest: dict, *, device: int) -> dict:
    """Run every live check; refuse (StateError) before any worker if any fails."""
    run_root = Path(run_root)
    functions = {
        "source_live": source_live_check,
        "pack_live": pack_live_check,
        "protocol_live": protocol_live_check,
        "visual_live": visual_live_check,
        "members_live": members_live_check,
        "environment_live": environment_live_check,
        "gpu_live": gpu_live_check,
    }
    checks: dict = {}
    for name in PREFLIGHT_CHECKS:
        try:
            checks[name] = functions[name](run_root, inputs_manifest)
        except Exception as exc:  # noqa: BLE001
            checks[name] = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    failed = [name for name, entry in checks.items() if entry.get("ok") is not True]
    index = _next_index(run_root / "engineering", "runtime_preflight_20261016")
    receipt = {
        "schema_version": 1,
        "scope": f"{SCOPE}_runtime_preflight",
        "created_at_utc": utc_now(),
        "run_root": str(run_root),
        "device": int(device),
        "pass": not failed,
        "failed": failed,
        "checks": checks,
        "notes": [
            "Executed immediately before the formal score loop; refuses before ANY new worker starts.",
            "The pack is re-verified live through the original load_pack in an isolated pack-only process.",
            "Windows 26100/26200 dual report: the disclosed pair is accepted and both values recorded; "
            "other version changes are refused.",
            "GPU gate uses the documented Windows/WDDM semantics (graphics baseline is not an occupier).",
        ],
    }
    receipt["receipt_sha256"] = object_sha(receipt)
    out_path = run_root / "engineering" / f"runtime_preflight_20261016_attempt{index}.json"
    write_json(out_path, receipt, refuse_existing=True)
    if failed:
        raise StateError(f"runtime preflight failed before any worker start: {failed}; receipt={out_path}")
    return {"receipt": receipt, "path": str(out_path), "receipt_sha256": receipt["receipt_sha256"]}
