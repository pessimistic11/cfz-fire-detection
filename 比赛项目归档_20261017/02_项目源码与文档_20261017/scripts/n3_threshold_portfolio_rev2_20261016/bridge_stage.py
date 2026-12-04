"""Evidence reuse bridge: bind the frozen attempt1 raw/pixel/reload/recovery evidence to the
rev2 module and protocol, and record the reuse basis without pretending the evidence was
produced under rev2.

What is bound (origin sha256 re-hashed live, byte-identical copies kept under
``engineering/reused_from_attempt1_20261016/``):
- the 36 raw anchor score files (4 sets x {reference, bounded16, bounded8} x 3 seeds);
- the pixel-battery, reload/recovery extras, fold1 replay, batch-size diagnostics,
  old anchor comparison, old engineering verification, source revision receipt and the
  signed old engineering release (STOP - recorded as unchanged and still failing);
- the attempt1 environment record, for the critical-field comparison against the fresh
  attempt2 environment record (library versions, CUDA/cuDNN, GPU identity, precision
  profile and the ultralytics reference-file hashes - the numeric dependency check).

The bridge is written only after prepare+envprobe have produced the fresh rev2 records.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from .common import (
    BASE_STOP_RELEASE_SHA256,
    REUSE_SOURCE_RUN_ROOT,
    SCOPE,
    SEEDS,
    ensure_dir,
    object_sha,
    read_json,
    sha256_file,
    utc_now,
    write_json,
)
from .source_diff_stage import NUMERIC_IDENTICAL, SNAPSHOT_DIR

COPY_ARTIFACTS = {
    "preprocess_battery_20261016.json": "engineering/preprocess_battery_20261016.json",
    "oof_diagnostics_20261016.json": "engineering/oof_diagnostics_20261016.json",
    "oof_replay_20261016.json": "engineering/oof_replay_20261016.json",
    "pytest_receipt_20261016.json": "engineering/pytest_receipt_20261016.json",
    "batch_size_diagnostics_20261016.json": "engineering/batch_size_diagnostics_20261016.json",
    "anchor_comparison_20261016.json": "engineering/anchor_comparison_20261016.json",
    "verify_receipt_engineering_20261016.json": "engineering/verify_receipt_engineering_20261016.json",
    "extras_receipt.json": "engineering/anchor/extras_20261016/extras_receipt.json",
    "revision_receipt_20261016.json": "inputs/source_revision_20261016/revision_receipt_20261016.json",
    "engineering_release_20261016.json": "release/engineering_release_20261016.json",
    "anchor_plan_20261016.json": "engineering/anchor_plan_20261016.json",
    "environment_attempt1_20261016.json": "engineering/environment_20261016.json",
}

ANCHOR_MODES = ("reference", "bounded16", "bounded8")
ANCHOR_SETS = ("A", "B", "C", "D")

CRITICAL_ENV_KEYS = (
    "interpreter.python_version",
    "interpreter.platform",
    "libraries",
    "gpu.name",
    "gpu.capability",
    "gpu.device_count",
    "gpu.cudnn_version",
    "applied_precision_profile",
    "ultralytics_reference_files",
    "precision_flags_at_report_time",
)


def _critical_env(doc: dict) -> dict:
    extracted = {}
    for key in CRITICAL_ENV_KEYS:
        head, _, tail = key.partition(".")
        if tail:
            value = doc.get(head, {}).get(tail) if isinstance(doc.get(head), dict) else None
        else:
            value = doc.get(head)
        extracted[key] = value
    return extracted


def build_bridge(run_root: Path, *, write: bool = True) -> dict:
    run_root = Path(run_root)
    reused_dir = run_root / "engineering" / "reused_from_attempt1_20261016"
    engineering = run_root / "engineering"

    # ---- artifact copies (byte-identical)
    copied = {}
    for copy_name, relative in COPY_ARTIFACTS.items():
        origin = REUSE_SOURCE_RUN_ROOT / relative
        if not origin.is_file():
            raise FileNotFoundError(f"origin evidence missing: {origin}")
        origin_sha = sha256_file(origin)
        target = reused_dir / copy_name
        copy_sha = None
        if write:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if sha256_file(target) != origin_sha:
                    raise RuntimeError(f"reused copy drifted from origin: {target}")
            else:
                shutil.copyfile(origin, target)
            copy_sha = sha256_file(target)
        elif target.is_file():
            copy_sha = sha256_file(target)
        copied[copy_name] = {
            "origin": str(origin),
            "origin_sha256": origin_sha,
            "copy": str(target),
            "copy_sha256": copy_sha,
            "equal": copy_sha == origin_sha,
        }

    # ---- raw anchor files (copies keep attempt2 evidence self-contained)
    raw_anchor = {}
    for set_id in ANCHOR_SETS:
        for mode in ANCHOR_MODES:
            for seed in SEEDS:
                relative = f"engineering/anchor/runs/{set_id}/{mode}__seed{seed}/scores_20261016.jsonl"
                origin = REUSE_SOURCE_RUN_ROOT / relative
                if not origin.is_file():
                    raise FileNotFoundError(f"raw anchor file missing: {origin}")
                origin_sha = sha256_file(origin)
                copy_name = f"anchor_raw/{set_id}/{mode}__seed{seed}/scores_20261016.jsonl"
                target = reused_dir / copy_name
                copy_sha = None
                if write:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if target.exists():
                        if sha256_file(target) != origin_sha:
                            raise RuntimeError(f"raw anchor copy drifted: {target}")
                    else:
                        shutil.copyfile(origin, target)
                    copy_sha = sha256_file(target)
                elif target.is_file():
                    copy_sha = sha256_file(target)
                raw_anchor[f"{set_id}/{mode}__seed{seed}"] = {
                    "origin": str(origin),
                    "origin_sha256": origin_sha,
                    "copy": str(target),
                    "copy_sha256": copy_sha,
                    "equal": copy_sha == origin_sha,
                }

    # ---- numeric dependency identity (sealed final vs rev2) + old STOP immutability
    numeric = {}
    for name in NUMERIC_IDENTICAL:
        old_sha = sha256_file(SNAPSHOT_DIR / name)
        new_sha = sha256_file(Path(__file__).resolve().parent / name)
        numeric[name] = {"sealed_final": old_sha, "rev2": new_sha, "byte_identical": old_sha == new_sha}
    numeric_ok = all(entry["byte_identical"] for entry in numeric.values())

    old_release_sha = sha256_file(REUSE_SOURCE_RUN_ROOT / "release" / "engineering_release_20261016.json")
    old_release_doc = read_json(REUSE_SOURCE_RUN_ROOT / "release" / "engineering_release_20261016.json")

    # ---- environment critical-field comparison (attempt1 vs fresh attempt2)
    old_env = read_json(REUSE_SOURCE_RUN_ROOT / "engineering" / "environment_20261016.json")
    new_env = read_json(run_root / "engineering" / "environment_20261016.json")
    old_critical = _critical_env(old_env)
    new_critical = _critical_env(new_env)
    env_diffs = {
        key: {"attempt1": old_critical[key], "attempt2": new_critical[key]}
        for key in CRITICAL_ENV_KEYS
        if old_critical[key] != new_critical[key]
    }
    env_reuse_valid = not env_diffs

    pass_value = bool(
        numeric_ok
        and env_reuse_valid
        and old_release_sha == BASE_STOP_RELEASE_SHA256
        and all(entry["equal"] for entry in copied.values())
        and all(entry["equal"] for entry in raw_anchor.values())
    )
    bridge = {
        "schema_version": 1,
        "scope": f"{SCOPE}_evidence_reuse_bridge",
        "created_at_utc": utc_now(),
        "reuse_source_run_root": str(REUSE_SOURCE_RUN_ROOT),
        "reused_dir": str(reused_dir),
        "artifact_copies": copied,
        "raw_anchor_files": dict(sorted(raw_anchor.items())),
        "raw_anchor_files_count": len(raw_anchor),
        "numeric_dependency_identity": numeric,
        "numeric_files_byte_identical": numeric_ok,
        "old_stop_release": {
            "sha256": old_release_sha,
            "expected": BASE_STOP_RELEASE_SHA256,
            "unchanged": old_release_sha == BASE_STOP_RELEASE_SHA256,
            "still_stop": old_release_doc.get("pass") is not True or old_release_doc.get("allow_formal_scoring") is not True,
        },
        "environment_comparison": {
            "attempt1_env_sha256": old_env["environment_sha256"],
            "attempt2_env_sha256": new_env["environment_sha256"],
            "critical_fields": list(CRITICAL_ENV_KEYS),
            "differences": env_diffs,
            "env_reuse_valid": env_reuse_valid,
        },
        "reuse_statement": (
            "The raw anchor scores and the pixel/reload/recovery/replay evidence were produced in "
            "attempt1_20261016 under the base protocol and base final source. Under rev2 they are explicitly "
            "REUSED and re-evaluated; they were not re-produced under the rev2 protocol. Justification: the "
            "numeric/engine files are byte-identical to the sealed final source (see numeric_dependency_identity), "
            "the environment critical fields are identical, and the old STOP release is unchanged."
        ),
        "no_falsification_statement": (
            "Nothing here re-labels attempt1 evidence as rev2 evidence: the bridge records origin paths and "
            "sha256 values for both sides, and the old engineering release remains failed by design."
        ),
        "pass": pass_value,
    }
    bridge["bridge_sha256"] = object_sha({key: value for key, value in bridge.items() if key != "bridge_sha256"})
    if write:
        write_json(ensure_dir(engineering) / "evidence_reuse_bridge_20261016.json", bridge)
    return bridge


def run_bridge(run_root: Path) -> dict:
    return build_bridge(run_root, write=True)
