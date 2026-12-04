"""Shared identities, hashing, IO and state helpers for the N3 three-threshold run.

Conventions used everywhere in this package:
- ``object_sha`` is ``sha256`` over canonical JSON (ASCII, sorted keys, compact separators).
- Artifact writes refuse to overwrite an existing path unless the caller renames the
  failure site first; a small retry loop absorbs Windows ``os.replace`` transient locks.
- Every receipt carries the identity hashes (protocol / source / environment / models /
  input members / configured microbatch / global_same_shapes / precision profile) that
  it was produced under, so later stages can refuse mismatched caches.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any


class InputError(RuntimeError):
    """A declared input, identity hash or contract value does not match."""


class StateError(RuntimeError):
    """A stage/state transition is not allowed or a receipt is inconsistent."""


SCOPE = "n3_threshold_portfolio_rev2_20261016"

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROTOCOL_PATH = PROJECT_ROOT / "configs" / "n3_threshold_portfolio_rev2_20261016" / "protocol_rev2_20261016.json"
PLAN_PATH = PROJECT_ROOT / "docs" / "coordination" / "N3工程数值偏差复核与rev2继续执行指示_20261016.md"
DEFAULT_RUN_ROOT = Path("F:/AI/fire_project/runs/n3_threshold_submission_20261016/attempt3_g0fix_rev2_20261016")

# ---- rev2 continuation (2026-10-16 coordinator revision; base artifacts stay frozen in attempt1)
REV2_PROTOCOL_FILE_SHA256 = "444c0d82ab7e424405342e9ddb841c9e439b74321dca2dd5ca2c3cad0eef3da1"
REUSE_SOURCE_RUN_ROOT = Path("F:/AI/fire_project/runs/n3_threshold_submission_20261016/attempt1_20261016")
OLD_PLAN_PATH = PROJECT_ROOT / "docs" / "coordination" / "N3三阈值正式推理与提交执行计划_20261016.md"
OLD_PROTOCOL_PATH = PROJECT_ROOT / "configs" / "n3_threshold_portfolio_20261016" / "protocol_20261016.json"
BASE_PROTOCOL_FILE_SHA256 = "9eb2ef3c7051508fdc9e536cb53b1fa50433d5ad1ef26f70bad1abe30b489ec1"
BASE_STOP_RELEASE_SHA256 = "06c25fbc4d82c27487f2d5740fdeee12e6bac3380364b096f2a7b5f5ee13b9c5"
COORDINATOR_RECHECK_PATH = Path("F:/AI/fire_project/reviews/n3_engineering_continuation_20261016/attempt1_20261016/independent_numeric_recheck_20261016.json")
COORDINATOR_RECHECK_SHA256 = "1ff7ec35a50f3347056af7fbc65ad18705680aee57375fc52326a5c2257710e5"
SINGLE_SEED_TOLERANCE = 2e-6
ENSEMBLE_TOLERANCE = 1e-6

PYTHON_EXE = Path("F:/AI/fire_yolo/Scripts/python.exe")

THRESHOLD_IDS = ("N3_BASE", "N3_LOW", "N3_HIGH")
THRESHOLD_DECIMALS = {
    "N3_BASE": "0.03267567345",
    "N3_LOW": "0.016337836725",
    "N3_HIGH": "0.06535134690",
}
SUBMISSION_ORDER = ("N3_BASE", "N3_LOW", "N3_HIGH")

SEEDS = (20260721, 20260722, 20260723)

MODELS = (
    {
        "seed": 20260721,
        "path": str(PROJECT_ROOT / "models" / "n3_final" / "seed20260721.pt"),
        "sha256": "b055b0b008f2331f376061adc10f8c65594787d085ab93bf6a3ebc2372c3745b",
    },
    {
        "seed": 20260722,
        "path": str(PROJECT_ROOT / "models" / "n3_final" / "seed20260722.pt"),
        "sha256": "842b084d6a443e437df45c304eed903327a59001af84426c426de6a104ef8b59",
    },
    {
        "seed": 20260723,
        "path": str(PROJECT_ROOT / "models" / "n3_final" / "seed20260723.pt"),
        "sha256": "957b9c5a4c4584029ee6f0b0ba0f9b50f12490e0c802a63ae494743b4aff14d9",
    },
)

MICROBATCH_DEFAULT = 16
MICROBATCH_ALTERNATIVE = 8
SHARD_SIZE = 512
SHARD_COUNT = 11
TEST_COUNT = 5313

IMGSZ = 640
CONF = 0.001
IOU = 0.7
MAX_DET = 300
DEVICE_DEFAULT = "0"

PRECISION_PROFILE = "fp32:torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False;half=False;no_amp_no_bf16_no_fp16_no_tensorrt"

CHUNK_PLAN_PATH = Path("F:/AI/fire_project/runs/competition_day_20261014/A_engineering/chunk_plan_20261014.json")
CHUNK_PLAN_SHA256 = "939eb562e6e808b423df7991659e19579666c4bc231e0fc582ab7080856f75ee"

TEST_MANIFEST_PATH = Path("F:/AI/fire_project/runs/official_test_release_20261014/attempt1_20261014/test_manifest_20261014.json")
TEST_MANIFEST_SHA256 = "733ca129ac78a682fb3d32b1a284a96859e4990e03f449709c71e5ca1f5198b7"
TEST_IMAGES_ROOT = Path("F:/AI/火灾/数据集/算法1  测试集及结果提交说明/火情测试集图像")

OOF_CSV_PATH = Path("F:/AI/fire_project/c_drive_archive_20260830/runs/n3_20260820/recovered/extracted/n3_runs_20260820/calibration/pooled_oof_predictions.csv")
OOF_CSV_SHA256 = "dcecd4abb0adf8ea61d521d63317dc43d5824665a6a1baa65d5d0c2943bf88d0"

FOLDS_CSV_PATH = PROJECT_ROOT / "data" / "n3_20260820" / "official1100_grouped_folds.csv"
FOLDS_CSV_SHA256 = "30b9510b4b0f81cf6a1bcdbf41cdc71374090a78d6965c4cbc24c0c7e6b3a55d"
TRAIN_IMAGES_FLAT_DIR = Path("F:/AI/fire_project/datasets/official_train_flat_20260922")

N3_ARCHIVE_ROOT = Path("F:/AI/fire_project/c_drive_archive_20260830/runs/n3_20260820/recovered/extracted/n3_runs_20260820")

PREVIOUS_SUBMISSION_READY_DIR = Path("F:/AI/fire_project/runs/competition_day_20261014/R_review/submission_ready_20261014")
PREVIOUS_SUBMISSIONS = (
    {
        "candidate": "C1",
        "path": str(PREVIOUS_SUBMISSION_READY_DIR / "01_C1_20261014.json"),
        "sha256": "18a4d7108705c4e18d4c7543c9d0e586c159a7ee8325127b676e54be826202ac",
        "positive": 1831,
    },
    {
        "candidate": "V_official",
        "path": str(PREVIOUS_SUBMISSION_READY_DIR / "03_V_official_20261014.json"),
        "sha256": "6b558cb93fcd0ea993d8093823ca31cc201a10c78bc96a04b5574492293e938b",
        "positive": 1530,
    },
    {
        "candidate": "V_external",
        "path": str(PREVIOUS_SUBMISSION_READY_DIR / "02_V_external_20261014.json"),
        "sha256": "3839ea2a0ba931fd9ded3e663dc54b13c36d735dc5968edcd5613b4e7ad6b707",
        "positive": 1825,
    },
)

REPLAY_TOOL_MODULE = "scripts.school_selection.diagnose_yolo_replay"


# --------------------------------------------------------------------------------------
# hashing


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_bytes(document: Any) -> bytes:
    return json.dumps(document, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")


def object_sha(document: Any) -> str:
    return sha256_bytes(canonical_bytes(document))


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


# --------------------------------------------------------------------------------------
# IO


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_text(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def _replace_with_retry(src: Path, dst: Path, attempts: int = 12) -> None:
    last_exc: OSError | None = None
    for _ in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError as exc:  # WinError 5 / 32 transient lock (antivirus, indexer)
            last_exc = exc
            time.sleep(0.2)
    raise StateError(f"could not atomically replace {dst}: {last_exc}")


def write_text_atomic(path: str | Path, text: str) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    _replace_with_retry(tmp, target)
    return target


def write_json(path: str | Path, document: Any, *, indent: int = 1, refuse_existing: bool = False) -> Path:
    target = Path(path)
    if refuse_existing and target.exists():
        raise StateError(f"refusing to overwrite existing artifact: {target}")
    text = json.dumps(document, ensure_ascii=False, indent=indent, sort_keys=False) + "\n"
    return write_text_atomic(target, text)


def write_jsonl_atomic(path: str | Path, rows: list[dict]) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    tmp = target.with_name(target.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    _replace_with_retry(tmp, target)
    return target


def read_jsonl(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise StateError(f"invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise StateError(f"JSONL row at {path}:{line_number} is not an object")
            rows.append(row)
    return rows


# --------------------------------------------------------------------------------------
# subprocess helper (all child runs are isolated processes with checked exit codes)


def run_logged(
    command: list[str],
    *,
    cwd: str | Path,
    log_path: str | Path,
    env_extra: dict[str, str] | None = None,
    timeout: float | None = None,
) -> dict:
    log = Path(log_path)
    if log.exists():
        raise StateError(f"refusing to overwrite existing log: {log}")
    ensure_dir(log.parent)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT)
    env["PYTHONIOENCODING"] = "utf-8"
    if env_extra:
        env.update(env_extra)
    started = time.perf_counter()
    with log.open("x", encoding="utf-8") as handle:
        handle.write("$ " + " ".join(command) + "\n")
        handle.flush()
        completed = subprocess.run(
            command,
            cwd=str(cwd),
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
    seconds = time.perf_counter() - started
    return {
        "command": command,
        "cwd": str(cwd),
        "exit_code": completed.returncode,
        "seconds": seconds,
        "log": str(log),
        "log_sha256": sha256_file(log),
    }


def stage_state_path(run_root: Path, stage: str) -> Path:
    return Path(run_root) / "state" / f"state_{stage}_20261016.json"


def write_stage_state(run_root: Path, stage: str, state: str, detail: dict | None = None) -> Path:
    payload = {
        "schema_version": 1,
        "scope": f"{SCOPE}_state_{stage}",
        "stage": stage,
        "state": state,
        "written_at_utc": utc_now(),
        "detail": detail or {},
    }
    return write_json(stage_state_path(run_root, stage), payload)


def read_stage_state(run_root: Path, stage: str) -> dict:
    path = stage_state_path(run_root, stage)
    if not path.is_file():
        raise StateError(f"stage state missing: {path}")
    return read_json(path)


# stage progression guards ---------------------------------------------------------------


SCORE_STATES = ("RUNNING", "SCORED", "VERIFIED")
DERIVE_STATES = ("RUNNING", "DERIVED", "ACCEPTED_EVIDENCE_COMPLETE")

REQUIRED_STAGES_BY_COMMAND = {
    "score": ("inputs",),
    "derive": ("merged",),
    "accept": ("candidates",),
    "package": ("candidates", "acceptance"),
}
