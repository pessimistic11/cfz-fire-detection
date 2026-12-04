"""Shared identities, hashing, IO and state helpers for the F_official score-reuse run.

Conventions:
- ``object_sha`` here is the new module's canonical hash (compact JSON, ASCII, sorted keys).
  It is NOT used for the original pack logical hash: the pack is verified through the
  original ``predict.load_pack`` in an isolated pack-only interpreter (see ``pack_io``).
- Artifact writes refuse to overwrite existing paths unless a caller first renames a
  failure site; a small retry loop absorbs Windows ``os.replace`` transient locks.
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


SCOPE = "f_official_score_reuse_20261016"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODULE_DIR = Path(__file__).resolve().parent

PROTOCOL_PATH = PROJECT_ROOT / "configs" / "f_official_score_reuse_20261016" / "protocol_20261016.json"
PROTOCOL_FILE_SHA256 = "60f5d0e040cc68ff368dc3d4113797fce9511e91575a85be27e87b2c4b6762fe"
TASKBOOK_PATH = PROJECT_ROOT / "docs" / "coordination" / "F_official工程与正式推理完整任务书_20261016.md"
DEFAULT_RUN_ROOT = Path("F:/AI/fire_project/runs/competition_six_slots_20261016/F_official/attempt1_20261016")

PYTHON_EXE = Path("F:/AI/fire_yolo/Scripts/python.exe")

# ---- original pack (read-only; verified through the original load_pack) -----------------
PACK_DIR = Path("F:/AI/fire_project/dist/f1_candidate_delivery_20261007/cloud_results_20261008/recovered/runs/f1_candidate_delivery_20261007/accept/packs/F_official")
PACK_CODE_DIR = PACK_DIR / "code"
PACK_MANIFEST_SHA256 = "1e4a26a8ed58cd5c71114c2a35891c7bb3429da15606e088170bf716f8e53e5e"
PACK_CONFIG_FILE_SHA256 = "6d25cbd25373ec182f944a0c8981d63f49a6746568c8d3dbff4e724856b0dfb5"
PACK_LOGICAL_SHA256 = "4cf9928920a3ceac06c7bba13d918caa2b2e63c248fb9b0d750fee26d1e09bf1"
PACK_EXPECTED_MEMBERS = 28
PACK_CANDIDATE = "F_official"

SEEDS = (20260721, 20260722, 20260723)
YN_MODELS = (
    {"seed": 20260721, "rel": "models/FINAL_YN_seed20260721/last.pt",
     "sha256": "574fb528331906c29bac428e07863ff6cdd3117dadb28f63ae5939bdf6e19840"},
    {"seed": 20260722, "rel": "models/FINAL_YN_seed20260722/last.pt",
     "sha256": "c4a4f587fcfaf7871b8798c34e2823e24cf5de8c444f7afb55e3c2b812abf3ec"},
    {"seed": 20260723, "rel": "models/FINAL_YN_seed20260723/last.pt",
     "sha256": "03483e5ed11e25250a0c08277b78e34de034974aeb229c24ca96e6d9d9548326"},
)
VISUAL_MODEL_REL = "models/FINAL_VISUAL/last.pt"
VISUAL_MODEL_SHA256 = "ccfb5614a3b3629065370706f868bbc0632fdaa62f851c1a63e7561e7bb97b54"
VISION_WEIGHTS_REL = "vision_weights/model.safetensors"
VISION_WEIGHTS_SHA256 = "fcd690bc85ff3e26308b41467de7871b8a22dc5e28ca64f67cde13bee8dea215"

# ---- the single accepted visual probability source (reuse, no visual GPU recompute) -----
VISUAL_CSV = Path("F:/AI/fire_project/runs/competition_day_20261014/B_inference/formal_attempt1_20261014/final/predictions_20261014.csv")
VISUAL_CSV_SHA256 = "f2506df15b016a51393cb181d09dac58e041ba6ea3f699c19789800faa4012d9"
VISUAL_CSV_COLUMNS = ("file_name", "old_visual_score", "ext_visual_score", "c1_score", "threshold", "label")
VISUAL_RECEIPT = Path("F:/AI/fire_project/runs/competition_day_20261014/B_inference/formal_attempt1_20261014/final/merged_run_receipt_20261014.json")
VISUAL_RECEIPT_SHA256 = "a520aaca166d4450d3c433d7b17f7ab75a50eb45fc9e0f051142714bcd17a36c"
V_OFFICIAL_THRESHOLD_DECIMAL = "0.014730332884937525"
V_OFFICIAL_EXPECTED_POSITIVE = 1530
V_OFFICIAL_JSON = Path("F:/AI/fire_project/runs/competition_day_20261014/R_review/submission_ready_20261014/03_V_official_20261014.json")
V_OFFICIAL_JSON_SHA256 = "6b558cb93fcd0ea993d8093823ca31cc201a10c78bc96a04b5574492293e938b"

# ---- formal inputs (same 5313 official members as the frozen releases) ------------------
CHUNK_PLAN_PATH = Path("F:/AI/fire_project/runs/competition_day_20261014/A_engineering/chunk_plan_20261014.json")
CHUNK_PLAN_SHA256 = "939eb562e6e808b423df7991659e19579666c4bc231e0fc582ab7080856f75ee"
TEST_MANIFEST_PATH = Path("F:/AI/fire_project/runs/official_test_release_20261014/attempt1_20261014/test_manifest_20261014.json")
TEST_MANIFEST_SHA256 = "733ca129ac78a682fb3d32b1a284a96859e4990e03f449709c71e5ca1f5198b7"
TEST_IMAGES_ROOT = Path("F:/AI/火灾/数据集/算法1  测试集及结果提交说明/火情测试集图像")
TEST_COUNT = 5313
SHARD_SIZES = (512, 512, 512, 512, 512, 512, 512, 512, 512, 512, 193)
EXPECTED_SHARDS = 33
NAMES_SHA_EXPECTED = "a088c3eaf9d0fe161a8aeb5da9c374eb521bd26cd1e24bf373be345ce228180d"
MEMBERS_SHA_EXPECTED = "472f3047e118341cf5a5f390f6d8ed45087dcdb4259342ddc81d8017393e7372"

# ---- frozen arithmetic (the single numeric contract of this task) -----------------------
THRESHOLD_DECIMAL = "0.15372359783699113"
YN_SEED_MEAN_RULE = "sum([s21, s22, s23]) / 3.0"          # plain built-in sum, not fsum
FUSION_RULE = "(yn_mean + old_visual_score) / 2.0"         # plain mean, equal weights
COMPARISON_RULE = "int(F_score >= float(threshold_decimal))"

INFERENCE = {
    "imgsz": 640, "half": False, "conf": 0.001, "iou": 0.7, "max_det": 300,
    "augment": False, "rect": False, "batch": 16, "device": 0,
}

# ---- engineering anchors ----------------------------------------------------------------
A31_PLAN_PATH = Path("F:/AI/fire_project/runs/competition_day_20261014/A_engineering/chunk_plan_31_20261014.json")
A31_PLAN_SHA256 = "625b7805289fe36d8992094a9b0082a5cc427ccd81b2c3438fc6e9e05dceb818"
A31_VISUAL_CSV = Path("F:/AI/fire_project/runs/competition_day_20261014/B_inference/attempt4_20261014/merged31/predictions_20261014.csv")
A31_VISUAL_CSV_SHA256 = "de7ab71dda036339959b627184b3055324f43d2eb2ba86e526f8903880583bec"
A31_BATCH_GROUPS = (16, 15)
B17_POSITIVE, B17_NEGATIVE = 9, 8
B17_BATCH_GROUPS = (16, 1)
B17_RANK_SALT = "F17|"
FOLDS_CSV_PATH = PROJECT_ROOT / "data" / "n3_20260820" / "official1100_grouped_folds.csv"
FOLDS_CSV_SHA256 = "30b9510b4b0f81cf6a1bcdbf41cdc71374090a78d6965c4cbc24c0c7e6b3a55d"
TRAIN_IMAGES_FLAT_DIR = Path("F:/AI/fire_project/datasets/official_train_flat_20260922")

ANCHOR_TOLERANCE = 1e-6
ANCHOR_LABEL_DIFFERENCES = 0

# ---- prior (attempt1) anchor evidence, pinned by the independent G0 review 2026-10-16 ----
# The CPU repair revision reuses the 48-image GPU evidence under full SHA binding; no GPU
# re-run.  The pins below are exactly the values the reviewer independently verified.
PRIOR_ANCHOR_RUN_ROOT = Path("F:/AI/fire_project/runs/competition_six_slots_20261016/F_official/attempt1_20261016")
PRIOR_ANCHOR_PINS = {
    "comparison_file_sha256": "14696761d14a0f844ed6f4078e4db2e12238445f002c162cb9e4e0f88dc1af82",
    "comparison_object_sha256": "d656b6fbe340f4f8f5ec2e195289357d1acfaf1b6ae797614c351d9f9df6b0ec",
    "a31_receipt_file_sha256": "3cee85ab19e57dc374a11c74be32d0f6b09a5159ebe2eeb2635967ff8b3a397d",
    "a31_receipt_object_sha256": "1df2bfc5373f78688a549db7d852ca09eff47602e90a08e2be7c195d719c2b29",
    "b17_receipt_file_sha256": "63fc884fa8276d7c5b0e0d99657c07f966c77da84f8f25f578efee42a7c4c320",
    "b17_receipt_object_sha256": "d23a0c8b140339ba2bae548ea37786c8f6b30adee982ff548acc9e9de416b765",
    "gpu_preflight_file_sha256": "0ec7e084b631cd43b219f0abcf4d6d32629cebf759990dd44910e946e706b0b1",
}
# The numeric worker path (pack runner + pack wrappers + anchor selection + visual column +
# env probe): these files must be byte-identical to the prior sealed snapshot for the
# evidence reuse bridge to hold; the CPU repair touches none of them.
NUMERIC_PATH_FILES = ("pack_runner.py", "pack_io.py", "anchors.py", "visual_bridge.py", "env_probe.py")

# ---- previously submitted / known label maps (dedup at derive/G1) -----------------------
PREVIOUS_SUBMISSIONS = (
    {"candidate": "C1",
     "path": "F:/AI/fire_project/runs/competition_day_20261014/R_review/submission_ready_20261014/01_C1_20261014.json",
     "sha256": "18a4d7108705c4e18d4c7543c9d0e586c159a7ee8325127b676e54be826202ac",
     "submitted": True, "official_F1_displayed": "0.5239"},
    {"candidate": "V_external",
     "path": "F:/AI/fire_project/runs/competition_day_20261014/R_review/submission_ready_20261014/02_V_external_20261014.json",
     "sha256": "3839ea2a0ba931fd9ded3e663dc54b13c36d735dc5968edcd5613b4e7ad6b707",
     "submitted": True, "official_F1_displayed": "0.5204"},
    {"candidate": "V_official",
     "path": "F:/AI/fire_project/runs/competition_day_20261014/R_review/submission_ready_20261014/03_V_official_20261014.json",
     "sha256": "6b558cb93fcd0ea993d8093823ca31cc201a10c78bc96a04b5574492293e938b",
     "submitted": True, "official_F1_displayed": "0.5816"},
    {"candidate": "V_OR",
     "path": "F:/AI/fire_project/runs/competition_day_20261014/R_review/submission_ready_20261014/04_V_OR_20261014.json",
     "sha256": None, "submitted": False, "official_F1_displayed": None},
    {"candidate": "V_AND",
     "path": "F:/AI/fire_project/runs/competition_day_20261014/R_review/submission_ready_20261014/07_V_AND_20261014.json",
     "sha256": "ddf06b2193346b456afa3381ff2bc07f9bb3eaea65a9e6eb080f41fe7865cfda",
     "submitted": True, "official_F1_displayed": "0.5973"},
)

# conditional-benefit filter (engineering screening only; never for new threshold search)
CONDITIONAL_P_UPPER = 1295
CONDITIONAL_DO_NOT_RECOMMEND_AT = 3042

PACK_RUNNER = MODULE_DIR / "pack_runner.py"
SOURCE_RELEASE_NAME = "source_release_20261016.json"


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


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def canonical_bytes(document: Any) -> bytes:
    return json.dumps(document, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")


def object_sha(document: Any) -> str:
    return sha256_bytes(canonical_bytes(document))


def json_names_sha256(names: list[str]) -> str:
    """Original chunk-plan convention: sha256 of json.dumps(names, ensure_ascii=False)."""
    return sha256_text(json.dumps(names, ensure_ascii=False))


def json_members_sha256(members: list[list[str]]) -> str:
    """Original convention: sha256 of json.dumps([[name, sha256], ...], ensure_ascii=False)."""
    return sha256_text(json.dumps(members, ensure_ascii=False))


def canonical_path_eq(a: str | Path, b: str | Path) -> bool:
    """True when two caller-supplied path forms refer to the same absolute file.

    The CLI contract passes paths in whatever form the caller typed (the task-book
    command uses a repo-relative ``--protocol`` path), so identity checks against the
    frozen absolute constants must normalize both sides; a raw ``Path`` equality
    silently misses the relative form and would skip the guarding branch.
    """
    try:
        return Path(a).resolve() == Path(b).resolve()
    except OSError:
        return False


def sealed_path(run_root: str | Path, inputs_manifest: dict, label: str) -> Path:
    """Locate a sealed input copy: prefer its recorded path, fall back to the run root.

    Prepare seals each external input as ``<label>_<source file name>`` under
    ``inputs/sealed_20261016`` and records the absolute sealed path in the inputs
    manifest; the fallback keeps the lookup working if the run root itself was
    renamed (failure-site preservation) and only the sealed directory moved with it.
    """
    entry = inputs_manifest["sealed_inputs"][label]
    recorded = Path(str(entry["sealed"]))
    if recorded.is_file():
        return recorded
    fallback = Path(run_root) / "inputs" / "sealed_20261016" / recorded.name
    if fallback.is_file():
        return fallback
    raise StateError(f"sealed copy missing for {label}: {recorded} / {fallback}")


# --------------------------------------------------------------------------------------
# IO


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise InputError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str):
    raise InputError(f"non-finite JSON constant refused: {value}")


def read_json(path: str | Path) -> Any:
    text = Path(path).read_text(encoding="utf-8-sig")
    return json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)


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
        except PermissionError as exc:  # transient WinError 5/32 lock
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


def copy_bytes(src: str | Path, dst: str | Path, *, refuse_existing: bool = True) -> dict:
    src, dst = Path(src), Path(dst)
    if refuse_existing and dst.exists():
        raise StateError(f"refusing to overwrite existing copy: {dst}")
    ensure_dir(dst.parent)
    dst.write_bytes(src.read_bytes())
    return {"source": str(src), "copy": str(dst),
            "source_sha256": sha256_file(src), "copy_sha256": sha256_file(dst)}


# --------------------------------------------------------------------------------------
# subprocess helper (isolated child runs with checked exit codes)


def run_logged(
    command: list[str],
    *,
    cwd: str | Path,
    log_path: str | Path,
    env_extra: dict[str, str] | None = None,
    pythonpath: str | None = None,
    timeout: float | None = None,
) -> dict:
    log = Path(log_path)
    if log.exists():
        raise StateError(f"refusing to overwrite existing log: {log}")
    ensure_dir(log.parent)
    env = os.environ.copy()
    if pythonpath is not None:
        env["PYTHONPATH"] = pythonpath
    env["PYTHONIOENCODING"] = "utf-8"
    if env_extra:
        env.update(env_extra)
    started = time.perf_counter()
    with log.open("x", encoding="utf-8") as handle:
        handle.write("$ " + " ".join(command) + "\n")
        handle.write("$ cwd=" + str(cwd) + "\n")
        handle.write("$ PYTHONPATH=" + str(env.get("PYTHONPATH", "")) + "\n")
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


# --------------------------------------------------------------------------------------
# stage states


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


# --------------------------------------------------------------------------------------
# CPU self-test battery receipt


def recovery_battery_path(run_root: Path) -> Path:
    return Path(run_root) / "inputs" / "cpu_battery_receipt_20261016.json"
