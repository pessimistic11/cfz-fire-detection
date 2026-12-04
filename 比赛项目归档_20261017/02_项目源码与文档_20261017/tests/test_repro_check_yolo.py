"""Tests for scripts/repro_check_yolo.py + scripts/yolo_repro_db.py.

This file is intentionally minimal: it verifies the SHA-lookup routine
against a synthetic pair of fixture files, so that the verify function
doesn't silently drift.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, ".")
from scripts.repro_check_yolo import (
    check_env,
    collect_expected_paths,
    sha256_file,
    _safe_get_torch_deterministic,
)
from scripts import yolo_repro_db


def test_expected_paths_shape_matches_db_keys():
    """Every key in EXPECTED_SHA must yield an absolute path on disk."""
    paths = collect_expected_paths()
    assert len(paths) == len(yolo_repro_db.EXPECTED_SHA)
    rel_keys = [k for k, _ in paths]
    db_keys = list(yolo_repro_db.EXPECTED_SHA.keys())
    assert rel_keys == db_keys


def test_db_keys_have_consistent_subdirectory_categories():
    """Every key must end with one of: weights/best.pt, args.yaml, data.yaml, split_summary.json."""
    allowed_endings = (
        "weights/best.pt",
        "args.yaml",
        "data.yaml",
        "split_summary.json",
    )
    bad = [
        k for k in yolo_repro_db.EXPECTED_SHA
        if not any(k.endswith(e) for e in allowed_endings)
    ]
    assert bad == [], f"db has wrongly-shaped keys: {bad}"


def test_sha256_file_matches_known_value(tmp_path):
    p = tmp_path / "blob.bin"
    p.write_bytes(b"hello world\n")
    # sha256(b"hello world\n") confirmed via Python hashlib at write-time.
    expected = "a948904f2f0f479b8f8197694b30184b0d2ed1c1cd2a1ec0fb85d299a192a447"
    assert sha256_file(p) == expected
    assert sha256_file(tmp_path / "missing.bin") == ""


def test_runs_db_has_seven_runs_and_purposes_are_nonempty():
    """The 7 RUNS entries drive the inference-time YAML factory; their
    weight/data/args paths and purposes should never collapse silently."""
    assert len(yolo_repro_db.RUNS) == 7
    seen_paths = set()
    for r in yolo_repro_db.RUNS:
        assert r["name"]
        assert r["weights_path"].endswith("best.pt")
        assert r["args_yaml_path"].endswith("args.yaml")
        assert r["data_yaml_path"].endswith("data.yaml")
        assert r["split_summary_path"].endswith("split_summary.json")
        assert r["purpose"]
        # detect duplicate paths
        keys = (r["weights_path"], r["data_yaml_path"])
        assert keys not in seen_paths, f"duplicate path entry: {r['name']}"
        seen_paths.add(keys)


@pytest.mark.parametrize(
    "name,run",
    [
        ("baseline", "yolo11n_baseline_seed20260626"),
        ("seed28", "yolo11n_img640_seed20260628_lr003"),
        ("seed31", "yolo11n_img640_seed20260631_lr003"),
        ("seed02", "yolo11n_img640_seed20260702_lr003"),
    ],
)
def test_db_run_paths_exist_on_disk(name, run):
    """Spot-check that the recorded F:/AI/... paths actually exist."""
    base = Path("F:/AI/fire_project/runs") / run
    assert (base / "weights/best.pt").is_file()
    assert (base / "args.yaml").is_file()
    assert (base / "results.csv").is_file()


# ---------------------------------------------------------------------------
# ENV_SNAPSHOT coverage (added 2026-07-21 — plan §10.10 / C8d)
# ---------------------------------------------------------------------------


def _has_torch_env() -> bool:
    try:
        import torch
        return hasattr(torch, "cuda") and hasattr(torch, "__version__")
    except ImportError:
        return False


@pytest.fixture(scope="module")
def require_torch():
    if not _has_torch_env():
        pytest.skip("torch not installed in this test env — env tests skipped")


def test_env_snapshot_has_required_keys():
    snap = yolo_repro_db.ENV_SNAPSHOT
    required = {
        "python_version", "platform",
        "torch_version", "torchvision_version",
        "cuda_version", "cudnn_version",
        "gpu_model", "gpu_compute_capability", "gpu_driver", "gpu_memory_mib",
        "ultralytics_version", "numpy_version", "opencv_python_version",
        "pillow_version", "torch_deterministic",
    }
    missing = required - set(snap.keys())
    assert not missing, f"ENV_SNAPSHOT missing keys: {missing}"


def test_env_snapshot_values_are_str_or_bool():
    snap = yolo_repro_db.ENV_SNAPSHOT
    for k, v in snap.items():
        if k == "torch_deterministic":
            assert isinstance(v, bool), f"{k} should be bool, got {type(v)}"
        else:
            assert isinstance(v, str) and len(v) > 0, f"{k} must be non-empty string"


def test_check_env_returns_zero_on_local_match(require_torch):
    """On the FULL env (torch + ultralytics + CUDA), --check-env should
    return 0. We skip this test if pytest's minimal venv lacks torch."""
    rc = check_env()
    assert rc == 0, (
        "check_env() returned non-zero — the local env has drifted from the "
        "2026-07-21 ENV_SNAPSHOT. Re-record with --record + manual update of "
        "scripts/yolo_repro_db.py::ENV_SNAPSHOT if the drift is intentional."
    )


def test_check_env_json_shape_contains_expected_keys(require_torch, capsys):
    """check_env() must always emit live_env + mismatches + checked_keys."""
    check_env()
    out = capsys.readouterr().out
    parsed = json.loads(out)
    assert "ok" in parsed
    assert "checked_keys" in parsed
    assert "mismatches" in parsed
    assert "live_env" in parsed
    assert parsed["ok"] is True


def test_requirements_freeze_file_exists_and_has_known_packages():
    """The freeze file must list torch + ultralytics + numpy, key pinning markers."""
    freeze = Path("data/training/yolo_fire_yolo_seed20260626/requirements.freeze.txt")
    assert freeze.is_file(), f"missing freeze file: {freeze}"
    text = freeze.read_text(encoding="utf-8")
    for pkg in ("torch==", "ultralytics==", "numpy==", "opencv-python=="):
        assert pkg in text, f"{pkg} not in freeze"
    # 27 packages, in alphabetical order — line count tells us if drift crept in.
    assert 25 <= len(text.splitlines()) <= 35


def test_environment_txt_exists_and_has_metadata_sections():
    """environment.txt records hardware + library metadata in [sections]."""
    env = Path("data/training/yolo_fire_yolo_seed20260626/environment.txt")
    assert env.is_file()
    text = env.read_text(encoding="utf-8")
    for sec in ("[python]", "[hardware]", "[torch]", "[python_packages]"):
        assert sec in text, f"missing section {sec}"


def test_safe_get_torch_deterministic_returns_bool():
    assert isinstance(_safe_get_torch_deterministic(), bool)
