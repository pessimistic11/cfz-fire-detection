"""Pytest wrapper: pure-logic checks always run; the prepared run's battery receipt is
verified when the env var F_BATTERY_RUN_ROOT is provided (set by the prepare stage)."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = MODULE_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.f_official_score_reuse_20261016.anchor_stage import evaluate_anchor  # noqa: E402
from scripts.f_official_score_reuse_20261016.protocol_io import validate_protocol  # noqa: E402
from scripts.f_official_score_reuse_20261016.common import InputError, PROTOCOL_PATH  # noqa: E402

THRESHOLD = float("0.15372359783699113")


def test_threshold_boundary() -> None:
    assert int(THRESHOLD >= THRESHOLD) == 1
    assert int(math.nextafter(THRESHOLD, -math.inf) >= THRESHOLD) == 0
    assert int(math.nextafter(THRESHOLD, math.inf) >= THRESHOLD) == 1


def test_anchor_gate() -> None:
    assert evaluate_anchor(per_seed_diffs={"a": 1e-6}, mean_worst=1e-6, visual_worst=1e-6,
                           fused_worst=1e-6, label_diffs=0)["pass"]
    assert not evaluate_anchor(per_seed_diffs={"a": 2e-6}, mean_worst=0.0, visual_worst=0.0,
                               fused_worst=0.0, label_diffs=0)["pass"]
    assert not evaluate_anchor(per_seed_diffs={"a": 0.0}, mean_worst=0.0, visual_worst=0.0,
                               fused_worst=0.0, label_diffs=1)["pass"]


def test_protocol_mutation_rejected() -> None:
    base = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    mutated = json.loads(json.dumps(base))
    mutated["arithmetic"]["threshold_decimal"] = "0.15"
    with pytest.raises(InputError):
        validate_protocol(mutated)
    validate_protocol(base)


def test_canonical_protocol_path_pin() -> None:
    """The book's CLI passes a repo-relative --protocol path; the pin must still fire."""
    from scripts.f_official_score_reuse_20261016 import protocol_io

    relative = Path(os.path.relpath(PROTOCOL_PATH, Path.cwd()))
    _, sha_abs, _ = protocol_io.load_protocol(PROTOCOL_PATH)
    _, sha_rel, _ = protocol_io.load_protocol(relative)
    assert sha_abs == sha_rel == protocol_io.PROTOCOL_FILE_SHA256
    assert protocol_io.canonical_path_eq(relative, PROTOCOL_PATH)
    saved = protocol_io.PROTOCOL_FILE_SHA256
    try:
        protocol_io.PROTOCOL_FILE_SHA256 = "0" * 64
        with pytest.raises(InputError):
            protocol_io.load_protocol(relative)
    finally:
        protocol_io.PROTOCOL_FILE_SHA256 = saved


def test_cli_parses() -> None:
    from scripts.f_official_score_reuse_20261016 import _parser

    args = _parser().parse_args(["verify", "--run-root", "x", "--stage", "inputs"])
    assert args.command == "verify" and args.stage == "inputs"
    args = _parser().parse_args(["package", "--run-root", "x", "--prepare-only"])
    assert args.prepare_only is True
    args = _parser().parse_args(["anchor", "--run-root", "x", "--reuse-prior", "P"])
    assert args.command == "anchor" and args.reuse_prior == "P"
    args = _parser().parse_args(["sourcediff", "--run-root", "x"])
    assert args.command == "sourcediff" and args.prior is None


def test_signoff_anchor_mapping() -> None:
    """The draft->signoff conversion maps the FILE sha into anchor.comparison_sha256 and
    retains the object sha under its own field (blocker A)."""
    from scripts.f_official_score_reuse_20261016.review_materials import signoff_anchor_from_draft

    draft = {"anchor": {"pass": True, "comparison_file_sha256": "f" * 64,
                        "comparison_object_sha256": "o" * 64,
                        "a31": {"x": 1}, "b17": {"y": 2}, "gates": {"z": 3}}}
    anchor = signoff_anchor_from_draft(draft)
    assert anchor["comparison_sha256"] == "f" * 64
    assert anchor["comparison_object_sha256"] == "o" * 64
    assert anchor["pass"] is True and anchor["a31"] == {"x": 1}


def test_preflight_seams_present() -> None:
    """Every runtime preflight check is addressable as a module-level seam (used by the
    battery's worker-count-zero negatives)."""
    from scripts.f_official_score_reuse_20261016 import preflight

    assert set(preflight.PREFLIGHT_CHECKS) == {
        "source_live", "pack_live", "protocol_live", "visual_live", "members_live",
        "environment_live", "gpu_live"}
    for name in preflight.PREFLIGHT_CHECKS:
        assert callable(getattr(preflight, f"{name}_check"))


def test_shard_validator_rejects_missing_receipt(tmp_path) -> None:
    """The unified validator refuses a shard attempt without a receipt (blocker C/D)."""
    from scripts.f_official_score_reuse_20261016.score_stage import _validate_shard_attempt

    shard = tmp_path / "scores" / "seed20260721" / "shard_00"
    attempt = shard / "attempt1_20261016"
    attempt.mkdir(parents=True)
    (attempt / "scores_raw.csv").write_text("file_name,score\na.jpg,0.5\n", encoding="utf-8")
    from scripts.f_official_score_reuse_20261016.common import StateError

    with pytest.raises(StateError):
        _validate_shard_attempt(
            shard, {"dir": "attempt1_20261016"},
            slice_meta={"name": "shard_00", "names": ["a.jpg"], "paths": [str(tmp_path / "a.jpg")],
                        "names_sha256": "n" * 64},
            identity_expected={"seed": 20260721, "shard": "shard_00"}, mode="verified")


def _environment_fixture() -> dict:
    return {
        "python": "3.11.0 pinned build", "python_executable": "F:/AI/fire_yolo/Scripts/python.exe",
        "torch": "2.11.0+cu128", "ultralytics": "8.4.78", "PIL": "12.2.0",
        "numpy": "2.4.4", "cv2": "4.13.0", "transformers": "4.57.6",
        "cudnn_version": 91900, "cuda_runtime_version": "12.8",
        "cuda_device_name": "NVIDIA GeForce RTX 4060 Laptop GPU",
        "nvidia_smi": "NVIDIA GeForce RTX 4060 Laptop GPU, 610.47, 8188 MiB",
        "platform_version": "10.0.26100", "windows_version_getwindowsversion": [10, 0, 26200],
    }


def _run_environment_fixture(tmp_path, monkeypatch, recorded: dict, live: dict) -> dict:
    """Run the real field checker with only the fresh probe process replaced; no GPU use."""
    from scripts.f_official_score_reuse_20261016 import preflight
    from scripts.f_official_score_reuse_20261016.common import write_json

    write_json(tmp_path / "inputs" / "environment_20261016.json", recorded)

    def fake_probe(command, **kwargs):
        write_json(Path(command[-1]), live)
        return {"exit_code": 0, "log": "CPU-test fresh probe fixture"}

    monkeypatch.setattr(preflight, "run_logged", fake_probe)
    return preflight.environment_live_check(tmp_path, {})


@pytest.mark.parametrize("field", [
    "python", "python_executable", "torch", "ultralytics", "PIL", "numpy", "cv2", "transformers",
    "cudnn_version", "cuda_runtime_version", "cuda_device_name", "nvidia_smi",
    "platform_version", "windows_version_getwindowsversion",
])
@pytest.mark.parametrize("mutation", ["changed", "missing_recorded", "missing_live"])
def test_real_environment_fields_refuse_drift(tmp_path, monkeypatch, field: str, mutation: str) -> None:
    recorded = _environment_fixture()
    live = _environment_fixture()
    if mutation == "changed":
        live[field] = [99, 0, 0] if field == "windows_version_getwindowsversion" else "DIFFERENT_VERSION"
    elif mutation == "missing_recorded":
        recorded.pop(field)
    else:
        live.pop(field)
    result = _run_environment_fixture(tmp_path, monkeypatch, recorded, live)
    assert result["ok"] is False, (field, mutation, result)


@pytest.mark.parametrize("dual_report", [False, True])
def test_real_environment_positive_control(tmp_path, monkeypatch, dual_report: bool) -> None:
    recorded = _environment_fixture()
    live = _environment_fixture()
    if dual_report:
        live["platform_version"] = "10.0.26200"
        live["windows_version_getwindowsversion"] = [10, 0, 26100]
    assert _run_environment_fixture(tmp_path, monkeypatch, recorded, live)["ok"] is True


@pytest.mark.parametrize("field,value", [("seed", 999), ("model_sha256", "0" * 64),
                                         ("members_sha256", "0" * 64)])
def test_scored_parent_identity_corruption_stops_without_worker(tmp_path, monkeypatch, field, value) -> None:
    """A correct SCORED receipt cannot promote a different parent identity to VERIFIED."""
    from scripts.f_official_score_reuse_20261016 import battery, score_stage
    from scripts.f_official_score_reuse_20261016.common import (
        StateError, ensure_dir, json_names_sha256, object_sha, read_json, write_json,
    )

    root, inputs_manifest = battery._fixture_run_root(tmp_path / "run")
    paths, members = battery._fixture_image_members(ensure_dir(tmp_path / "images"), ["probe.jpg"])
    meta = {"index": 0, "name": "shard_00", "names": ["probe.jpg"], "paths": paths,
            "names_sha256": json_names_sha256(["probe.jpg"])}
    calls = {"n": 0}
    monkeypatch.setattr(score_stage, "run_yn_worker", battery._make_fake_worker(calls, {"value": False}))
    kwargs = dict(seed=20260721, slice_meta=meta, g0_sha="g" * 64, device=0,
                  inputs_manifest=inputs_manifest, members_identity=members)
    score_stage.run_shard(root, **kwargs)
    shard = root / "scores" / "seed20260721" / "shard_00"
    receipt_path = shard / "attempt1_20261016" / "shard_receipt_20261016.json"
    receipt = read_json(receipt_path)
    receipt["state"] = "SCORED"
    receipt.pop("verified_at_utc", None)
    receipt["receipt_sha256"] = object_sha({k: v for k, v in receipt.items() if k != "receipt_sha256"})
    write_json(receipt_path, receipt)
    state = read_json(shard / "state.json")
    state["state"] = "SCORED"
    state["attempts"][0]["status"] = "SCORED"
    state["identity"][field] = value
    write_json(shard / "state.json", state)
    with pytest.raises(StateError, match="SCORED parent state identity"):
        score_stage.run_shard(root, **kwargs)
    stopped = read_json(shard / "state.json")
    assert stopped["state"] == stopped["attempts"][0]["status"] == "STALE"
    assert calls["n"] == 1
    assert not (shard / "attempt2_20261016").exists()
    assert read_json(receipt_path) == receipt


def test_battery_receipt_from_prepare() -> None:
    run_root = os.environ.get("F_BATTERY_RUN_ROOT")
    if not run_root:
        pytest.skip("F_BATTERY_RUN_ROOT not set (standalone pytest run)")
    receipt_path = Path(run_root) / "inputs" / "cpu_battery_receipt_20261016.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["pass"] is True
    for name, entry in receipt["cases"].items():
        assert entry["pass"] is True, name
