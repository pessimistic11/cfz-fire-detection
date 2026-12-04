"""Tests for project artifact inventory and provenance checks."""
import hashlib
import sys

sys.path.insert(0, ".")

from scripts.audit_project_artifacts import (
    candidate_artifacts,
    fleet_artifacts,
    sha256_file,
)


def test_candidate_artifacts_collect_triggered_slice_paths():
    candidate = {
        "name": "main",
        "mode": "triggered_slice",
        "models": [{"name": "a", "path": "a.pt", "weight": 1.0}],
        "trigger_model": "trigger.pt",
        "slice_model": "slice.pt",
    }
    got = dict(candidate_artifacts(candidate))
    assert got["candidate:main:model:a"] == "a.pt"
    assert got["candidate:main:trigger_model"] == "trigger.pt"
    assert got["candidate:main:slice_model"] == "slice.pt"


def test_candidate_artifacts_collect_saved_vlm_predictions():
    candidate = {
        "candidate": "vlm",
        "mode": "qwen2_vl",
        "predictions_path": "predictions.json",
    }
    assert list(candidate_artifacts(candidate)) == [
        ("candidate:vlm:predictions", "predictions.json")
    ]


def test_fleet_artifacts_marks_only_primary_artifact_required():
    fleet = {
        "models": [{"id": "m", "artifact": "best.pt", "training_args": "args.yaml"}]
    }
    assert list(fleet_artifacts(fleet)) == [
        ("fleet:m:artifact", "best.pt", True),
        ("fleet:m:training_args", "args.yaml", False),
    ]


def test_sha256_file(tmp_path):
    path = tmp_path / "artifact.bin"
    path.write_bytes(b"fire-project")
    assert sha256_file(path) == hashlib.sha256(b"fire-project").hexdigest()
