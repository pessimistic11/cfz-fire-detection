"""Tests for offline Qwen crop-verifier model resolution."""
import sys

sys.path.insert(0, ".")

from scripts.qwen2vl_verify_crops import batched, resolve_local_model


def test_batched_preserves_order():
    assert list(batched([1, 2, 3], 2)) == [[1, 2], [3]]


def test_resolve_local_model_finds_hf_snapshot(tmp_path):
    snapshot = (
        tmp_path / "models--Qwen--Qwen2-VL-2B-Instruct" /
        "snapshots" / "revision"
    )
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    assert resolve_local_model("Qwen/Qwen2-VL-2B-Instruct", tmp_path) == snapshot


def test_resolve_local_model_accepts_direct_path(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    assert resolve_local_model(str(model), tmp_path) == model
