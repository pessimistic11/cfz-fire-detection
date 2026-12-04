"""Test the freeze_candidate helper: snapshot YAML preserves all fields."""
import sys
import tempfile
from pathlib import Path
import yaml

sys.path.insert(0, ".")
from scripts.freeze_candidate import freeze_from_yaml


def _write_yaml(p: Path, data: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))


def test_freeze_preserves_models_and_threshold():
    with tempfile.TemporaryDirectory() as td:
        cands = Path(td) / "candidates.yaml"
        out_dir = Path(td) / "frozen"
        _write_yaml(cands, {
            "candidates": [{
                "name": "fusion6nano_conf007",
                "mode": "ensemble",
                "threshold": 0.07,
                "tag": "main_baseline",
                "models": [
                    {"name": "a", "path": "/p/a.pt", "weight": 0.5},
                    {"name": "b", "path": "/p/b.pt", "weight": 0.5},
                ],
                "images_dir": "/should/be/stripped",
                "device": "0",
            }],
        })
        out = freeze_from_yaml(cands, "fusion6nano_conf007",
                               intended_use="unit test",
                               eval_pool="blind_val_v1_dev",
                               output_dir=out_dir)
        snap = yaml.safe_load(out.read_text())
    assert snap["name"] == "fusion6nano_conf007"  # source key is `name`, not `candidate`
    assert snap["mode"] == "ensemble"
    assert snap["threshold"] == 0.07
    assert len(snap["models"]) == 2
    assert snap["models"][0]["path"] == "/p/a.pt"
    # Factory config keys must NOT survive.
    assert "images_dir" not in snap
    assert "device" not in snap
    # Freeze metadata IS there.
    assert snap["intended_use"] == "unit test"
    assert snap["eval_pool"] == "blind_val_v1_dev"
    assert "frozen_at" in snap


def test_freeze_missing_candidate_raises():
    with tempfile.TemporaryDirectory() as td:
        cands = Path(td) / "candidates.yaml"
        out_dir = Path(td) / "frozen"
        _write_yaml(cands, {"candidates": [{"name": "other", "mode": "single",
                                            "threshold": 0.5, "model": "/p/x.pt"}]})
        try:
            freeze_from_yaml(cands, "nonexistent", intended_use="x",
                             eval_pool="blind_val_v1_dev", output_dir=out_dir)
        except SystemExit:
            return
    raise AssertionError("expected SystemExit for missing candidate")


def test_freeze_filename_format():
    with tempfile.TemporaryDirectory() as td:
        cands = Path(td) / "c.yaml"
        out_dir = Path(td) / "f"
        _write_yaml(cands, {"candidates": [{
            "name": "ab_cd-ef.0", "mode": "single",
            "threshold": 0.5, "model": "/p/x.pt"}]})
        out = freeze_from_yaml(cands, "ab_cd-ef.0",
                               intended_use="x", eval_pool="blind_val_v1_dev",
                               output_dir=out_dir)
    assert out.name.endswith("_ab_cd-ef.0.yaml")
    assert out.name[:8].isdigit()  # YYYYMMDD_


if __name__ == "__main__":
    test_freeze_preserves_models_and_threshold()
    test_freeze_missing_candidate_raises()
    test_freeze_filename_format()
    print("all tests passed")
