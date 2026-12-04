import json
import zipfile
from pathlib import Path

from scripts.cloud.ascend910b_env_probe import (
    discover_model_dirs,
    inspect_model_dir,
    version_is_at_least,
)
from scripts.cloud.build_ascend910b_smoke_bundle import BUNDLE_FILES, build_bundle


def test_inspect_model_dir_requires_config_processor_tokenizer_and_weights(tmp_path: Path):
    model = tmp_path / "model"
    model.mkdir()
    for name in ("config.json", "preprocessor_config.json", "tokenizer_config.json"):
        (model / name).write_text("{}", encoding="utf-8")
    (model / "model-00001-of-00002.safetensors").write_bytes(b"weights")

    report = inspect_model_dir(model)

    assert report["ready"] is True
    assert report["weight_file_count"] == 1
    assert report["weight_bytes"] == 7


def test_discover_model_dirs_checks_standard_hf_snapshot(tmp_path: Path):
    snapshot = (
        tmp_path
        / "models--Qwen--Qwen2-VL-2B-Instruct"
        / "snapshots"
        / "abc123"
    )
    snapshot.mkdir(parents=True)

    assert snapshot in discover_model_dirs("", [tmp_path])


def test_version_is_at_least_handles_short_and_qualified_versions():
    assert version_is_at_least("4.49.0", "4.45.0") is True
    assert version_is_at_least("4.45", "4.45.0") is True
    assert version_is_at_least("4.44.2.dev0", "4.45.0") is False
    assert version_is_at_least("0.4.0", "0.10.0") is False


def test_build_bundle_has_manifest_and_no_model_weights(tmp_path: Path):
    repo = tmp_path / "repo"
    for relative in BUNDLE_FILES:
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((relative + "\n").encode("utf-8"))
    output = tmp_path / "bundle.zip"

    result = build_bundle(repo, output)

    assert result["ok"] is True
    with zipfile.ZipFile(output) as archive:
        manifest = json.loads(archive.read("BUNDLE_MANIFEST.json"))
        assert manifest["model_weights_included"] is False
        assert manifest["formal_training_data_included"] is False
        assert set(BUNDLE_FILES).issubset(archive.namelist())
        assert not any(name.endswith(".safetensors") for name in archive.namelist())
