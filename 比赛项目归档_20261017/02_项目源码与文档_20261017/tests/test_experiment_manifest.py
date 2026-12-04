import json

from scripts.experiment_manifest import artifact_identity, build_experiment_manifest, sha256_file


def test_artifact_identity_hashes_small_file(tmp_path):
    artifact = tmp_path / "manifest.jsonl"
    artifact.write_text('{"label": 1}\n', encoding="utf-8")

    identity = artifact_identity(artifact)

    assert identity["exists"] is True
    assert identity["hash_status"] == "complete"
    assert identity["sha256"] == sha256_file(artifact)


def test_artifact_identity_skips_large_file_without_opt_in(tmp_path):
    artifact = tmp_path / "weights.bin"
    artifact.write_bytes(b"123456")

    identity = artifact_identity(artifact, large_file_threshold=4)

    assert identity["sha256"] is None
    assert identity["hash_status"] == "skipped_large_file"


def test_directory_identity_is_deterministic(tmp_path):
    (tmp_path / "b.txt").write_text("b", encoding="utf-8")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")

    first = artifact_identity(tmp_path)
    second = artifact_identity(tmp_path)

    assert first["identity_sha256"] == second["identity_sha256"]
    assert [item["relative_path"] for item in first["files"]] == ["a.txt", "b.txt"]


def test_build_experiment_manifest_is_json_serializable(tmp_path):
    artifact = tmp_path / "data.txt"
    artifact.write_text("data", encoding="utf-8")

    manifest = build_experiment_manifest(
        kind="unit_test",
        artifacts={"data": artifact},
        parameters={"seed": 7},
    )

    assert manifest["kind"] == "unit_test"
    assert manifest["parameters"] == {"seed": 7}
    json.dumps(manifest)
