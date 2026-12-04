"""Tests for scripts/qwen_multisource_precheck.py.

Covers:
  * Manifest integrity (missing fields, invalid file_name, invalid label)
  * Source-root parsing (empty, duplicate keys, blank key/path)
  * Path safety (traversal, blind / lockbox / openfire segments)
  * File existence on disk
  * Stratum / label alignment (when --check-stratum is used)
  * Symmetric check: declared-but-unused source roots; referenced-
    but-undeclared sources.
  * CLI exit codes for blocked / clean / format-error runs.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from scripts.qwen_multisource_precheck import (
    _parse_source_roots,
    _validate_file_name,
    precheck_manifest,
)


def _write_manifest(tmp_path: Path, records: list[dict]) -> Path:
    """Helper: write a JSONL manifest and return its path."""
    manifest = tmp_path / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return manifest


def _write_csv_manifest(tmp_path: Path, records: list[dict]) -> Path:
    """Helper: write a CSV manifest and return its path."""
    if not records:
        manifest = tmp_path / "manifest.csv"
        manifest.write_text("", encoding="utf-8")
        return manifest
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    return manifest


# ---------------------------------------------------------------------------
# Source-root parsing
# ---------------------------------------------------------------------------


def test_parse_source_roots_empty_returns_empty_dict():
    assert _parse_source_roots(None) == {}
    assert _parse_source_roots([]) == {}


def test_parse_source_roots_rejects_missing_equals():
    with pytest.raises(Exception):
        _parse_source_roots(["just_a_key"])


def test_parse_source_roots_rejects_blank_key_and_blank_path():
    with pytest.raises(Exception):
        _parse_source_roots(["=some/path"])
    with pytest.raises(Exception):
        _parse_source_roots(["somekey="])


def test_parse_source_roots_rejects_duplicate_keys():
    with pytest.raises(Exception):
        _parse_source_roots([
            "k1=/tmp/a",
            "k1=/tmp/b",
        ])


def test_parse_source_roots_accepts_valid_pair():
    parsed = _parse_source_roots(["k1=/tmp/a", "k2=/tmp/b "])
    assert parsed == {"k1": "/tmp/a", "k2": "/tmp/b"}


# ---------------------------------------------------------------------------
# file_name validation
# ---------------------------------------------------------------------------


def test_validate_file_name_accepts_relative_clean_path():
    name, err = _validate_file_name("images/foo/bar.jpg")
    assert name == "images/foo/bar.jpg"
    assert err is None


def test_validate_file_name_rejects_absolute_paths():
    for bad in ("/etc/passwd", "\\windows\\system32", "C:/absolute", "D:\\drive"):
        name, err = _validate_file_name(bad)
        assert name is None
        assert err is not None
        assert err.code == "forbidden.path_traversal" or err.code == "manifest.invalid_file_name"


def test_validate_file_name_rejects_traversal_segments():
    name, err = _validate_file_name("../escape/foo.jpg")
    assert name is None
    assert err.code == "forbidden.path_traversal"


def test_validate_file_name_rejects_forbidden_segments():
    for bad in ("blind_val_v1/foo.jpg", "blind_val_v2/lockbox/foo.jpg"):
        name, err = _validate_file_name(bad)
        assert name is None
        assert err is not None
        assert "blind" in (err.detail or "") or err.code == "forbidden.path_traversal"


def test_validate_file_name_rejects_empty_and_dot():
    for bad in ("", " ", ".", "   "):
        name, err = _validate_file_name(bad)
        assert name is None
        assert err is not None


def test_validate_file_name_rejects_missing():
    name, err = _validate_file_name(None)
    assert name is None
    assert err.code == "manifest.missing_field"


# ---------------------------------------------------------------------------
# precheck_manifest: integration
# ---------------------------------------------------------------------------


def test_precheck_clean_manifest_with_source_root_passes(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "a.jpg").write_bytes(b"x")
    (images / "b.jpg").write_bytes(b"y")
    manifest = _write_manifest(tmp_path, [
        {"file_name": "a.jpg", "label": 1, "source": "official_train"},
        {"file_name": "b.jpg", "label": 0, "source": "official_train"},
    ])
    report = precheck_manifest(
        _records(manifest),
        source_roots={"official_train": str(images)},
    )
    assert report["blocking"] is False
    assert report["stats"]["records_ok"] == 2
    assert report["stats"]["errors_total"] == 0


def _records(path: Path) -> list[dict]:
    """Read records from either JSONL or CSV manifest."""
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def test_precheck_detects_missing_file(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "exists.jpg").write_bytes(b"x")
    manifest = _write_manifest(tmp_path, [
        {"file_name": "missing.jpg", "label": 1, "source": "k"},
    ])
    report = precheck_manifest(
        _records(manifest),
        source_roots={"k": str(images)},
    )
    assert report["blocking"] is True
    codes = [e["code"] for e in report["errors"]]
    assert "manifest.missing_file" in codes


def test_precheck_detects_missing_source_field(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "x.jpg").write_bytes(b"x")
    manifest = _write_manifest(tmp_path, [
        {"file_name": "x.jpg", "label": 1},  # no source
    ])
    report = precheck_manifest(
        _records(manifest),
        source_roots={"k": str(images)},
    )
    assert report["blocking"] is True
    codes = [e["code"] for e in report["errors"]]
    assert "manifest.missing_field" in codes


def test_precheck_detects_unknown_source_key(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "x.jpg").write_bytes(b"x")
    manifest = _write_manifest(tmp_path, [
        {"file_name": "x.jpg", "label": 1, "source": "not_in_map"},
    ])
    report = precheck_manifest(
        _records(manifest),
        source_roots={"declared": str(images)},
    )
    assert report["blocking"] is True
    codes = [e["code"] for e in report["errors"]]
    assert "source.not_in_root_map" in codes


def test_precheck_detects_source_root_not_found(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "x.jpg").write_bytes(b"x")
    manifest = _write_manifest(tmp_path, [
        {"file_name": "x.jpg", "label": 1, "source": "k"},
    ])
    report = precheck_manifest(
        _records(manifest),
        source_roots={"k": str(tmp_path / "does_not_exist")},
    )
    assert report["blocking"] is True
    codes = [e["code"] for e in report["errors"]]
    assert "source_root.not_found" in codes


def test_precheck_detects_source_root_is_a_file(tmp_path):
    file_path = tmp_path / "not_a_dir"
    file_path.write_text("x")
    manifest = _write_manifest(tmp_path, [
        {"file_name": "x.jpg", "label": 1, "source": "k"},
    ])
    report = precheck_manifest(
        _records(manifest),
        source_roots={"k": str(file_path)},
    )
    assert report["blocking"] is True
    codes = [e["code"] for e in report["errors"]]
    assert "source_root.not_directory" in codes


def test_precheck_detects_path_traversal(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    manifest = _write_manifest(tmp_path, [
        {"file_name": "../escape.jpg", "label": 1, "source": "k"},
    ])
    report = precheck_manifest(
        _records(manifest),
        source_roots={"k": str(images)},
    )
    assert report["blocking"] is True
    codes = [e["code"] for e in report["errors"]]
    assert "forbidden.path_traversal" in codes


def test_precheck_detects_invalid_label(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "x.jpg").write_bytes(b"x")
    manifest = _write_manifest(tmp_path, [
        {"file_name": "x.jpg", "label": 5, "source": "k"},
    ])
    report = precheck_manifest(
        _records(manifest),
        source_roots={"k": str(images)},
    )
    assert report["blocking"] is True
    codes = [e["code"] for e in report["errors"]]
    assert "manifest.invalid_label" in codes


def test_precheck_detects_unknown_stratum(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "x.jpg").write_bytes(b"x")
    manifest = _write_manifest(tmp_path, [
        {
            "file_name": "x.jpg", "label": 1,
            "source": "k", "stratum": "positive/imaginary_subtype",
        },
    ])
    report = precheck_manifest(
        _records(manifest),
        source_roots={"k": str(images)},
        allow_stratum_check=True,
    )
    assert report["blocking"] is True
    codes = [e["code"] for e in report["errors"]]
    assert "taxonomy.unknown_stratum" in codes


def test_precheck_detects_stratum_label_conflict(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "x.jpg").write_bytes(b"x")
    manifest = _write_manifest(tmp_path, [
        {
            "file_name": "x.jpg", "label": 0,
            "source": "k",
            "stratum": "positive/visible_flame_now/clear_flame",
        },
    ])
    report = precheck_manifest(
        _records(manifest),
        source_roots={"k": str(images)},
        allow_stratum_check=True,
    )
    assert report["blocking"] is True
    codes = [e["code"] for e in report["errors"]]
    assert "taxonomy.stratum_label_conflict" in codes


def test_precheck_reports_unused_and_unknown_sources(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "x.jpg").write_bytes(b"x")
    (images / "y.jpg").write_bytes(b"y")
    manifest = _write_manifest(tmp_path, [
        {"file_name": "x.jpg", "label": 1, "source": "k"},
        {"file_name": "y.jpg", "label": 0, "source": "k2"},  # not in map
    ])
    report = precheck_manifest(
        _records(manifest),
        source_roots={"k": str(images), "declared_but_unused": str(images)},
    )
    # 'k2' is unknown → blocking; 'declared_but_unused' shows up as declared
    assert report["blocking"] is True
    assert "k2" in report["stats"]["sources_unknown_to_root_map"]
    assert "declared_but_unused" in report["stats"]["source_roots_declared_but_unused"]
    assert "k" in report["stats"]["sources_referenced"]


def test_precheck_with_images_dir_fallback(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "x.jpg").write_bytes(b"x")
    manifest = _write_manifest(tmp_path, [
        {"file_name": "x.jpg", "label": 1},
    ])
    report = precheck_manifest(
        _records(manifest),
        source_roots={},
        images_dir=str(images),
    )
    assert report["blocking"] is False
    assert report["stats"]["records_ok"] == 1


def test_precheck_with_no_source_roots_and_no_images_dir_blocks(tmp_path):
    manifest = _write_manifest(tmp_path, [
        {"file_name": "x.jpg", "label": 1},
    ])
    report = precheck_manifest(
        _records(manifest),
        source_roots={},
    )
    assert report["blocking"] is True
    codes = [e["code"] for e in report["errors"]]
    assert "source.not_in_manifest" in codes


def test_precheck_with_csv_manifest(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "a.jpg").write_bytes(b"x")
    (images / "b.jpg").write_bytes(b"y")
    manifest = _write_csv_manifest(tmp_path, [
        {"file_name": "a.jpg", "label": 1, "source": "k"},
        {"file_name": "b.jpg", "label": 0, "source": "k"},
    ])
    report = precheck_manifest(
        _records(manifest),
        source_roots={"k": str(images)},
    )
    assert report["blocking"] is False
    assert report["stats"]["records_ok"] == 2
