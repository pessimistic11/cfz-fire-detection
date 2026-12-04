"""验证全局排除索引与候选泄漏审计。"""
import csv
import sqlite3
import sys

import pytest
import yaml
from PIL import Image

sys.path.insert(0, ".")

from scripts.audit_blind_val_candidates import (
    AuditError,
    audit_candidates,
    validate_candidate_invariants,
)
from scripts.build_validation_exclusion_index import build_index


def make_gradient(path, descending=False):
    image = Image.new("L", (16, 16))
    pixels = []
    for _y in range(16):
        for x in range(16):
            pixels.append((15 - x if descending else x) * 16)
    image.putdata(pixels)
    image.convert("RGB").save(path)


def test_index_and_candidate_audit_detect_exact_and_allow_distinct(tmp_path):
    seen_dir = tmp_path / "seen"
    seen_dir.mkdir()
    seen = seen_dir / "seen.png"
    make_gradient(seen, descending=False)

    registry = tmp_path / "registry.yaml"
    registry.write_text(yaml.safe_dump({
        "sources": [{
            "id": "seen_source",
            "exclude_from_blind": True,
            "path_patterns": [str(seen_dir)],
        }]
    }), encoding="utf-8")
    index = tmp_path / "exclude.sqlite3"
    summary = build_index(registry, index, progress_every=1)
    assert summary["indexed_paths"] == 1
    assert summary["unique_sha256"] == 1

    exact = tmp_path / "exact.png"
    exact.write_bytes(seen.read_bytes())
    distinct = tmp_path / "distinct.png"
    make_gradient(distinct, descending=True)
    candidates = tmp_path / "candidates.csv"
    with candidates.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["candidate_id", "source_path", "notes"])
        writer.writeheader()
        writer.writerows([
            {"candidate_id": "exact", "source_path": str(exact), "notes": ""},
            {"candidate_id": "fresh", "source_path": str(distinct), "notes": ""},
        ])
    audited = tmp_path / "audited.csv"
    result = audit_candidates(candidates, index, audited, near_threshold=4)
    assert result["status_counts"]["rejected_external_exact"] == 1
    assert result["status_counts"]["eligible"] == 1
    rows = {row["candidate_id"]: row for row in csv.DictReader(
        audited.open(encoding="utf-8-sig", newline="")
    )}
    assert rows["exact"]["external_exact_source"] == "seen_source"
    assert rows["fresh"]["leakage_eligible"] == "1"

    connection = sqlite3.connect(index)
    assert connection.execute("SELECT COUNT(*) FROM errors").fetchone()[0] == 0
    connection.close()


def test_candidate_invariants_allow_normal_dev_path_patterns():
    validate_candidate_invariants([{
        "source_id": "normal-dev-source",
        "reserved_split": "dev",
        "path_patterns": "F:/AI/fire_project/datasets/fire_yolo/images",
    }])


def test_candidate_invariants_accept_complete_unprobed_lockbox_source():
    validate_candidate_invariants([
        {
            "source_id": "private-source",
            "family": family,
            "reserved_split": "lockbox",
            "lockbox_unranked": "true",
            "synthetic_aug": "false",
            "no_model_probing": "true",
            "path_patterns": f"D:/incoming/{family}",
        }
        for family in ("event-a", "event-b")
    ])


@pytest.mark.parametrize("other_split", ["", "dev"])
def test_candidate_invariants_reject_partial_lockbox_source(other_split):
    rows = [
        {
            "source_id": "mixed-source",
            "reserved_split": "lockbox",
            "lockbox_unranked": "true",
            "synthetic_aug": "false",
            "no_model_probing": "true",
        },
        {"source_id": "mixed-source", "reserved_split": other_split},
    ]
    with pytest.raises(AuditError, match="完整保留整个来源"):
        validate_candidate_invariants(rows)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("lockbox_unranked", "false", "lockbox_unranked=false"),
        ("synthetic_aug", "true", "synthetic_aug 必须显式为 false"),
        ("no_model_probing", "false", "no_model_probing=false"),
    ],
)
def test_candidate_invariants_require_lockbox_safety_declarations(field, value, message):
    row = {
        "source_id": "lock-source",
        "reserved_split": "lockbox",
        "lockbox_unranked": "true",
        "synthetic_aug": "false",
        "no_model_probing": "true",
    }
    row[field] = value
    with pytest.raises(AuditError, match=message):
        validate_candidate_invariants([row])
