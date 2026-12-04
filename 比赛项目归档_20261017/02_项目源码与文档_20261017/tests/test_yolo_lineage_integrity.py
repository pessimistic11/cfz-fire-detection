from __future__ import annotations

import builtins
import csv
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


FORBIDDEN_IMPORTS = ("torch", "ultralytics", "transformers", "safetensors", "PIL", "Pillow")


def _write_policy(tmp_path: Path, **overrides: object) -> Path:
    repo = tmp_path / "repo"
    fleet = repo / "configs" / "MODEL_FLEET.yaml"
    candidate = repo / "configs" / "candidates_val.yaml"
    frozen = repo / "configs" / "frozen_candidates" / "frozen_a.yaml"
    repro = repo / "scripts" / "yolo_repro_db.py"
    for path in (fleet, candidate, frozen, repro):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"name: {path.stem}\n", encoding="utf-8")

    dev = tmp_path / "dev" / "images"
    dev.mkdir(parents=True)
    image = dev / "listed.jpg"
    image.write_bytes(b"image")
    labels = tmp_path / "dev" / "labels"
    labels.mkdir()
    (labels / "listed.txt").write_text("must-not-read", encoding="utf-8")

    policy: dict[str, object] = {
        "repo_root": str(repo),
        "allowed_roots": [str(repo), str(tmp_path)],
        "forbidden_segments": ["blind_val_v1", "lockbox", "openfire"],
        "inputs": {
            "files": [str(fleet), str(candidate)],
            "globs": [str(frozen)],
        },
        "yolo_repro_db": str(repro),
        "historical_weight_files": [],
        "fixed_official_dev_root": str(dev),
        "fixed_official_dev_images": [str(image)],
        "dfire_control": {"status": "not_available", "reason": "dfire_not_available"},
        "indoor_holdout": {"status": "not_available", "reason": "indoor_holdout_not_built"},
    }
    policy.update(overrides)
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy), encoding="utf-8")
    return path


def _load(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _item(document: dict[str, object], logical_id: str) -> dict[str, object]:
    items = document["items"]
    assert isinstance(items, list)
    return next(row for row in items if row["logical_id"] == logical_id)


def test_snapshot_records_protected_repo_files_via_safety_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy_path = _write_policy(tmp_path)
    policy = _load(policy_path)
    fleet = Path(policy["inputs"]["files"][0])  # type: ignore[index]
    fleet.write_text("path: F:/secret/blind_val_v1/images\n", encoding="utf-8")

    import scripts.snapshot_yolo_lineage_integrity as integrity

    guarded: list[str] = []
    real_guard = integrity.guard_path

    def recording_guard(raw, **kwargs):
        guarded.append(str(raw))
        return real_guard(raw, **kwargs)

    monkeypatch.setattr(integrity, "guard_path", recording_guard)
    opened: list[str] = []
    real_open = builtins.open

    def recording_open(file, *args, **kwargs):
        opened.append(str(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", recording_open)
    out = tmp_path / "snapshot.json"
    integrity.snapshot(policy_path, out)
    document = _load(out)
    row = _item(document, "model_fleet")
    # New contract: when the body contains a forbidden token, the row
    # uses status='token_refused' (not 'present') and no file_unchanged
    # is recorded.
    assert row["status"] == "token_refused"
    assert row["size"] is None
    assert row["sha256"] is None
    assert "blind_val_v1" in str(row["reason"])
    assert str(fleet) not in str(row["reason"])
    assert str(fleet) in guarded
    opened_normalized = {path.replace("\\", "/") for path in opened}
    assert str(policy["fixed_official_dev_images"][0]).replace("\\", "/") in opened_normalized  # type: ignore[index]
    assert not any("labels" in path.split("/") for path in opened_normalized)


def test_snapshot_includes_declared_historical_weight_artifacts_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    declared = tmp_path / "fleet" / "declared.pt"
    undeclared = tmp_path / "fleet" / "undeclared.pt"
    declared.parent.mkdir()
    declared.write_bytes(b"declared")
    undeclared.write_bytes(b"undeclared")
    forbidden = tmp_path / "fleet" / "blind_val_v1_attacker" / "best.pt"
    policy_path = _write_policy(
        tmp_path,
        historical_weight_files=[str(declared), str(forbidden)],
    )

    import scripts.snapshot_yolo_lineage_integrity as integrity

    real_open = builtins.open

    def refusing_open(file, *args, **kwargs):
        if "blind_val_v1" in str(file):
            pytest.fail("forbidden historical path must not be opened")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", refusing_open)
    out = tmp_path / "snapshot.json"
    integrity.snapshot(policy_path, out)
    document = _load(out)
    # Rows whose spelling contains the forbidden token MUST NOT echo the
    # path / raw / display field.  Look up by status='forbidden' instead.
    forbidden_rows = [
        row for row in document["items"]
        if isinstance(row, dict) and row.get("status") == "forbidden"
    ]
    assert len(forbidden_rows) >= 1
    forbidden_row = forbidden_rows[0]
    assert forbidden_row["forbidden_token"] == "blind_val_v1"
    assert forbidden_row["size"] is None
    assert forbidden_row["sha256"] is None
    assert "path" not in forbidden_row
    # The declared (non-forbidden) historical weight must still be present.
    declared_rows = [row for row in document["items"] if row.get("path") == str(declared).replace("\\", "/")]
    assert declared_rows, "declared historical weight must be recorded"
    assert declared_rows[0]["status"] == "present"
    # The undeclared file must not have been discovered.
    assert not any(row.get("path") == str(undeclared).replace("\\", "/") for row in document["items"])


def test_snapshot_generated_at_excluded_from_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = _write_policy(tmp_path)
    import scripts.snapshot_yolo_lineage_integrity as integrity

    timestamps = iter(("2026-07-24T00:00:00Z", "2026-07-25T00:00:00Z"))
    monkeypatch.setattr(integrity, "_generated_at", lambda: next(timestamps))
    first = integrity.snapshot(policy, tmp_path / "first.json")
    second = integrity.snapshot(policy, tmp_path / "second.json")
    assert first == second
    assert _load(tmp_path / "first.json")["generated_at"] != _load(tmp_path / "second.json")["generated_at"]


def test_snapshot_csv_columns_exact(tmp_path: Path) -> None:
    policy = _write_policy(tmp_path)
    import scripts.snapshot_yolo_lineage_integrity as integrity

    before = tmp_path / "before.json"
    after = tmp_path / "after.json"
    integrity.snapshot(policy, before)
    integrity.snapshot(policy, after)
    with before.with_name("before.items.csv").open(newline="", encoding="utf-8") as handle:
        assert next(csv.reader(handle)) == ["logical_id", "kind", "status", "size", "sha256"]
    comparison = tmp_path / "comparison.json"
    integrity.compare(before, after, comparison)
    with comparison.with_name("comparison.compare.csv").open(newline="", encoding="utf-8") as handle:
        assert next(csv.reader(handle)) == [
            "logical_id", "parent_rel", "kind", "status", "size_before", "size_after",
            "sha256_before", "sha256_after",
        ]


def test_snapshot_status_kind_classification(tmp_path: Path) -> None:
    policy = _load(_write_policy(tmp_path))
    existing = tmp_path / "repo" / "existing.pt"
    existing.write_bytes(b"x")
    missing = tmp_path / "repo" / "missing.pt"
    outside = tmp_path.parent / "outside.pt"
    outside.write_bytes(b"outside")
    policy["historical_weight_files"] = [str(existing), str(missing), str(outside)]
    policy["allowed_roots"] = [str(tmp_path / "repo"), str(tmp_path / "dev")]
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(policy), encoding="utf-8")

    import scripts.snapshot_yolo_lineage_integrity as integrity
    out = tmp_path / "snapshot.json"
    integrity.snapshot(policy_path, out)
    rows = {row["path"]: row for row in _load(out)["items"] if "path" in row}
    assert rows[existing.as_posix()]["status"] == "present"
    assert rows[missing.as_posix()]["status"] == "missing"
    assert rows[outside.as_posix()]["status"] == "outside_allowed_root"


def test_snapshot_tampered_run_dir_detected_by_compare(tmp_path: Path) -> None:
    weight = tmp_path / "repo" / "runs" / "r1" / "weights" / "best.pt"
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b"before")
    policy = _write_policy(tmp_path, historical_weight_files=[str(weight)])
    import scripts.snapshot_yolo_lineage_integrity as integrity

    before = tmp_path / "before.json"
    after = tmp_path / "after.json"
    integrity.snapshot(policy, before)
    weight.write_bytes(b"after-tamper")
    integrity.snapshot(policy, after)
    output = tmp_path / "diff.json"
    assert integrity.compare(before, after, output) >= 1
    with output.with_name("diff.compare.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    row = next(row for row in rows if row["logical_id"].startswith("historical_weight:"))
    assert row["status"] == "changed"


def test_snapshot_unavailable_pools_never_touch_filesystem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy_path = _write_policy(tmp_path)
    import scripts.snapshot_yolo_lineage_integrity as integrity

    real_lstat = os.lstat
    real_open = builtins.open
    forbidden_pool_markers = ("indoor", "dfire")

    def fail_scandir(path):
        pytest.fail(f"os.scandir must never run: {path!r}")

    def guarded_lstat(path, *args, **kwargs):
        if any(marker in str(path).lower() for marker in forbidden_pool_markers):
            pytest.fail("unavailable pool must not be lstatted")
        return real_lstat(path, *args, **kwargs)

    def guarded_open(file, *args, **kwargs):
        if any(marker in str(file).lower() for marker in forbidden_pool_markers):
            pytest.fail("unavailable pool must not be opened")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(os, "scandir", fail_scandir)
    monkeypatch.setattr(os, "lstat", guarded_lstat)
    monkeypatch.setattr(builtins, "open", guarded_open)
    out = tmp_path / "snapshot.json"
    integrity.snapshot(policy_path, out)
    doc = _load(out)
    for logical_id in ("indoor_holdout", "dfire_control"):
        row = _item(doc, logical_id)
        assert row["status"] == "not_available"
        assert row["size"] is None and row["sha256"] is None
        assert row["reason"]
    assert _item(doc, "fixed_official_dev_root")["status"] == "measured"


def test_compare_does_not_require_repo_files_to_exist(tmp_path: Path) -> None:
    policy = _load(_write_policy(tmp_path))
    missing = tmp_path / "repo" / "configs" / "candidate_missing.yaml"
    policy["inputs"]["files"].append(str(missing))  # type: ignore[index]
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    import scripts.snapshot_yolo_lineage_integrity as integrity

    before = tmp_path / "before.json"
    after = tmp_path / "after.json"
    integrity.snapshot(policy_path, before)
    integrity.snapshot(policy_path, after)
    output = tmp_path / "compare.json"
    integrity.compare(before, after, output)
    with output.with_name("compare.compare.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    row = next(row for row in rows if row["status"] == "missing_in_both")
    assert row["status"] == "missing_in_both"


def test_snapshot_does_not_load_pt_or_labels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    policy = _write_policy(tmp_path)
    module_path = _ROOT / "scripts" / "snapshot_yolo_lineage_integrity.py"
    before = set(sys.modules)
    real_import = builtins.__import__

    def sentry(name, *args, **kwargs):
        if name.split(".")[0] in FORBIDDEN_IMPORTS:
            pytest.fail(f"forbidden import attempted: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", sentry)
    spec = importlib.util.spec_from_file_location("snapshot_integrity_sentry", module_path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.snapshot(policy, tmp_path / "snapshot.json")
    newly_loaded = set(sys.modules) - before
    assert not any(name.split(".")[0] in FORBIDDEN_IMPORTS for name in newly_loaded)


def test_snapshot_forbidden_status_row_does_not_leak_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A candidate model path whose spelling contains 'blind_val_v1' must
    be emitted as status='forbidden' with size=null, sha256=null, and
    MUST NOT include the raw 'path' / 'raw' / 'display' spelling in JSON.
    The forbidden token is the only path-like artifact in the row.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    fleet_dir = repo / "configs"
    fleet_dir.mkdir()
    fleet = fleet_dir / "MODEL_FLEET.yaml"
    fleet.write_text("name: fleet\n", encoding="utf-8")

    # Use a name that passes ``compute_protected_repo_files``'s
    # 'candidate' / MODEL_FLEET filter, but whose spelling contains the
    # forbidden token.  ``tmp_path`` already carries the host's drive
    # letter so the resulting spelling is an absolute local-drive path
    # with a real separator after the colon; that is what triggers
    # :class:`ForbiddenPathRefused` (not the drive-relative refusal).
    forbidden_dir = tmp_path / "blind_val_v1_subset"
    forbidden_dir.mkdir(parents=True, exist_ok=True)
    candidate_with_token = forbidden_dir / "candidate_best.yaml"
    candidate_with_token.write_text("name: x\n", encoding="utf-8")

    policy: dict[str, object] = {
        "repo_root": str(repo),
        "allowed_roots": [str(repo), str(tmp_path / "dev")],
        "forbidden_segments": ["blind_val_v1"],
        "inputs": {"files": [str(fleet), str(candidate_with_token)], "globs": []},
        "yolo_repro_db": str(repo / "scripts" / "yolo_repro_db.py"),
        "historical_weight_files": [],
        "fixed_official_dev_root": "",
        "fixed_official_dev_images": [],
        "dfire_control": {"status": "not_available", "reason": "x"},
        "indoor_holdout": {"status": "not_available", "reason": "x"},
    }
    (repo / "scripts").mkdir(exist_ok=True)
    (repo / "scripts" / "yolo_repro_db.py").write_text("# empty\n", encoding="utf-8")
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(policy), encoding="utf-8")

    import scripts.snapshot_yolo_lineage_integrity as integrity

    out = tmp_path / "snapshot.json"
    integrity.snapshot(policy_path, out)
    document = _load(out)
    raw = out.read_text(encoding="utf-8")
    forbidden_rows = [
        row for row in document["items"]
        if isinstance(row, dict) and row.get("status") == "forbidden"
    ]
    assert len(forbidden_rows) >= 1
    row = forbidden_rows[0]
    assert row["size"] is None
    assert row["sha256"] is None
    assert "path" not in row
    assert "raw" not in row
    assert "display" not in row
    token = row.get("forbidden_token")
    assert token == "blind_val_v1"
    # The forbidden token must be the only path-like artifact in JSON;
    # the original spelling must not be recoverable.
    lowered = raw.lower()
    assert "blind_val_v1" in lowered
    # Original full spelling should not be present.
    assert "blind_val_v1_subset" not in raw
    assert "F:/AI/blind_val_v1_subset" not in raw
    # The forbidden token is allowed; the wider directory subtree (with
    # any spelling beyond the bare token) must not appear in the document.


def test_snapshot_size_sha_nullified_when_token_in_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A non-weight file whose body contains 'blind_val_v1' must be
    recorded with status 'token_refused' (or 'present_token_refused'),
    size=null, sha256=null.  Crucially, the SHA must NOT have been
    computed against the body — confirming no side-channel via
    hash-of-secret.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    fleet_dir = repo / "configs"
    fleet_dir.mkdir()
    fleet = fleet_dir / "MODEL_FLEET.yaml"
    fleet.write_text("name: fleet\n", encoding="utf-8")

    # Plain text file (a config / enum file) inside an allowed root, but
    # whose body contains the forbidden token.  The path does NOT
    # contain the token — only the body does.
    secret_body = repo / "configs" / "candidate_notes.yaml"
    body_text = "# audit notes: never link this to blind_val_v1\nname: x\n"
    secret_body.write_text(body_text, encoding="utf-8")

    policy: dict[str, object] = {
        "repo_root": str(repo),
        "allowed_roots": [str(repo)],
        "forbidden_segments": ["blind_val_v1"],
        "inputs": {"files": [str(fleet), str(secret_body)], "globs": []},
        "yolo_repro_db": str(repo / "scripts" / "yolo_repro_db.py"),
        "historical_weight_files": [],
        "fixed_official_dev_root": "",
        "fixed_official_dev_images": [],
        "dfire_control": {"status": "not_available", "reason": "x"},
        "indoor_holdout": {"status": "not_available", "reason": "x"},
    }
    (repo / "scripts").mkdir(exist_ok=True)
    (repo / "scripts" / "yolo_repro_db.py").write_text("# empty\n", encoding="utf-8")
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(policy), encoding="utf-8")

    import scripts.snapshot_yolo_lineage_integrity as integrity

    # Spy on hashlib.sha256 so we can detect whether the body of the
    # token-bearing file was ever streamed through sha256.
    sha_calls: list[tuple[str, int]] = []
    real_sha256 = integrity.hashlib.sha256

    class _RecordingDigest:
        def __init__(self, label: str) -> None:
            self.label = label
            self._digest = real_sha256()
            self.bytes_seen = 0

        def update(self, block: object) -> None:
            if isinstance(block, (bytes, bytearray)):
                self.bytes_seen += len(block)
            self._digest.update(block)

        def hexdigest(self) -> str:
            sha_calls.append((self.label, self.bytes_seen))
            return self._digest.hexdigest()

    def recording_sha256(*args, **kwargs):  # type: ignore[no-untyped-def]
        return _RecordingDigest("body")

    monkeypatch.setattr(integrity.hashlib, "sha256", recording_sha256)

    out = tmp_path / "snapshot.json"
    integrity.snapshot(policy_path, out)
    document = _load(out)

    target_rows = [row for row in document["items"] if row.get("logical_id") == "candidate:configs:candidate_notes"]
    assert len(target_rows) == 1
    row = target_rows[0]
    assert row["status"] in ("token_refused", "present_token_refused")
    assert row["size"] is None
    assert row["sha256"] is None
    # None of the body bytes should have been fed to sha256.
    assert all(size != len(body_text.encode("utf-8")) for _label, size in sha_calls)


def test_body_token_split_across_block_boundary_is_detected(tmp_path: Path) -> None:
    """A forbidden token straddling the 1 MiB streaming-block boundary must
    still be detected.  Here 6 bytes of 'blind_val_v1' live at the tail of
    block N and the remaining bytes at the head of block N+1, so no single
    1 MiB block contains the token whole.  The row must be
    status='token_refused' with size=null and sha256=null -- NOT
    status='present' with a non-null size and sha.
    """
    repo = tmp_path / "repo"
    (repo / "configs").mkdir(parents=True)
    fleet = repo / "configs" / "MODEL_FLEET.yaml"
    fleet.write_text("name: fleet\n", encoding="utf-8")

    block = 1024 * 1024
    token = b"blind_val_v1"  # 12 bytes
    # Last 6 bytes of block N are 'blind_'; the head of block N+1 carries
    # 'val_v1' plus trailing filler.  The token therefore crosses the
    # 1 MiB boundary and a per-block scan cannot see it.
    body = b"A" * (block - 6) + token + b"B" * 100
    assert body[block - 6:block] == b"blind_"
    assert body[block:block + 6] == b"val_v1"
    candidate_big = repo / "configs" / "candidate_big.yaml"
    candidate_big.write_bytes(body)

    (repo / "scripts").mkdir()
    (repo / "scripts" / "yolo_repro_db.py").write_text("# empty\n", encoding="utf-8")

    policy: dict[str, object] = {
        "repo_root": str(repo),
        "allowed_roots": [str(repo)],
        "forbidden_segments": ["blind_val_v1"],
        "inputs": {"files": [str(fleet), str(candidate_big)], "globs": []},
        "yolo_repro_db": str(repo / "scripts" / "yolo_repro_db.py"),
        "historical_weight_files": [],
        "fixed_official_dev_root": "",
        "fixed_official_dev_images": [],
        "dfire_control": {"status": "not_available", "reason": "x"},
        "indoor_holdout": {"status": "not_available", "reason": "x"},
    }
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(policy), encoding="utf-8")

    import scripts.snapshot_yolo_lineage_integrity as integrity

    out = tmp_path / "snapshot.json"
    integrity.snapshot(policy_path, out)
    document = _load(out)
    row = _item(document, "candidate:configs:candidate_big")
    assert row["status"] == "token_refused"
    assert row["size"] is None
    assert row["sha256"] is None
    assert "blind_val_v1" in str(row["reason"])


def test_compare_dedups_logical_id_with_parent_path(tmp_path: Path) -> None:
    """Two 'candidates_val.yaml' files under different parents must
    produce two distinct logical_ids so compare() emits TWO diff rows
    when one is tampered.
    """
    import scripts.snapshot_yolo_lineage_integrity as integrity

    parent_a = tmp_path / "parent_a"
    parent_b = tmp_path / "parent_b"
    parent_a.mkdir()
    parent_b.mkdir()
    candidate_a = parent_a / "candidates_val.yaml"
    candidate_b = parent_b / "candidates_val.yaml"
    candidate_a.write_text("name: a\n", encoding="utf-8")
    candidate_b.write_text("name: b\n", encoding="utf-8")

    policy: dict[str, object] = {
        "repo_root": str(tmp_path),
        "allowed_roots": [str(tmp_path)],
        "forbidden_segments": ["blind_val_v1", "lockbox", "openfire"],
        "inputs": {"files": [str(candidate_a), str(candidate_b)], "globs": []},
        "yolo_repro_db": str(tmp_path / "yolo_repro_db.py"),
        "historical_weight_files": [],
        "fixed_official_dev_root": "",
        "fixed_official_dev_images": [],
        "dfire_control": {"status": "not_available", "reason": "x"},
        "indoor_holdout": {"status": "not_available", "reason": "x"},
    }
    (tmp_path / "yolo_repro_db.py").write_text("# empty\n", encoding="utf-8")
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(policy), encoding="utf-8")

    before = tmp_path / "before.json"
    after = tmp_path / "after.json"
    integrity.snapshot(policy_path, before)

    # Tamper only candidate_b's body; leave candidate_a intact.
    candidate_b.write_text("name: b-tampered\n", encoding="utf-8")
    integrity.snapshot(policy_path, after)

    document_before = _load(before)
    document_after = _load(after)
    ids_before = sorted(row["logical_id"] for row in document_before["items"] if row.get("logical_id", "").startswith("candidate:"))
    ids_after = sorted(row["logical_id"] for row in document_after["items"] if row.get("logical_id", "").startswith("candidate:"))
    assert ids_before == ids_after
    assert len(ids_before) == 2
    # The two logical_ids must be DISTINCT (parent_prefix matters).
    assert ids_before[0] != ids_before[1]
    # Each parent stem must appear in at least one logical_id.
    joined = " ".join(ids_before)
    assert "parent_a" in joined
    assert "parent_b" in joined

    diff = tmp_path / "diff.json"
    changed = integrity.compare(before, after, diff)
    diff_doc = _load(diff)
    candidate_rows = [row for row in diff_doc["items"] if row["logical_id"].startswith("candidate:")]
    assert len(candidate_rows) == 2
    statuses = sorted(row["status"] for row in candidate_rows)
    assert "changed" in statuses
    # The other row is "unchanged".
    assert "unchanged" in statuses
    # Total changed rows must reflect exactly ONE candidate change.
    assert changed == 1


def test_snapshot_static_no_forbidden_imports() -> None:
    source = (_ROOT / "scripts" / "snapshot_yolo_lineage_integrity.py").read_text(encoding="utf-8")
    import_lines = [line.strip() for line in source.splitlines() if line.strip().startswith(("import ", "from "))]
    for forbidden in ("torch", "ultralytics", "transformers", "safetensors", "PIL"):
        assert not any(
            line == f"import {forbidden}" or line.startswith(f"from {forbidden} ")
            for line in import_lines
        )


# ===========================================================================
# Reviewer tests: scripts/review_yolo_lineage_audit.py
# ---------------------------------------------------------------------------
# The reviewer is an INDEPENDENT, stdlib-only re-implementation of the
# schema / invariant / fingerprint logic. It must NOT import
# scripts.yolo_lineage.* (that would defeat the purpose of an independent
# second pair of eyes). It re-derives the audit_fingerprint from the
# on-disk audit_canonical.json bytes and cross-checks COMPLETED.json,
# scans the run dir for untracked artifacts, and independently validates
# the canonical schema / status-axis / conservation invariants.
# ===========================================================================


import ast as _ast  # noqa: E402

_REVIEWER_PATH = _ROOT / "scripts" / "review_yolo_lineage_audit.py"

# Fingerprint exclusion set MUST match scripts.yolo_lineage.outputs so the
# reviewer's re-derived fingerprint equals the one publish_audit wrote.
_EXCLUDED_FINGERPRINT_FIELDS = {
    "generated_at", "output_dir", "output_location",
    "completed_at", "completed_marker",
}


def _import_reviewer():
    import importlib

    import scripts.review_yolo_lineage_audit as reviewer

    return importlib.reload(reviewer)


def _rich_canonical_facts(**overrides: object) -> dict:
    """Build a canonical ``facts`` dict carrying BOTH the richer top-level
    schema the reviewer validates AND the conservation triple publish_audit
    enforces. Five candidates cover every canonical status axis value."""
    candidates = [
        {"logical_id": "cand_a", "status": "eligible_engineering_dev",
         "path": "F:/AI/fire_project/runs/a/weights/best.pt",
         "cross_ledger_audit_pending": False},
        {"logical_id": "cand_b", "status": "dev_contaminated",
         "path": "F:/AI/fire_project/runs/b/weights/best.pt"},
        {"logical_id": "cand_c", "status": "independent_eval_only",
         "path": "F:/AI/fire_project/runs/c/weights/best.pt",
         "two_stage": True, "cross_ledger_audit_pending": True},
        {"logical_id": "cand_d", "status": "provenance_unknown",
         "path": "F:/AI/fire_project/runs/d/weights/best.pt"},
        {"logical_id": "cand_e", "status": "not_available", "path": None},
    ]
    disposition_counts = {
        "eligible_engineering_dev": 1,
        "dev_contaminated": 1,
        "independent_eval_only": 1,
        "provenance_unknown": 1,
        "not_available": 1,
    }
    facts: dict = {
        "schema_version": 1,
        "generated_at": "2026-07-24T00:00:00Z",
        "audit_id": "reviewer_rich_audit",
        "candidates": candidates,
        "model_assets": [
            {"path": "F:/AI/fire_project/runs/a/weights/best.pt",
             "owners": ["cand_a"]},
        ],
        "datasets": [
            {"key": "dfire_control", "status": "not_available",
             "count": None, "reason": "dfire_not_available"},
            {"key": "official_dev", "status": "measured",
             "count": 220, "reason": None},
        ],
        "validation_references": [{"pool": "val220", "count": 220}],
        "registries": {"candidates_val": "configs/candidates_val.yaml"},
        "reconciliation": {"resolved": True, "orphans": []},
        "summary": {"safe_for_evaluation": False},
        "audit_fingerprint": "placeholder-recomputed-on-verify",
        "items": candidates,
        "disposition_counts": disposition_counts,
        "discovered_count": len(candidates),
    }
    facts.update(overrides)
    return facts


def _publish_rich(tmp_path: Path, audit_id: str = "reviewer_rich_audit",
                  **overrides: object) -> Path:
    """Publish a rich canonical audit via the real outputs.publish_audit
    (allowed in tests — only the reviewer script is barred from importing
    scripts.yolo_lineage)."""
    from scripts.yolo_lineage import outputs

    base_root = tmp_path / "audits"
    base_root.mkdir(exist_ok=True)
    facts = _rich_canonical_facts(audit_id=audit_id, **overrides)
    return outputs.publish_audit(audit_id=audit_id, facts=facts,
                                 base_root=base_root)


# --- (a) reviewer is stdlib-only; no scripts.yolo_lineage import -----------


def test_reviewer_static_does_not_import_yolo_lineage() -> None:
    source = _REVIEWER_PATH.read_text(encoding="utf-8")
    tree = _ast.parse(source)
    for node in _ast.walk(tree):
        if isinstance(node, _ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("scripts.yolo_lineage"), (
                    f"reviewer must not `import {alias.name}`"
                )
        elif isinstance(node, _ast.ImportFrom):
            module = node.module or ""
            assert not module.startswith("scripts.yolo_lineage"), (
                f"reviewer must not `from {module} import ...`"
            )
    # Also assert no forbidden heavyweight imports leak in.
    for forbidden in FORBIDDEN_IMPORTS:
        for node in _ast.walk(tree):
            if isinstance(node, _ast.Import):
                assert all(not a.name.split(".")[0] == forbidden for a in node.names)
            elif isinstance(node, _ast.ImportFrom):
                assert (node.module or "").split(".")[0] != forbidden


# --- (b) clean published run exits zero / OK -------------------------------


def test_reviewer_clean_published_run_exits_zero(tmp_path: Path) -> None:
    reviewer = _import_reviewer()
    run_dir = _publish_rich(tmp_path)
    rc = reviewer.main(["--run-dir", str(run_dir), "--json"])
    assert rc == 0
    # review() returns an OK summary without raising.
    summary = reviewer.review(run_dir)
    assert summary["ok"] is True
    assert summary["discovered_count"] == 5


# --- (c) tampered audit_canonical.json fails -------------------------------


def test_reviewer_tampered_audit_canonical_fails(tmp_path: Path) -> None:
    reviewer = _import_reviewer()
    run_dir = _publish_rich(tmp_path)
    canonical = run_dir / "audit_canonical.json"
    doc = json.loads(canonical.read_text(encoding="utf-8"))
    # Flip a candidate status (semantic tamper): sha AND fingerprint change.
    doc["candidates"][0]["status"] = "eligible_engineering_dev_TAMPERED"
    canonical.write_bytes(reviewer.canonical_json_bytes(doc))

    with pytest.raises(reviewer.VerifyFailed):
        reviewer.review(run_dir)
    rc = reviewer.main(["--run-dir", str(run_dir), "--json"])
    assert rc in (2, 3)


# --- (d) tampered COMPLETED.json fails -------------------------------------


def test_reviewer_tampered_completed_fails(tmp_path: Path) -> None:
    reviewer = _import_reviewer()
    run_dir = _publish_rich(tmp_path)
    completed_path = run_dir / "COMPLETED.json"
    completed = json.loads(completed_path.read_text(encoding="utf-8"))
    completed["audit_fingerprint"] = "f" * 64
    completed_path.write_bytes(reviewer.canonical_json_bytes(completed))

    with pytest.raises(reviewer.VerifyFailed):
        reviewer.review(run_dir)


# --- (e) extra untracked artifact in run dir fails -------------------------


def test_reviewer_extra_artifact_in_run_dir_fails(tmp_path: Path) -> None:
    reviewer = _import_reviewer()
    run_dir = _publish_rich(tmp_path)
    (run_dir / "sneaky.txt").write_bytes(b"untracked")

    with pytest.raises(reviewer.VerifyFailed):
        reviewer.review(run_dir)


# --- (f) missing run dir -> exit 3, error_kind='missing_run_dir' -----------


def test_reviewer_missing_run_dir(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    reviewer = _import_reviewer()
    missing = tmp_path / "does_not_exist"
    rc = reviewer.main(["--run-dir", str(missing), "--json"])
    assert rc == 3
    payload = json.loads(capsys.readouterr().out)
    assert payload["error_kind"] == "missing_run_dir"


# --- (g) required top-level keys present -----------------------------------


def test_reviewer_required_top_level_keys_present(tmp_path: Path) -> None:
    reviewer = _import_reviewer()
    required = {
        "schema_version", "generated_at", "candidates", "model_assets",
        "datasets", "validation_references", "registries", "reconciliation",
        "summary", "audit_fingerprint",
    }
    assert set(reviewer.REQUIRED_TOP_LEVEL_KEYS) == required
    # A full doc validates; dropping any one required key -> VerifyFailed.
    good = _rich_canonical_facts()
    reviewer.validate_canonical(good)
    for key in required:
        bad = _rich_canonical_facts()
        del bad[key]
        with pytest.raises(reviewer.VerifyFailed):
            reviewer.validate_canonical(bad)


# --- (h) status count conservation -----------------------------------------


def test_reviewer_status_count_conservation(tmp_path: Path) -> None:
    reviewer = _import_reviewer()
    good = _rich_canonical_facts()
    reviewer.validate_canonical(good)  # discovered==len(items)==sum(counts)

    bad_count = _rich_canonical_facts()
    bad_count["discovered_count"] = 999
    with pytest.raises(reviewer.VerifyFailed):
        reviewer.validate_canonical(bad_count)

    bad_sum = _rich_canonical_facts()
    bad_sum["disposition_counts"] = dict(bad_sum["disposition_counts"])
    bad_sum["disposition_counts"]["eligible_engineering_dev"] = 99
    with pytest.raises(reviewer.VerifyFailed):
        reviewer.validate_canonical(bad_sum)


# --- (i) status-axis: consumers must read status before count --------------


def test_reviewer_canonical_status_axis_consumers_must_read_status_first(
    tmp_path: Path,
) -> None:
    reviewer = _import_reviewer()
    # Clean: the not_available overlap record has count=None -> ok.
    good = _rich_canonical_facts()
    na = next(d for d in good["datasets"] if d["status"] == "not_available")
    assert na["count"] is None
    reviewer.validate_canonical(good)

    # A not_available record with count=0 folds an unmeasured axis into a
    # real zero -> the reviewer must refuse it (read status before count).
    bad = _rich_canonical_facts()
    bad["datasets"] = [dict(d) for d in bad["datasets"]]
    for d in bad["datasets"]:
        if d["status"] == "not_available":
            d["count"] = 0
    with pytest.raises(reviewer.VerifyFailed):
        reviewer.validate_canonical(bad)


# --- (j) forbidden path is not echoed; only the matched token --------------


def test_reviewer_does_not_echo_path_fields_with_forbidden_substring(
    tmp_path: Path,
) -> None:
    reviewer = _import_reviewer()
    forbidden_path = "F:/AI/fire_project/datasets/blind_val_v1/best.pt"
    doc = _rich_canonical_facts()
    doc["candidates"] = [dict(c) for c in doc["candidates"]]
    doc["candidates"][0]["path"] = forbidden_path

    with pytest.raises(reviewer.VerifyFailed) as exc:
        reviewer.validate_canonical(doc)
    msg = str(exc.value)
    assert "blind_val_v1" in msg
    # The wider original spelling must not be echoed.
    assert "fire_project" not in msg
    assert "best.pt" not in msg
    assert forbidden_path not in msg


# --- (k) all canonical statuses accepted without crash ---------------------


def test_reviewer_handles_all_canonical_statuses_without_crash(
    tmp_path: Path,
) -> None:
    reviewer = _import_reviewer()
    statuses = [
        "eligible_engineering_dev", "dev_contaminated",
        "independent_eval_only", "provenance_unknown", "not_available",
    ]
    doc = _rich_canonical_facts()
    seen = {c["status"] for c in doc["candidates"]}
    assert set(statuses) <= seen
    # Must validate without raising and surface every status.
    summary = reviewer.summarize_canonical(doc)
    for status in statuses:
        assert status in summary["candidate_statuses"]


# --- (l) cross_ledger_audit_pending surfaced in the summary ----------------


def test_reviewer_includes_cross_ledger_audit_pending_signal(
    tmp_path: Path,
) -> None:
    reviewer = _import_reviewer()
    run_dir = _publish_rich(tmp_path)
    summary = reviewer.review(run_dir)
    pending = summary["cross_ledger_audit_pending"]
    assert "cand_c" in pending
    # The non-pending candidates must not be listed.
    assert "cand_a" not in pending


# --- (m) extra empty subdir whose name contains a forbidden token refused --


def test_reviewer_empty_forbidden_named_subdir_is_refused(
    tmp_path: Path,
) -> None:
    """A clean published run_dir plus an empty subdir whose NAME contains
    a forbidden token (e.g. ``blind_val_v1_attacker``) must be refused.
    The error_kind may be ``extra_artifact`` or a new ``forbidden_residue``;
    the message must echo ONLY the matched token, never the wider spelling.
    """
    reviewer = _import_reviewer()
    run_dir = _publish_rich(tmp_path)
    forbidden_subdir = run_dir / "blind_val_v1_attacker"
    forbidden_subdir.mkdir(parents=True, exist_ok=True)

    with pytest.raises(reviewer.VerifyFailed) as exc:
        reviewer.review(run_dir)
    assert exc.value.error_kind in ("extra_artifact", "forbidden_residue")
    msg = str(exc.value)
    assert "blind_val_v1" in msg
    # The wider original spelling must NOT be echoed.
    assert "blind_val_v1_attacker" not in msg
    assert "fire_project" not in msg


# --- (n) extra file under a forbidden-named subtree has wide-spelling stripped --


def test_reviewer_extra_artifact_forbidden_token_message_omits_wider_spelling(
    tmp_path: Path,
) -> None:
    """A published run_dir plus an extra file
    ``blind_val_v1_attacker/leak.txt`` must be refused; the VerifyFailed
    message contains the matched forbidden token but NOT ``fire_project``,
    NOT ``leak.txt``, and NOT the full original spelling.
    """
    reviewer = _import_reviewer()
    run_dir = _publish_rich(tmp_path)
    forbidden_subdir = run_dir / "blind_val_v1_attacker"
    forbidden_subdir.mkdir(parents=True, exist_ok=True)
    leak = forbidden_subdir / "leak.txt"
    leak.write_bytes(b"poison")

    with pytest.raises(reviewer.VerifyFailed) as exc:
        reviewer.review(run_dir)
    msg = str(exc.value)
    assert "blind_val_v1" in msg
    # The wider original spelling must NOT be echoed.
    assert "fire_project" not in msg
    assert "leak.txt" not in msg
    assert "blind_val_v1_attacker" not in msg


# ---------------------------------------------------------------------------
# A-R4 semantic invariants (Phase A-R, §7.6.7 item 4).
#
# The Leader rejected Phase A on 2026-07-27 because the canonical
# reviewer's invariants were lax: it did not check
#   (i)  candidate_id uniqueness,
#   (ii) status<->selection_provenance correspondence
#        (e.g. dev_derived cannot co-occur with eligible_engineering_dev),
#   (iii) status<->allowed_uses consistency
#        (e.g. provenance_unknown must have allowed_uses.independent_eval=False
#        and allowed_uses.promotion_candidate=False),
#   (iv) allowed_uses completeness (all 5 canonical keys when present).
#
# The four tests below each construct a minimal canonical ``doc`` (no
# publish_audit / F-drive needed) and call ``validate_canonical`` directly
# so the new invariants can be verified without standing up the rest of
# the pipeline. All checks are CONDITIONAL on the field being present,
# which keeps the existing 28 reviewer tests untouched.
# ---------------------------------------------------------------------------


def _semantic_doc(**candidate_overrides: object) -> dict:
    """Build a minimal canonical doc carrying one candidate row.

    The candidate defaults to a *valid* row: a unique candidate_id, a
    consistent status/allowed_uses/selection_provenance triple, and no
    duplicate ids. Tests then mutate the dict via the kwargs to break
    exactly one invariant at a time.
    """
    candidates = candidate_overrides.pop("candidates")
    base: dict = {
        "schema_version": 2,
        "generated_at": "2026-07-27T00:00:00Z",
        "candidates": candidates,
        "model_assets": [],
        "datasets": [],
        "validation_references": [],
        "registries": {},
        "reconciliation": {},
        "summary": {},
        "audit_fingerprint": "fp",
        "items": [],
        "disposition_counts": {},
        "discovered_count": 0,
    }
    base.update(candidate_overrides)
    return base


def test_reviewer_candidate_id_uniqueness_enforced(tmp_path: Path) -> None:
    """Two candidates sharing the same ``candidate_id`` must fail the
    review with ``error_kind='semantic'``. Allowed_uses is intentionally
    omitted so only invariant (i) fires."""
    reviewer = _import_reviewer()
    doc = _semantic_doc(candidates=[
        {
            "candidate_id": "dup_id",
            "status": "eligible_engineering_dev",
            "selection_provenance": "train_derived",
            "allowed_uses": {
                "asset_recompute": True,
                "official_dev_diagnostic": True,
                "official_dev_engineering_comparison": True,
                "independent_eval": True,
                "promotion_candidate": False,
            },
            "path": "F:/AI/fire_project/runs/a/weights/best.pt",
        },
        {
            "candidate_id": "dup_id",
            "status": "provenance_unknown",
            "selection_provenance": "unknown",
            "allowed_uses": {
                "asset_recompute": True,
                "official_dev_diagnostic": False,
                "official_dev_engineering_comparison": False,
                "independent_eval": False,
                "promotion_candidate": False,
            },
            "path": "F:/AI/fire_project/runs/b/weights/best.pt",
        },
    ])
    with pytest.raises(reviewer.VerifyFailed) as exc:
        reviewer.validate_canonical(doc)
    assert exc.value.error_kind == "semantic"
    assert "dup_id" in str(exc.value)


def test_reviewer_status_selection_provenance_correspondence(
    tmp_path: Path,
) -> None:
    """A candidate with ``selection_provenance='dev_derived'`` is
    forbidden from having ``status='eligible_engineering_dev'`` (§7.6.4
    item 2 + adjudicator's dev_derived->independent_eval_only rule)."""
    reviewer = _import_reviewer()
    doc = _semantic_doc(candidates=[
        {
            "candidate_id": "b1",
            "status": "eligible_engineering_dev",
            "selection_provenance": "dev_derived",
            "path": "F:/AI/fire_project/runs/b1/weights/best.pt",
        },
    ])
    with pytest.raises(reviewer.VerifyFailed) as exc:
        reviewer.validate_canonical(doc)
    assert exc.value.error_kind == "semantic"
    assert "selection_provenance" in str(exc.value).lower()


def test_reviewer_status_provenance_unknown_forces_unsafe_uses_off(
    tmp_path: Path,
) -> None:
    """``provenance_unknown`` status MUST co-occur with
    ``allowed_uses.independent_eval=False`` and
    ``allowed_uses.promotion_candidate=False``. A row where the status
    says unknown but the allowed_uses flags still say True is a
    reviewer invariant violation."""
    reviewer = _import_reviewer()
    doc = _semantic_doc(candidates=[
        {
            "candidate_id": "unknown_but_unsafe",
            "status": "provenance_unknown",
            "selection_provenance": "unknown",
            "allowed_uses": {
                "asset_recompute": True,
                "official_dev_diagnostic": False,
                "official_dev_engineering_comparison": False,
                "independent_eval": True,  # BUG: must be False
                "promotion_candidate": False,
            },
            "path": "F:/AI/fire_project/runs/x/weights/best.pt",
        },
    ])
    with pytest.raises(reviewer.VerifyFailed) as exc:
        reviewer.validate_canonical(doc)
    assert exc.value.error_kind == "semantic"
    assert "independent_eval" in str(exc.value)


def test_reviewer_allowed_uses_must_have_all_five_canonical_keys(
    tmp_path: Path,
) -> None:
    """When ``allowed_uses`` is present, the reviewer rejects any row
    missing one of the 5 canonical keys (this is the §7.6.7 item 4
    ``allowed_uses completeness`` check)."""
    reviewer = _import_reviewer()
    doc = _semantic_doc(candidates=[
        {
            "candidate_id": "incomplete_uses",
            "status": "eligible_engineering_dev",
            "selection_provenance": "train_derived",
            "allowed_uses": {
                "asset_recompute": True,
                "official_dev_diagnostic": True,
                "official_dev_engineering_comparison": True,
                "independent_eval": True,
                # "promotion_candidate" missing on purpose
            },
            "path": "F:/AI/fire_project/runs/y/weights/best.pt",
        },
    ])
    with pytest.raises(reviewer.VerifyFailed) as exc:
        reviewer.validate_canonical(doc)
    assert exc.value.error_kind == "schema"
    assert "promotion_candidate" in str(exc.value)


@pytest.mark.parametrize(
    "missing_field",
    ["candidate_id", "selection_provenance", "allowed_uses"],
)
def test_reviewer_requires_every_rich_candidate_field(
    missing_field: str,
) -> None:
    reviewer = _import_reviewer()
    row = {
        "candidate_id": "complete",
        "status": "eligible_engineering_dev",
        "selection_provenance": "train_derived",
        "allowed_uses": {
            "asset_recompute": True,
            "official_dev_diagnostic": True,
            "official_dev_engineering_comparison": True,
            "independent_eval": True,
            "promotion_candidate": False,
        },
    }
    row.pop(missing_field)
    with pytest.raises(reviewer.VerifyFailed) as exc:
        reviewer.validate_canonical(_semantic_doc(candidates=[row]))
    assert exc.value.error_kind == "schema"


def test_reviewer_rejects_eligible_status_with_all_uses_disabled() -> None:
    reviewer = _import_reviewer()
    row = {
        "candidate_id": "contradictory",
        "status": "eligible_engineering_dev",
        "selection_provenance": "train_derived",
        "allowed_uses": {
            "asset_recompute": False,
            "official_dev_diagnostic": False,
            "official_dev_engineering_comparison": False,
            "independent_eval": False,
            "promotion_candidate": False,
        },
    }
    with pytest.raises(reviewer.VerifyFailed) as exc:
        reviewer.validate_canonical(_semantic_doc(candidates=[row]))
    assert exc.value.error_kind == "semantic"


def test_reviewer_rejects_global_safe_with_unresolved_candidate() -> None:
    reviewer = _import_reviewer()
    row = {
        "candidate_id": "unknown",
        "status": "provenance_unknown",
        "selection_provenance": "unknown",
        "allowed_uses": {
            "asset_recompute": True,
            "official_dev_diagnostic": False,
            "official_dev_engineering_comparison": False,
            "independent_eval": False,
            "promotion_candidate": False,
        },
    }
    doc = _semantic_doc(candidates=[row], safe_for_evaluation=True)
    with pytest.raises(reviewer.VerifyFailed) as exc:
        reviewer.validate_canonical(doc)
    assert exc.value.error_kind == "semantic"


def test_reviewer_clean_rich_candidate_passes_semantic_invariants(
    tmp_path: Path,
) -> None:
    """Positive control: a candidate with a unique id, consistent
    status/selection_provenance/allowed_uses triple, and all 5 canonical
    allowed_uses keys must NOT trigger any of the new semantic
    invariants."""
    reviewer = _import_reviewer()
    doc = _semantic_doc(candidates=[
        {
            "candidate_id": "good_a",
            "status": "eligible_engineering_dev",
            "selection_provenance": "train_derived",
            "allowed_uses": {
                "asset_recompute": True,
                "official_dev_diagnostic": True,
                "official_dev_engineering_comparison": True,
                "independent_eval": True,
                "promotion_candidate": True,
            },
            "path": "F:/AI/fire_project/runs/good_a/weights/best.pt",
        },
        {
            "candidate_id": "good_b",
            "status": "independent_eval_only",
            "selection_provenance": "dev_derived",
            "allowed_uses": {
                "asset_recompute": True,
                "official_dev_diagnostic": False,
                "official_dev_engineering_comparison": False,
                "independent_eval": True,
                "promotion_candidate": False,
            },
            "path": "F:/AI/fire_project/runs/good_b/weights/best.pt",
        },
        {
            "candidate_id": "good_c",
            "status": "provenance_unknown",
            "selection_provenance": "unknown",
            "allowed_uses": {
                "asset_recompute": True,
                "official_dev_diagnostic": False,
                "official_dev_engineering_comparison": False,
                "independent_eval": False,
                "promotion_candidate": False,
            },
            "path": "F:/AI/fire_project/runs/good_c/weights/best.pt",
        },
    ])
    # Must not raise.
    reviewer.validate_canonical(doc)


def test_rich_builder_uses_args_lineage_for_dev_derived_candidate(
    tmp_path: Path,
) -> None:
    """A complete args.yaml must reach the unified adjudicator."""
    from scripts.audit_yolo_lineage import _rich_candidates_rows

    run_dir = tmp_path / "run"
    weights_dir = run_dir / "weights"
    weights_dir.mkdir(parents=True)
    weight_path = weights_dir / "best.pt"
    weight_path.write_bytes(b"weight")

    required_args = {
        "seed": 20260721,
        "model": "yolo11n.pt",
        "data": "official.yaml",
        "epochs": 60,
        "batch": 16,
        "imgsz": 640,
        "optimizer": "auto",
        "lr0": 0.003,
        "lrf": 0.01,
        "workers": 4,
        "deterministic": True,
        "cos_lr": True,
    }
    import yaml
    (run_dir / "args.yaml").write_text(
        yaml.safe_dump(required_args),
        encoding="utf-8",
    )

    candidate_path = tmp_path / "candidates.yaml"
    candidate_path.write_text(
        yaml.safe_dump({
            "candidates": [{
                "candidate_id": "b1",
                "source_eligibility": "eligible",
                "selection_provenance": "dev_derived",
                "model": str(weight_path),
                "models": [{
                    "path": str(weight_path),
                    "source_eligibility": "eligible",
                    "selection_provenance": "dev_derived",
                    "promotion_eligible": False,
                }],
                "training_member_set": {
                    "overlap_with_fixed_220_dev": 0,
                },
            }],
        }),
        encoding="utf-8",
    )
    rows = _rich_candidates_rows(
        [{
            "owner": "b1",
            "declared_candidate_id": "b1",
            "path": str(weight_path),
            "terminal_disposition": "kept",
        }],
        [{"path": str(candidate_path)}],
    )

    assert len(rows) == 1
    assert rows[0]["candidate_id"] == "b1"
    assert rows[0]["status"] == "independent_eval_only"
    assert rows[0]["selection_provenance"] == "dev_derived"
    assert rows[0]["allowed_uses"]["independent_eval"] is True
    assert rows[0]["allowed_uses"]["promotion_candidate"] is False


def test_rich_builder_fails_closed_on_non_utf8_candidate_yaml(tmp_path: Path) -> None:
    from scripts.audit_yolo_lineage import _rich_candidates_rows

    candidate_path = tmp_path / "candidate.yaml"
    candidate_path.write_bytes(b"candidate_id: bad\n\x80")
    rows = _rich_candidates_rows(
        [{
            "owner": "bad",
            "declared_candidate_id": "bad",
            "path": str(tmp_path / "best.pt"),
            "terminal_disposition": "kept",
        }],
        [{"path": str(candidate_path)}],
    )
    assert len(rows) == 1
    assert rows[0]["status"] == "provenance_unknown"
    assert rows[0]["allowed_uses"]["promotion_candidate"] is False
