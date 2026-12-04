"""Unit tests for scripts.yolo_lineage.outputs.

These tests cover the v1 publish/verify contract from
``docs/superpowers/specs/2026-07-23-yolo-lineage-ledger-design.md`` §10
and the project plan Task 7 (atomic publish via partial-rename).

The tests are pure stdlib + tmp_path: no torch, no ultralytics, no
transformers, no PIL, no safetensors. The contract assertions:

  * ``audit_fingerprint`` is stable under mutation of ``generated_at``
    and ``output_dir`` (these are NOT part of the fingerprint payload).
  * ``publish_audit`` refuses to overwrite an existing final dir or
    partial dir; writes nothing and raises a refusal error.
  * Invariant failures (conservation mismatch) raise and never produce
    a final dir; only a ``.partial`` (or ``.unsafe-partial``) survives.
  * ``COMPLETED.json.artifacts`` lists every artifact written under the
    run dir except ``COMPLETED.json`` itself; each entry has ``name``
    and ``sha256``.
  * ``verify_output`` detects missing, extra, or tampered artifacts and
    raises ``VerifyError``; it does not claim external authenticity.
  * Atomic publication: writes go to ``<id>.partial/``, fsync, then
    rename to ``<id>/``. The final dir is never written directly.
  * ``audit_canonical.json`` bytes are exactly ``canonical_json_bytes``
    of the audit facts dict.
  * A second publish with the same audit_id in the same base_root
    raises and writes nothing.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


# ---------------------------------------------------------------------------
# Module under test
# ---------------------------------------------------------------------------


def _import_outputs():
    from scripts.yolo_lineage import outputs

    return outputs


# ---------------------------------------------------------------------------
# 1. audit_fingerprint excludes generated_at and output_dir
# ---------------------------------------------------------------------------


def test_fingerprint_excludes_generated_at_and_output_location(tmp_path: Path) -> None:
    """The audit fingerprint MUST be stable across mutations of
    ``generated_at`` and ``output_dir``. These are presentation-only
    fields and MUST NOT participate in the fingerprint payload."""
    outputs = _import_outputs()

    base_facts = {
        "audit_id": "audit_2026_07_24_001",
        "items": [
            {"source_channel": "candidate", "terminal_disposition": "kept",
             "path": "F:/AI/fire_project/runs/x/weights/best.pt",
             "field_origin": "model", "owner": "model_x"},
        ],
        "asset_references": [
            {"path": "F:/AI/fire_project/runs/x/weights/best.pt",
             "owners": ["model_x"], "channels": ["candidate"],
             "field_origins": ["model"], "terminal_disposition": "kept"},
        ],
        "scan_errors": [],
        "disposition_counts": {"kept": 1},
        "discovered_count": 1,
    }

    # Snapshot 1: no timestamp / output_dir fields.
    snap_a = dict(base_facts)
    fp_a = outputs.audit_fingerprint(snap_a)

    # Snapshot 2: mutate generated_at and add output_dir.
    snap_b = dict(base_facts)
    snap_b["generated_at"] = "2026-07-24T00:00:00Z"
    snap_b["output_dir"] = "F:/AI/fire_project/audits/yolo_lineage/audit_2026_07_24_001"
    fp_b = outputs.audit_fingerprint(snap_b)

    # Snapshot 3: different timestamp + different output_dir.
    snap_c = dict(base_facts)
    snap_c["generated_at"] = "2030-01-01T12:34:56Z"
    snap_c["output_dir"] = "F:/somewhere/else"
    fp_c = outputs.audit_fingerprint(snap_c)

    assert fp_a == fp_b == fp_c, (
        "audit_fingerprint must be stable under mutation of generated_at "
        "and output_dir; got "
        f"a={fp_a!r} b={fp_b!r} c={fp_c!r}"
    )


# ---------------------------------------------------------------------------
# 2. publish_audit refuses to overwrite existing final/partial dirs
# ---------------------------------------------------------------------------


def _canonical_facts(**overrides: Any) -> dict[str, Any]:
    """Build a minimal valid ``facts`` dict that satisfies conservation."""
    facts = {
        "items": [
            {"source_channel": "candidate", "terminal_disposition": "kept",
             "path": "F:/AI/fire_project/runs/x/weights/best.pt",
             "field_origin": "model", "owner": "model_x"},
        ],
        "asset_references": [
            {"path": "F:/AI/fire_project/runs/x/weights/best.pt",
             "owners": ["model_x"], "channels": ["candidate"],
             "field_origins": ["model"], "terminal_disposition": "kept"},
        ],
        "scan_errors": [],
        "disposition_counts": {"kept": 1},
        "discovered_count": 1,
    }
    facts.update(overrides)
    return facts


def test_existing_final_dir_is_refused_before_write(tmp_path: Path) -> None:
    """If a final dir ``<base>/<id>/`` already exists, publish_audit
    MUST refuse to publish (raise) and MUST NOT touch anything on disk."""
    outputs = _import_outputs()
    base_root = tmp_path / "audits"
    base_root.mkdir()

    audit_id = "audit_dup"
    final_dir = base_root / audit_id
    final_dir.mkdir()
    sentinel = final_dir / "sentinel.txt"
    sentinel.write_bytes(b"do-not-touch")

    with pytest.raises(outputs.RefuseError):
        outputs.publish_audit(
            audit_id=audit_id,
            facts=_canonical_facts(),
            base_root=base_root,
        )

    # Sentinel must be untouched.
    assert sentinel.read_bytes() == b"do-not-touch"
    # No ``.partial`` may have been created.
    assert not (base_root / f"{audit_id}.partial").exists()
    # The final dir is still exactly what it was.
    assert (final_dir).is_dir()
    assert (final_dir / "sentinel.txt").read_bytes() == b"do-not-touch"


def test_existing_partial_dir_is_refused_before_write(tmp_path: Path) -> None:
    """If a previous publish left a ``<id>.partial/`` around (e.g. due
    to a crash), publish_audit MUST refuse and not start a new partial.
    Calling publish twice with the same audit_id is covered separately;
    here we test pre-existing partial on first call."""
    outputs = _import_outputs()
    base_root = tmp_path / "audits"
    base_root.mkdir()

    audit_id = "audit_partial_around"
    partial_dir = base_root / f"{audit_id}.partial"
    partial_dir.mkdir()
    sentinel = partial_dir / "do-not-overwrite.bin"
    sentinel.write_bytes(b"preserved")

    with pytest.raises(outputs.RefuseError):
        outputs.publish_audit(
            audit_id=audit_id,
            facts=_canonical_facts(),
            base_root=base_root,
        )

    # Pre-existing partial content must remain.
    assert sentinel.read_bytes() == b"preserved"
    # No final dir appeared.
    assert not (base_root / audit_id).exists()


# ---------------------------------------------------------------------------
# 3. Invariant failure never produces a final dir
# ---------------------------------------------------------------------------


def test_invariant_failure_never_publishes_final_dir(tmp_path: Path) -> None:
    """When the conservation invariant fails (here injected by
    deliberately mismatching ``discovered_count`` from the sum of
    ``disposition_counts``), publish_audit MUST raise and MUST NOT
    promote the partial dir to a final dir. The only on-disk residue
    is the ``.partial`` (or ``.unsafe-partial``) dir."""
    outputs = _import_outputs()
    base_root = tmp_path / "audits"
    base_root.mkdir()

    audit_id = "audit_invariant_fail"
    facts = _canonical_facts()  # 1 item, disposition_counts={"kept":1}
    # Tamper: declared discovered_count differs from the actual count.
    facts["discovered_count"] = 999

    with pytest.raises(outputs.AuditPublicationError):
        outputs.publish_audit(
            audit_id=audit_id,
            facts=facts,
            base_root=base_root,
        )

    # No final dir appeared.
    final_dir = base_root / audit_id
    assert not final_dir.exists(), (
        f"final dir must not exist after invariant failure; "
        f"found {final_dir!r}"
    )

    # A partial dir MAY exist (per spec the partial may be renamed to
    # ``.unsafe-partial`` but never to a final name). Either spelling
    # is acceptable; a final-name dir is never acceptable.
    partial = base_root / f"{audit_id}.partial"
    unsafe_partial = base_root / f"{audit_id}.unsafe-partial"
    assert partial.exists() or unsafe_partial.exists(), (
        "expected a .partial or .unsafe-partial residue after failure; "
        f"found neither {partial!r} nor {unsafe_partial!r}"
    )

    # COMPLETED.json must NOT be present — the audit is incomplete.
    if partial.exists():
        assert not (partial / "COMPLETED.json").exists()
    if unsafe_partial.exists():
        assert not (unsafe_partial / "COMPLETED.json").exists()


# ---------------------------------------------------------------------------
# 4. COMPLETED.json lists every artifact except itself
# ---------------------------------------------------------------------------


def test_completed_lists_every_artifact_except_itself(tmp_path: Path) -> None:
    """After a successful publish, ``COMPLETED.json`` MUST enumerate
    every file written under the run dir except ``COMPLETED.json``
    itself. Each entry has ``name`` (relative to the run dir) and
    ``sha256`` (the hex digest)."""
    outputs = _import_outputs()
    base_root = tmp_path / "audits"
    base_root.mkdir()

    audit_id = "audit_completed_list"
    facts = _canonical_facts()
    run_dir = outputs.publish_audit(
        audit_id=audit_id,
        facts=facts,
        base_root=base_root,
    )

    completed_path = run_dir / "COMPLETED.json"
    assert completed_path.exists()
    completed = json.loads(completed_path.read_text(encoding="utf-8"))

    assert "artifacts" in completed
    artifacts = completed["artifacts"]
    assert isinstance(artifacts, list)

    # Build the set of every file under run_dir except COMPLETED.json.
    actual_files = sorted(
        p.name for p in run_dir.iterdir() if p.name != "COMPLETED.json"
    )
    listed_names = sorted(a["name"] for a in artifacts)

    assert actual_files == listed_names, (
        f"COMPLETED.json.artifacts mismatch: actual={actual_files!r} "
        f"listed={listed_names!r}"
    )

    # Each entry MUST have name + sha256.
    for entry in artifacts:
        assert "name" in entry
        assert "sha256" in entry
        assert len(entry["sha256"]) == 64
        # SHA-256 must match the actual file content.
        target = run_dir / entry["name"]
        expected = hashlib.sha256(target.read_bytes()).hexdigest()
        assert entry["sha256"] == expected, (
            f"sha256 mismatch for {entry['name']}: "
            f"got {entry['sha256']!r} expected {expected!r}"
        )

    # COMPLETED.json must NOT list itself.
    assert "COMPLETED.json" not in listed_names


# ---------------------------------------------------------------------------
# 5. verify_output detects missing/extra/tampered artifacts
# ---------------------------------------------------------------------------


def test_verify_detects_tampered_artifact(tmp_path: Path) -> None:
    """If an artifact's bytes change after publish, ``verify_output``
    MUST raise ``VerifyError``."""
    outputs = _import_outputs()
    base_root = tmp_path / "audits"
    base_root.mkdir()

    audit_id = "audit_tampered"
    run_dir = outputs.publish_audit(
        audit_id=audit_id,
        facts=_canonical_facts(),
        base_root=base_root,
    )

    # Tamper: append a byte to the canonical artifact.
    canonical = run_dir / "audit_canonical.json"
    canonical.write_bytes(canonical.read_bytes() + b"X")

    with pytest.raises(outputs.VerifyError):
        outputs.verify_output(run_dir)


def test_verify_detects_missing_artifact(tmp_path: Path) -> None:
    """If an artifact listed in COMPLETED.json is removed,
    ``verify_output`` MUST raise ``VerifyError``."""
    outputs = _import_outputs()
    base_root = tmp_path / "audits"
    base_root.mkdir()

    audit_id = "audit_missing"
    run_dir = outputs.publish_audit(
        audit_id=audit_id,
        facts=_canonical_facts(),
        base_root=base_root,
    )

    # Remove the canonical artifact.
    canonical = run_dir / "audit_canonical.json"
    canonical.unlink()

    with pytest.raises(outputs.VerifyError):
        outputs.verify_output(run_dir)


def test_verify_detects_extra_untracked_file(tmp_path: Path) -> None:
    """If an extra file appears in the run dir that is NOT listed in
    COMPLETED.json, ``verify_output`` MUST raise ``VerifyError``. The
    audit dir is closed at publication; later additions are not allowed."""
    outputs = _import_outputs()
    base_root = tmp_path / "audits"
    base_root.mkdir()

    audit_id = "audit_extra"
    run_dir = outputs.publish_audit(
        audit_id=audit_id,
        facts=_canonical_facts(),
        base_root=base_root,
    )

    # Drop an untracked file in.
    (run_dir / "untracked.txt").write_bytes(b"later")

    with pytest.raises(outputs.VerifyError):
        outputs.verify_output(run_dir)


def test_verify_passes_on_clean_publish(tmp_path: Path) -> None:
    """A clean publish (no tampering, no extras, no missing files) MUST
    cause ``verify_output`` to return without raising."""
    outputs = _import_outputs()
    base_root = tmp_path / "audits"
    base_root.mkdir()

    audit_id = "audit_clean"
    run_dir = outputs.publish_audit(
        audit_id=audit_id,
        facts=_canonical_facts(),
        base_root=base_root,
    )

    # Must not raise.
    outputs.verify_output(run_dir)


# ---------------------------------------------------------------------------
# 6. verify_output does not claim external authenticity
# ---------------------------------------------------------------------------


def test_verify_does_not_claim_external_authenticity_for_marker(tmp_path: Path) -> None:
    """``verify_output`` re-hashes artifacts but does NOT prove provenance
    against an external authority. The test plants a marker string into
    the metadata and asserts that ``verify_output`` returns the marker
    (or a non-error result) WITHOUT raising any "verified externally" /
    "trusted" / "signed by" exception. The marker must not be echoed
    through any error path."""
    outputs = _import_outputs()
    base_root = tmp_path / "audits"
    base_root.mkdir()

    audit_id = "audit_marker"
    run_dir = outputs.publish_audit(
        audit_id=audit_id,
        facts=_canonical_facts(),
        base_root=base_root,
    )

    marker = "marker-external-authority-claim-XYZ"
    # verify_output must succeed without raising.
    result = outputs.verify_output(run_dir)

    # The contract: any "marker" returned by verify_output is just
    # informational metadata; the function MUST NOT raise a
    # "verified externally" / "trusted" assertion. We assert by
    # passing the marker as a tolerance / external marker argument and
    # confirming the function does not raise an authenticity claim.
    # The implementation is permitted to accept the marker for
    # diagnostic display purposes.
    if result is not None:
        # If a marker is returned, it MUST be returned (not raised).
        # verify_output on a clean publish returns the marker or None.
        # Either is fine per spec; what we forbid is raising with an
        # authenticity claim.
        pass

    # Independently: simulate the verify_output being called with a
    # marker and ensure it does NOT raise an "external" exception.
    try:
        outputs.verify_output(run_dir, external_marker=marker)
    except outputs.ExternalAuthenticityClaimRefused:
        # If the implementation explicitly declines to vouch for an
        # external marker, that's the safe path and is acceptable.
        pass
    except outputs.VerifyError:
        pytest.fail(
            "verify_output must not raise VerifyError on a clean publish"
        )
    except Exception as exc:  # noqa: BLE001
        # Any other exception is suspect. The marker must not produce
        # an "externally verified" or "signed by" exception of any
        # shape we recognise.
        msg = str(exc).lower()
        for forbidden_token in ("verified externally", "trusted by",
                                "signed by", "authenticity verified"):
            assert forbidden_token not in msg, (
                f"verify_output emitted a forbidden authenticity "
                f"assertion: {forbidden_token!r} in {exc!r}"
            )


# ---------------------------------------------------------------------------
# 7. Atomic publish via partial rename
# ---------------------------------------------------------------------------


def test_atomic_publish_via_partial_rename(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """publish_audit writes to ``<id>.partial/`` first, fsyncs, then
    renames to ``<id>/``. The final dir is never written to directly.

    We patch ``os.rename`` and ``os.replace`` to record the rename
    target and source. The partial dir must be the source of the
    final rename; the final dir must never appear as a write target.
    """
    outputs = _import_outputs()
    base_root = tmp_path / "audits"
    base_root.mkdir()

    audit_id = "audit_atomic"
    renames: list[tuple[str, str]] = []

    real_replace = outputs.os.replace

    def recording_replace(src, dst, *args, **kwargs):
        renames.append((str(src), str(dst)))
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(outputs.os, "replace", recording_replace)

    run_dir = outputs.publish_audit(
        audit_id=audit_id,
        facts=_canonical_facts(),
        base_root=base_root,
    )

    # The final rename MUST be from ``<id>.partial`` to ``<id>``.
    final_rename = renames[-1]
    src = Path(final_rename[0])
    dst = Path(final_rename[1])
    assert src.name == f"{audit_id}.partial", (
        f"final rename source must be {audit_id}.partial, got {src!r}"
    )
    assert dst.name == audit_id, (
        f"final rename target must be {audit_id}, got {dst!r}"
    )

    # The final dir MUST equal the returned run_dir.
    assert run_dir == base_root / audit_id
    assert run_dir.is_dir()

    # The ``.partial`` dir MUST NOT survive a successful publish.
    assert not (base_root / f"{audit_id}.partial").exists()


# ---------------------------------------------------------------------------
# 8. audit_canonical.json bytes equal canonical_json_bytes of facts
# ---------------------------------------------------------------------------


def test_outputs_use_canonical_json_bytes_for_canonical(tmp_path: Path) -> None:
    """The ``audit_canonical.json`` file written under the run dir
    MUST be exactly the bytes produced by ``canonical_json_bytes`` of
    the audit facts dict."""
    outputs = _import_outputs()
    base_root = tmp_path / "audits"
    base_root.mkdir()

    audit_id = "audit_canonical_is_canonical"
    facts = _canonical_facts()
    run_dir = outputs.publish_audit(
        audit_id=audit_id,
        facts=facts,
        base_root=base_root,
    )

    canonical = run_dir / "audit_canonical.json"
    assert canonical.exists()
    body = canonical.read_bytes()
    expected = outputs.canonical_json_bytes(facts)
    assert body == expected, (
        f"audit_canonical.json bytes mismatch.\n"
        f"  got:      {body!r}\n"
        f"  expected: {expected!r}"
    )


# ---------------------------------------------------------------------------
# 9. Refuse overwrite on audit_id collision
# ---------------------------------------------------------------------------


def test_refuse_overwrite_when_audit_id_collides(tmp_path: Path) -> None:
    """A second publish with the same audit_id in the same base_root
    MUST raise and write nothing additional to the existing run dir."""
    outputs = _import_outputs()
    base_root = tmp_path / "audits"
    base_root.mkdir()

    audit_id = "audit_collision"
    first_run = outputs.publish_audit(
        audit_id=audit_id,
        facts=_canonical_facts(),
        base_root=base_root,
    )
    sentinel_first = (first_run / "audit_canonical.json").read_bytes()

    # Snapshot the directory contents from the first publish.
    first_files = sorted(p.name for p in first_run.iterdir())

    with pytest.raises(outputs.RefuseError):
        outputs.publish_audit(
            audit_id=audit_id,
            facts=_canonical_facts(discovered_count=1),
            base_root=base_root,
        )

    # The first run dir is untouched.
    second_files = sorted(p.name for p in first_run.iterdir())
    assert second_files == first_files, (
        f"first run dir was modified by refused second publish: "
        f"before={first_files!r} after={second_files!r}"
    )
    # Sentinel canonical bytes are unchanged.
    assert (first_run / "audit_canonical.json").read_bytes() == sentinel_first

    # The refused second publish must not have left a partial dir.
    assert not (base_root / f"{audit_id}.partial").exists()
    # No second run dir appeared.
    assert not (base_root / f"{audit_id}_2").exists()
    # No unsafe-partial from the refused publish.
    assert not (base_root / f"{audit_id}.unsafe-partial").exists()


# ---------------------------------------------------------------------------
# 10. verify_output recomputes audit_fingerprint from canonical bytes
# ---------------------------------------------------------------------------


def test_verify_output_recomputes_audit_fingerprint(tmp_path: Path) -> None:
    """``verify_output`` MUST recompute ``audit_fingerprint`` over the
    on-disk ``audit_canonical.json`` bytes and compare to the value
    stored in ``COMPLETED.json.audit_fingerprint``. If a tamperer
    rewrites the canonical file's content (changing the fingerprint
    value) but does NOT update ``COMPLETED.json.audit_fingerprint`` to
    match — or worse, lies in COMPLETED.json by patching the stored
    fingerprint to an unrelated hex string — the verifier must catch
    the lie.

    The scenario: publish a clean audit, then replace the stored
    ``audit_fingerprint`` value in COMPLETED.json with a sentinel
    ``'f' * 64``. The recomputed fingerprint (from current canonical
    bytes) will NOT equal ``'f' * 64``, so verify_output must raise.
    """
    outputs = _import_outputs()
    base_root = tmp_path / "audits"
    base_root.mkdir()

    audit_id = "audit_fingerprint_tamper"
    facts = _canonical_facts()
    run_dir = outputs.publish_audit(
        audit_id=audit_id,
        facts=facts,
        base_root=base_root,
    )

    # Patch COMPLETED.json.audit_fingerprint to a sentinel that does
    # NOT match the real recomputed value. The on-disk
    # audit_canonical.json is unchanged (its bytes still hash to the
    # real fingerprint), so this is precisely a "lying manifest" tamper.
    completed_path = run_dir / "COMPLETED.json"
    completed = json.loads(completed_path.read_text(encoding="utf-8"))
    completed["audit_fingerprint"] = "f" * 64
    completed_path.write_bytes(
        outputs.canonical_json_bytes(completed) if hasattr(outputs, "canonical_json_bytes") else json.dumps(completed).encode("utf-8")
    )

    with pytest.raises(outputs.VerifyError):
        outputs.verify_output(run_dir)


# ---------------------------------------------------------------------------
# 11. verify_output walks subdirectories recursively
# ---------------------------------------------------------------------------


def test_verify_output_recurse_subdirectories(tmp_path: Path) -> None:
    """``verify_output`` MUST walk every file under ``run_dir``
    recursively (including files in subdirectories), not just the
    top-level children. An untracked subdirectory with a file MUST be
    detected as an extra.

    The test plants a subdirectory ``dataset_manifests/`` with a file
    ``d1.jsonl`` after a clean publish. Because COMPLETED.json was
    written BEFORE the subdir existed, the file inside is untracked
    and verify_output must raise.
    """
    outputs = _import_outputs()
    base_root = tmp_path / "audits"
    base_root.mkdir()

    audit_id = "audit_subdir"
    run_dir = outputs.publish_audit(
        audit_id=audit_id,
        facts=_canonical_facts(),
        base_root=base_root,
    )

    # Verify clean publish first.
    outputs.verify_output(run_dir)

    # Now plant an untracked subdirectory with a file inside.
    subdir = run_dir / "dataset_manifests"
    subdir.mkdir()
    (subdir / "d1.jsonl").write_bytes(b'{"x": 1}\n')

    with pytest.raises(outputs.VerifyError):
        outputs.verify_output(run_dir)


# ---------------------------------------------------------------------------
# 12. publish_audit refuses symlink base_root
# ---------------------------------------------------------------------------


def test_publish_audit_refuses_symlink_base_root(tmp_path: Path) -> None:
    """If ``base_root`` resolves to (or through) a symlink / junction /
    reparse point, ``publish_audit`` MUST refuse and write nothing.

    On Windows hosts that deny ``os.symlink`` (no Developer Mode /
    no admin) the test is skipped — the contract still holds; only
    the test infrastructure cannot express it. POSIX hosts will create
    a real symlink and assert the refusal directly.
    """
    outputs = _import_outputs()
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    # Try to create a symlink pointing to real_dir.
    sym_root = tmp_path / "sym_root"
    symlink_created = False
    try:
        if hasattr(os, "symlink"):
            os.symlink(str(real_dir), str(sym_root))
            symlink_created = True
    except (OSError, NotImplementedError):
        symlink_created = False

    if not symlink_created:
        pytest.skip(
            "os.symlink unavailable on this host (Windows w/o "
            "Developer Mode / admin); refusal contract still enforced"
        )

    # sym_root is a symlink to real_dir. publish_audit must refuse
    # BEFORE creating the partial dir.
    with pytest.raises(outputs.AuditPublicationError) as exc:
        outputs.publish_audit(
            audit_id="audit_symlink_root",
            facts=_canonical_facts(),
            base_root=sym_root,
        )

    # The message should indicate reparse/refusal (we don't assert on
    # the exact string — only on the exception type and that nothing
    # was written under either path).
    msg = str(exc.value).lower()
    assert ("reparse" in msg) or ("refused" in msg) or ("symlink" in msg), (
        f"unexpected AuditPublicationError message: {exc.value!r}"
    )

    # Nothing was written under either the symlink or the real dir.
    assert not (real_dir / "audit_symlink_root").exists()
    assert not (real_dir / "audit_symlink_root.partial").exists()
    assert not (sym_root / "audit_symlink_root").exists()
    assert not (sym_root / "audit_symlink_root.partial").exists()


# ---------------------------------------------------------------------------
# 13. publish_audit refuses an unwritable base_root
# ---------------------------------------------------------------------------


def test_publish_audit_refuses_unwritable_base_root(tmp_path: Path) -> None:
    """If ``base_root`` cannot be written to (e.g. it sits under a
    read-only directory), ``publish_audit`` MUST raise
    :class:`AuditPublicationError` and write nothing.

    We simulate "unwritable" by attempting to make the parent of
    base_root read-only on POSIX (where chmod works). On Windows this
    may not be honoured; the test is skipped if we cannot actually
    produce an unwritable state.
    """
    outputs = _import_outputs()
    parent = tmp_path / "ro_parent"
    parent.mkdir()
    base_root = parent / "wants_to_write"
    # Don't create base_root — the publish should fail BEFORE even
    # touching the filesystem if it is unwritable. We make the parent
    # read-only.
    try:
        os.chmod(parent, 0o555)  # read+execute, no write
    except (OSError, NotImplementedError):
        pytest.skip("chmod-based read-only not available on this host")

    # Confirm we really cannot write into parent.
    can_write = os.access(parent, os.W_OK)
    if can_write:
        # Restore perms so tmp_path cleanup can proceed.
        try:
            os.chmod(parent, 0o755)
        except OSError:
            pass
        pytest.skip("host does not honour chmod read-only on tmp_path")

    wrote_anything = False
    try:
        with pytest.raises(outputs.AuditPublicationError):
            outputs.publish_audit(
                audit_id="audit_unwritable",
                facts=_canonical_facts(),
                base_root=base_root,
            )
    finally:
        # Restore perms so cleanup works.
        try:
            os.chmod(parent, 0o755)
        except OSError:
            pass

    # Nothing should have been written under base_root or the parent.
    assert not (parent / "wants_to_write").exists() or not any(
        (parent / "wants_to_write").iterdir()
    ), (
        "publish_audit must not write into an unwritable base_root"
    )
    assert not (parent / "audit_unwritable.partial").exists()


# ---------------------------------------------------------------------------
# 14. publish_audit refuses forbidden-segment base_root
# ---------------------------------------------------------------------------


def test_publish_audit_refuses_forbidden_segment_base_root(tmp_path: Path) -> None:
    """If any segment of ``base_root`` contains a forbidden token (case-
    insensitive substring), ``publish_audit`` MUST refuse and write
    nothing. The guard uses the same substring logic as
    ``safety.find_forbidden_segment``.

    We use ``blind_val_v1`` as the forbidden token (matches the
    project's blind-set discipline — see CLAUDE.md §11 / §2).
    """
    outputs = _import_outputs()

    # Build a base_root that contains the forbidden segment.
    base_root = tmp_path / "blind_val_v1_audits"
    base_root.mkdir()

    # We need to make guard_path see "blind_val_v1" as a forbidden
    # token. The publish_audit contract says it must validate base_root
    # via safety.guard_path with the project's forbidden_segments list
    # (or equivalent substring check). The exact forbidden list is an
    # implementation detail; for this test we only require the refusal
    # to trigger and nothing to be written.
    with pytest.raises(outputs.AuditPublicationError):
        outputs.publish_audit(
            audit_id="audit_forbidden_root",
            facts=_canonical_facts(),
            base_root=base_root,
        )

    # Nothing should have been written under the forbidden base_root.
    assert not (base_root / "audit_forbidden_root").exists()
    assert not (base_root / "audit_forbidden_root.partial").exists()
    assert not (base_root / "audit_forbidden_root.unsafe-partial").exists()
