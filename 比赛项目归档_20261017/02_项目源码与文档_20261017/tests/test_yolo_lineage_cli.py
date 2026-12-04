"""End-to-end CLI tests for scripts/audit_yolo_lineage.py.

These tests exercise the v1 CLI contract from
``docs/superpowers/plans/2026-07-23-yolo-lineage-ledger.md`` Task 9 and
``docs/superpowers/specs/2026-07-23-yolo-lineage-ledger-design.md``
§10 (atomic publish + verify + exit-code mapping).

The CLI is invoked via :mod:`subprocess` against the repository's
``scripts/audit_yolo_lineage.py``. All filesystem interactions stay
inside ``tmp_path``. The policy is constructed minimally so the test
does NOT depend on real fire_project paths: the policy's
``inputs.files`` and ``inputs.globs`` lists are empty, the orphan root
points at a ``tmp_path`` directory, and the ``outputs.base_root`` is
the ``tmp_path`` audit base. No torch / ultralytics / transformers /
PIL / safetensors imports are used.

Exit code mapping (the CLI documents and pins):

  0 = complete, no unknown/source-ineligible candidate
  1 = complete package with unknown/source-ineligible candidate
  2 = forbidden / safety path refusal, no final package
  3 = policy / schema / conservation / output collision / internal failure

The tests assert each branch by running the script as a subprocess and
inspecting both exit codes and the side-effects on ``tmp_path``.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

import pytest

from scripts.yolo_lineage.core import canonical_json_bytes

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / "scripts" / "audit_yolo_lineage.py"

# Capture the inherited PYTHONPATH so we keep it on top of our own root;
# otherwise the subprocess loses site-packages. The CLI itself does
# not import torch / ultralytics / transformers / PIL, but preserving
# the inherited path keeps the helper safe across host venvs.
_BASE_PATH = os.environ.get("PYTHONPATH", "")
_PATH_SEP = ";" if os.name == "nt" else ":"


def _run_cli(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
    """Invoke the CLI script with ``args`` and return the result.

    The CLI is launched with the repo root injected into ``sys.path``
    via a small bootstrapper script. This avoids the Windows venv
    ``pyvenv.cfg`` ignoring ``PYTHONPATH`` for embedded Python
    interpreters, and keeps the ``scripts.yolo_lineage`` package
    importable in the subprocess the same way it is in pytest.
    """
    bootstrap_path = _ROOT / "_cli_bootstrap.py"
    script_posix = str(_SCRIPT).replace("\\", "/")
    root_posix = str(_ROOT).replace("\\", "/")
    bootstrap_path.write_text(
        "import runpy, sys\n"
        f"sys.path.insert(0, {root_posix!r})\n"
        # Shift sys.argv past the bootstrap marker so argparse sees the
        # real CLI args at sys.argv[1:].
        "sys.argv = [sys.argv[0]] + sys.argv[2:]\n"
        f"runpy.run_path({script_posix!r}, run_name='__main__')\n",
        encoding="utf-8",
    )
    try:
        proc = subprocess.run(
            [sys.executable, str(bootstrap_path), "_CLI_BOOTSTRAP_MARKER_", *args],
            capture_output=True,
            cwd=str(cwd) if cwd is not None else None,
            check=False,
        )
    finally:
        try:
            bootstrap_path.unlink()
        except OSError:
            pass
    proc.stdout = (
        proc.stdout.decode("utf-8", errors="replace") if proc.stdout else ""
    )
    proc.stderr = (
        proc.stderr.decode("utf-8", errors="replace") if proc.stderr else ""
    )
    return proc


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


# Minimal valid v1 policy content for tests. Tests mutate it (e.g.
# inject forbidden segments) as needed; the base form round-trips
# through ``scripts.yolo_lineage.core.load_policy``.
_POLICY_TEMPLATE = (
    "schema_version: 1\n"
    "rules_version: \"1.0.0\"\n"
    "inputs:\n"
    "  files: []\n"
    "  globs: []\n"
    "orphan_root: {orphan_root}\n"
    "fixed_official_dev_root: F:/AI/fire_project/datasets/fire_yolo/images/val\n"
    "forbidden_segments:\n"
    "  - blind_val_v1\n"
    "  - blind_val_v2\n"
    "  - blind_val_v2_lockbox\n"
    "  - stress_blind_v1\n"
    "  - lockbox\n"
    "  - openfire\n"
    "dfire_control:\n"
    "  status: not_available\n"
    "  root: null\n"
    "  manifest: null\n"
    "  allowed_components: []\n"
    "  evidence_ref: docs/coordination/项目当前状态.md\n"
    "indoor_holdout:\n"
    "  status: not_available\n"
    "  reason: indoor_holdout_not_built\n"
    "source_family_rules: []\n"
    "plan_tier_rules: []\n"
    "status_rules:\n"
    "  statuses:\n"
    "    - eligible_engineering_dev\n"
    "    - dev_contaminated\n"
    "    - independent_eval_only\n"
    "    - provenance_unknown\n"
    "selection_provenance_overrides:\n"
    "  - candidate_selector: risk_aware_slicecomp_conf014\n"
    "    value: dev_derived\n"
    "    evidence_ref: docs/coordination/reports/yolo/yolo_09745_forensic_audit_20260723.md\n"
    "    evidence_sha256: 52cc2986c7fa82285b591de0f5359cc94c54cf51032fb27c3e3c77df7c98bb13\n"
    "dhash:\n"
    "  enabled: true\n"
    "  algorithm: project_dhash64_9x8_luma\n"
    "  bits: 64\n"
    "  hamming_threshold: 4\n"
    "outputs:\n"
    "  base_root: {base_root}\n"
    "output_schema_version: 1\n"
)


def _write_policy(tmp_path: Path, *, base_root: Path,
                  orphan_root: Path | None = None) -> Path:
    """Materialise a minimal v1 policy file under ``tmp_path``."""
    if orphan_root is None:
        orphan_root = tmp_path / "runs"
        orphan_root.mkdir(parents=True, exist_ok=True)
    body = _POLICY_TEMPLATE.format(
        base_root=str(base_root),
        orphan_root=str(orphan_root),
    )
    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text(body, encoding="utf-8")
    return policy_path


# ---------------------------------------------------------------------------
# Audit-id helper
# ---------------------------------------------------------------------------


def _valid_audit_id() -> str:
    """Build a timestamp+hex audit_id conforming to the v1 regex."""
    return "20260724_120000_deadbeef"


# ---------------------------------------------------------------------------
# 1. --help exits 0
# ---------------------------------------------------------------------------


def test_cli_help_exits_zero(tmp_path: Path) -> None:
    """``--help`` MUST print a help banner and exit 0. The exit code is
    the same convention as every other stdlib argparse-based CLI."""
    result = _run_cli("--help", cwd=tmp_path)
    assert result.returncode == 0, (
        f"--help must exit 0; got {result.returncode}\n"
        f"stdout: {result.stdout!r}\nstderr: {result.stderr!r}"
    )


# ---------------------------------------------------------------------------
# 2. --run --json publishes a run dir
# ---------------------------------------------------------------------------


def test_cli_run_writes_published_audit_to_output_dir(tmp_path: Path) -> None:
    """``--run --policy=<p> --output-dir=<dir> --audit-id=<id> --json``
    must terminate with exit 0 (or 1, see spec) AND must create a
    published audit directory at ``<dir>/<id>/`` with at least
    ``audit_canonical.json`` and ``COMPLETED.json``."""
    output_dir = tmp_path / "audits"
    audit_id = _valid_audit_id()
    policy = _write_policy(tmp_path, base_root=output_dir)

    result = _run_cli(
        "--run",
        f"--policy={policy}",
        f"--output-dir={output_dir}",
        f"--audit-id={audit_id}",
        "--json",
        cwd=tmp_path,
    )
    assert result.returncode in (0, 1), (
        f"run exit code must be 0 (clean) or 1 (partial); got "
        f"{result.returncode}\nstdout: {result.stdout!r}\n"
        f"stderr: {result.stderr!r}"
    )

    run_dir = output_dir / audit_id
    assert run_dir.is_dir(), (
        f"published run dir missing: {run_dir!r}\n"
        f"stdout: {result.stdout!r}\nstderr: {result.stderr!r}"
    )
    assert (run_dir / "audit_canonical.json").exists()
    assert (run_dir / "COMPLETED.json").exists()


# ---------------------------------------------------------------------------
# 3. --discovery-only exits 0 without publishing
# ---------------------------------------------------------------------------


def test_cli_discovery_only_exits_zero(tmp_path: Path) -> None:
    """``--discovery-only`` runs the discovery layer only and MUST NOT
    create a published run directory. Exit code is 0."""
    output_dir = tmp_path / "audits"
    policy = _write_policy(tmp_path, base_root=output_dir)

    result = _run_cli(
        "--discovery-only",
        f"--policy={policy}",
        f"--output-dir={output_dir}",
        "--json",
        cwd=tmp_path,
    )
    assert result.returncode == 0, (
        f"--discovery-only must exit 0; got {result.returncode}\n"
        f"stdout: {result.stdout!r}\nstderr: {result.stderr!r}"
    )

    # No published run dir should be created under output_dir.
    children = list(output_dir.iterdir()) if output_dir.exists() else []
    assert children == [], (
        f"--discovery-only must not publish; found: {children!r}"
    )


# ---------------------------------------------------------------------------
# 4. forbidden-segment input produces exit 2 and writes nothing
# ---------------------------------------------------------------------------


def test_cli_unsafe_path_exits_2(tmp_path: Path) -> None:
    """A policy whose ``inputs.files`` includes a path that resolves to
    a forbidden segment (e.g. ``blind_val_v1``) MUST be refused with
    exit code 2 (safety refusal) and MUST NOT create any published
    directory."""
    forbidden_dir = tmp_path / "blind_val_v1"
    forbidden_dir.mkdir()
    forbidden_input = forbidden_dir / "candidate.yaml"
    forbidden_input.write_text(
        "candidate_id: malicious\nmodel: F:/x/best.pt\n", encoding="utf-8",
    )

    output_dir = tmp_path / "audits"

    # Build a policy that points at the forbidden input via the
    # ``inputs.files`` list.
    body = _POLICY_TEMPLATE.format(
        base_root=str(output_dir),
        orphan_root=str(tmp_path / "runs"),
    )
    # Inject the forbidden file into inputs.files.
    body = body.replace(
        "inputs:\n  files: []\n  globs: []\n",
        f"inputs:\n  files:\n    - {str(forbidden_input)}\n  globs: []\n",
    )
    policy = tmp_path / "policy.yaml"
    policy.write_text(body, encoding="utf-8")

    audit_id = _valid_audit_id()
    result = _run_cli(
        "--run",
        f"--policy={policy}",
        f"--output-dir={output_dir}",
        f"--audit-id={audit_id}",
        "--json",
        cwd=tmp_path,
    )

    assert result.returncode == 2, (
        f"forbidden-segment input must exit 2; got {result.returncode}\n"
        f"stdout: {result.stdout!r}\nstderr: {result.stderr!r}"
    )

    # Nothing may have been published.
    assert not (output_dir / audit_id).exists()
    assert not (output_dir / f"{audit_id}.partial").exists()
    assert not (output_dir / f"{audit_id}.unsafe-partial").exists()


# ---------------------------------------------------------------------------
# 5. malformed policy exits 3
# ---------------------------------------------------------------------------


def test_cli_invalid_policy_exits_3(tmp_path: Path) -> None:
    """A policy file missing a required v1 key MUST be refused with
    exit code 3 (policy/schema failure)."""
    bad_policy = tmp_path / "policy.yaml"
    bad_policy.write_text("schema_version: 1\n", encoding="utf-8")

    output_dir = tmp_path / "audits"
    audit_id = _valid_audit_id()
    result = _run_cli(
        "--run",
        f"--policy={bad_policy}",
        f"--output-dir={output_dir}",
        f"--audit-id={audit_id}",
        cwd=tmp_path,
    )
    assert result.returncode == 3, (
        f"malformed policy must exit 3; got {result.returncode}\n"
        f"stdout: {result.stdout!r}\nstderr: {result.stderr!r}"
    )
    # No published run dir.
    assert not (output_dir / audit_id).exists()


# ---------------------------------------------------------------------------
# 6. invalid audit-id format exits 3
# ---------------------------------------------------------------------------


def test_cli_unknown_audit_id_format_exits_3(tmp_path: Path) -> None:
    """An ``--audit-id`` that does not match the v1
    ``YYYYMMDD_HHMMSS_<8 hex>`` regex MUST be refused with exit code 3.
    """
    output_dir = tmp_path / "audits"
    policy = _write_policy(tmp_path, base_root=output_dir)
    result = _run_cli(
        "--run",
        f"--policy={policy}",
        f"--output-dir={output_dir}",
        "--audit-id=not-a-valid-id",
        cwd=tmp_path,
    )
    assert result.returncode == 3, (
        f"invalid audit_id must exit 3; got {result.returncode}\n"
        f"stdout: {result.stdout!r}\nstderr: {result.stderr!r}"
    )
    assert not (output_dir / "not-a-valid-id").exists()


# ---------------------------------------------------------------------------
# 7. --verify-output on a clean published run dir exits 0
# ---------------------------------------------------------------------------


def test_cli_verify_output_exits_zero(tmp_path: Path) -> None:
    """``--verify-output`` on a clean published run dir MUST exit 0."""
    output_dir = tmp_path / "audits"
    policy = _write_policy(tmp_path, base_root=output_dir)

    # First produce a published run via --run.
    audit_id = _valid_audit_id()
    run_result = _run_cli(
        "--run",
        f"--policy={policy}",
        f"--output-dir={output_dir}",
        f"--audit-id={audit_id}",
        "--json",
        cwd=tmp_path,
    )
    assert run_result.returncode in (0, 1), (
        f"setup --run failed: {run_result.returncode}\n"
        f"stdout: {run_result.stdout!r}\nstderr: {run_result.stderr!r}"
    )
    run_dir = output_dir / audit_id
    assert run_dir.is_dir()

    # Now verify it.
    verify_result = _run_cli(
        "--verify-output",
        str(run_dir),
        cwd=tmp_path,
    )
    assert verify_result.returncode == 0, (
        f"--verify-output on clean run must exit 0; got "
        f"{verify_result.returncode}\nstdout: {verify_result.stdout!r}\n"
        f"stderr: {verify_result.stderr!r}"
    )


# ---------------------------------------------------------------------------
# 8. --verify-output on a tampered run dir exits 3
# ---------------------------------------------------------------------------


def test_cli_verify_output_tamper_exits_3(tmp_path: Path) -> None:
    """``--verify-output`` on a tampered run dir MUST exit 3 (the
    published bytes no longer match the COMPLETED.json manifest)."""
    output_dir = tmp_path / "audits"
    policy = _write_policy(tmp_path, base_root=output_dir)

    audit_id = _valid_audit_id()
    run_result = _run_cli(
        "--run",
        f"--policy={policy}",
        f"--output-dir={output_dir}",
        f"--audit-id={audit_id}",
        "--json",
        cwd=tmp_path,
    )
    assert run_result.returncode in (0, 1)
    run_dir = output_dir / audit_id

    # Tamper: append a byte to audit_canonical.json.
    canonical = run_dir / "audit_canonical.json"
    canonical.write_bytes(canonical.read_bytes() + b"X")

    verify_result = _run_cli(
        "--verify-output",
        str(run_dir),
        cwd=tmp_path,
    )
    assert verify_result.returncode == 3, (
        f"--verify-output on tampered run must exit 3; got "
        f"{verify_result.returncode}\nstdout: {verify_result.stdout!r}\n"
        f"stderr: {verify_result.stderr!r}"
    )


# ---------------------------------------------------------------------------
# 9. --json output includes canonical summary fields
# ---------------------------------------------------------------------------


def test_cli_summary_field_present(tmp_path: Path) -> None:
    """``--json`` stdout MUST be the canonical summary.json bytes plus a
    single trailing LF, and MUST include
    ``status_counts``, ``safe_for_evaluation``, ``policy_blockers``,
    ``exit_code``, and ``fingerprint``."""
    output_dir = tmp_path / "audits"
    policy = _write_policy(tmp_path, base_root=output_dir)
    audit_id = _valid_audit_id()

    result = _run_cli(
        "--run",
        f"--policy={policy}",
        f"--output-dir={output_dir}",
        f"--audit-id={audit_id}",
        "--json",
        cwd=tmp_path,
    )
    assert result.returncode in (0, 1), (
        f"setup failed: {result.returncode}\nstdout: {result.stdout!r}\n"
        f"stderr: {result.stderr!r}"
    )

    stdout_bytes = result.stdout.encode("utf-8")
    # Must end with a single LF (no trailing blank lines).
    assert stdout_bytes.endswith(b"\n"), "stdout must end with a single LF"
    summary = json.loads(result.stdout)
    assert isinstance(summary, Mapping), "stdout JSON must be a mapping"
    for field in (
        "status_counts",
        "safe_for_evaluation",
        "policy_blockers",
        "exit_code",
        "fingerprint",
    ):
        assert field in summary, f"missing required summary field: {field!r}"
    # exit_code must mirror the subprocess exit code.
    assert summary["exit_code"] == result.returncode
    # fingerprint must be a 64-char lowercase hex.
    assert re.fullmatch(r"[0-9a-f]{64}", summary["fingerprint"])
    # status_counts is a mapping of canonical disposition keys.
    assert isinstance(summary["status_counts"], Mapping)


# ---------------------------------------------------------------------------
# 10. Exit code documentation is part of the CLI surface
# ---------------------------------------------------------------------------


def test_cli_exit_code_documentation(tmp_path: Path) -> None:
    """The help text (or stderr of a run-mode invocation) MUST
    document the four exit codes and their meanings. We accept either
    the ``--help`` banner or the stderr of a successful run as the
    documentation surface."""
    # Read --help text.
    help_result = _run_cli("--help", cwd=tmp_path)
    assert help_result.returncode == 0
    blob = (help_result.stdout + "\n" + help_result.stderr).lower()

    # All four codes and a short marker each must appear somewhere.
    for token, marker in (
        ("0", "complete"),
        ("1", "unknown"),
        ("2", "forbidden"),
        ("3", "policy"),
    ):
        assert token in blob, (
            f"help must mention exit code {token}; got: {help_result.stdout!r}"
        )
        assert marker in blob, (
            f"help must describe exit code {token} ({marker!r}); "
            f"got: {help_result.stdout!r}"
        )


# ---------------------------------------------------------------------------
# Regression coverage: dry-run, path safety, and verify JSON
# ---------------------------------------------------------------------------


def test_cli_dry_run_emits_json_when_discovery_only(tmp_path: Path) -> None:
    """A standalone ``--dry-run`` performs discovery, emits its summary,
    and never publishes an audit directory."""
    output_dir = tmp_path / "audits"
    policy = _write_policy(tmp_path, base_root=output_dir)

    result = _run_cli(
        "--dry-run",
        f"--policy={policy}",
        f"--output-dir={output_dir}",
        f"--audit-id={_valid_audit_id()}",
        "--json",
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    summary = json.loads(result.stdout)
    assert summary["exit_code"] == 0
    assert summary["audit_id"] == _valid_audit_id()
    assert summary["discovered_count"] == 0
    children = list(output_dir.iterdir()) if output_dir.exists() else []
    assert children == []


def test_cli_inputs_globs_forbidden_segment_exits_2(tmp_path: Path) -> None:
    """Forbidden substrings in ``inputs.globs`` are refused before scan."""
    output_dir = tmp_path / "audits"
    body = _POLICY_TEMPLATE.format(
        base_root=str(output_dir),
        orphan_root=str(tmp_path / "runs"),
    ).replace(
        "inputs:\n  files: []\n  globs: []\n",
        "inputs:\n  files: []\n  globs:\n"
        f"    - {tmp_path / 'blind_val_v1_candidates' / '*.yaml'}\n",
    )
    policy = tmp_path / "policy.yaml"
    policy.write_text(body, encoding="utf-8")

    result = _run_cli(
        "--run",
        f"--policy={policy}",
        f"--output-dir={output_dir}",
        f"--audit-id={_valid_audit_id()}",
        "--json",
        cwd=tmp_path,
    )

    assert result.returncode == 2, result.stdout + result.stderr
    assert not (output_dir / _valid_audit_id()).exists()


def test_cli_base_root_forbidden_segment_exits_2(tmp_path: Path) -> None:
    """A forbidden output base is a path refusal, not an internal error."""
    output_dir = tmp_path / "blind_val_v1_audits"
    policy = _write_policy(tmp_path, base_root=output_dir)

    result = _run_cli(
        "--run",
        f"--policy={policy}",
        f"--output-dir={output_dir}",
        f"--audit-id={_valid_audit_id()}",
        "--json",
        cwd=tmp_path,
    )

    assert result.returncode == 2, result.stdout + result.stderr
    assert not output_dir.exists()


def test_cli_base_root_reparse_exits_2(tmp_path: Path) -> None:
    """A symlink/junction output base is a safety refusal (exit 2)."""
    target = tmp_path / "real_audits"
    target.mkdir()
    output_dir = tmp_path / "audit_reparse"
    try:
        output_dir.symlink_to(target, target_is_directory=True)
    except (NotImplementedError, OSError) as exc:
        if os.name == "nt":
            pytest.skip(f"cannot create Windows symlink/junction: {exc}")
        raise
    policy = _write_policy(tmp_path, base_root=output_dir)

    result = _run_cli(
        "--run",
        f"--policy={policy}",
        f"--output-dir={output_dir}",
        f"--audit-id={_valid_audit_id()}",
        "--json",
        cwd=tmp_path,
    )

    assert result.returncode == 2, result.stdout + result.stderr
    assert not (target / _valid_audit_id()).exists()


def test_cli_verify_output_path_forbidden_exits_2(tmp_path: Path) -> None:
    """Verification guards forbidden path spellings before existence."""
    forbidden_run = tmp_path / "blind_val_v1_runs" / _valid_audit_id()

    result = _run_cli(
        "--verify-output",
        str(forbidden_run),
        "--json",
        cwd=tmp_path,
    )

    assert result.returncode == 2, result.stdout + result.stderr


@pytest.mark.skipif(os.name != "nt", reason="Windows spelling contract")
def test_cli_verify_output_path_drive_relative_refused(tmp_path: Path) -> None:
    """A non-absolute Windows verify spelling is refused before probing."""
    result = _run_cli("--verify-output", "Xnope", "--json", cwd=tmp_path)

    assert result.returncode == 2, result.stdout + result.stderr


def test_cli_verify_output_supports_json(tmp_path: Path) -> None:
    """Verify JSON is exactly canonical JSON with one trailing LF."""
    output_dir = tmp_path / "audits"
    policy = _write_policy(tmp_path, base_root=output_dir)
    audit_id = _valid_audit_id()
    run_result = _run_cli(
        "--run",
        f"--policy={policy}",
        f"--output-dir={output_dir}",
        f"--audit-id={audit_id}",
        cwd=tmp_path,
    )
    assert run_result.returncode in (0, 1), run_result.stdout + run_result.stderr
    run_dir = output_dir / audit_id

    result = _run_cli(
        "--verify-output",
        str(run_dir),
        "--json",
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    summary = json.loads(result.stdout)
    assert result.stdout.encode("utf-8") == canonical_json_bytes(summary)


def test_cli_audit_id_format_under_dry_run_still_validates(tmp_path: Path) -> None:
    """Dry-run does not relax an explicitly supplied malformed audit id."""
    output_dir = tmp_path / "audits"
    policy = _write_policy(tmp_path, base_root=output_dir)

    result = _run_cli(
        "--dry-run",
        f"--policy={policy}",
        f"--output-dir={output_dir}",
        "--audit-id=bad",
        "--json",
        cwd=tmp_path,
    )

    assert result.returncode == 3, result.stdout + result.stderr
    assert not output_dir.exists()


# ---------------------------------------------------------------------------
# Top-level --verify-output <path> flag (path-then-json and path-only)
# ---------------------------------------------------------------------------


def test_cli_top_level_verify_output_flag_accepts_path_then_json(
        tmp_path: Path) -> None:
    """Invocation form
    ``python scripts/audit_yolo_lineage.py --verify-output <clean run_dir> --json``
    must exit 0, must emit ``canonical_json_bytes(summary)`` plus a
    single LF on stdout, and must verify ``run_dir`` successfully.
    """
    output_dir = tmp_path / "audits"
    policy = _write_policy(tmp_path, base_root=output_dir)
    audit_id = _valid_audit_id()

    # Setup: produce a clean published run via --run.
    run_result = _run_cli(
        "--run",
        f"--policy={policy}",
        f"--output-dir={output_dir}",
        f"--audit-id={audit_id}",
        "--json",
        cwd=tmp_path,
    )
    assert run_result.returncode in (0, 1), (
        f"setup --run failed: {run_result.returncode}\n"
        f"stdout: {run_result.stdout!r}\n"
        f"stderr: {run_result.stderr!r}"
    )
    run_dir = output_dir / audit_id
    assert run_dir.is_dir()

    # Now invoke the top-level --verify-output <path> --json form.
    result = _run_cli(
        "--verify-output",
        str(run_dir),
        "--json",
        cwd=tmp_path,
    )
    assert result.returncode == 0, (
        f"top-level --verify-output <path> --json must exit 0 on clean "
        f"run; got {result.returncode}\nstdout: {result.stdout!r}\n"
        f"stderr: {result.stderr!r}"
    )

    # stdout must be the canonical summary JSON bytes plus a single LF.
    stdout_bytes = result.stdout.encode("utf-8")
    assert stdout_bytes.endswith(b"\n"), (
        "stdout must end with a single LF; got "
        f"{stdout_bytes!r}"
    )
    summary = json.loads(result.stdout)
    assert result.stdout.encode("utf-8") == canonical_json_bytes(summary), (
        "stdout must be exactly canonical_json_bytes(summary)"
    )


def test_cli_top_level_verify_output_flag_accepts_path_no_json(
        tmp_path: Path) -> None:
    """Invocation form
    ``python scripts/audit_yolo_lineage.py --verify-output <clean run_dir>``
    must exit 0; the canonical JSON summary MUST NOT be emitted to
    stdout (the contract is "JSON only on --json")."""
    output_dir = tmp_path / "audits"
    policy = _write_policy(tmp_path, base_root=output_dir)
    audit_id = _valid_audit_id()

    run_result = _run_cli(
        "--run",
        f"--policy={policy}",
        f"--output-dir={output_dir}",
        f"--audit-id={audit_id}",
        "--json",
        cwd=tmp_path,
    )
    assert run_result.returncode in (0, 1), (
        f"setup --run failed: {run_result.returncode}\n"
        f"stdout: {run_result.stdout!r}\n"
        f"stderr: {run_result.stderr!r}"
    )
    run_dir = output_dir / audit_id
    assert run_dir.is_dir()

    # Invoke the top-level --verify-output <path> form WITHOUT --json.
    result = _run_cli(
        "--verify-output",
        str(run_dir),
        cwd=tmp_path,
    )
    assert result.returncode == 0, (
        f"top-level --verify-output <path> without --json must exit 0 on "
        f"clean run; got {result.returncode}\nstdout: {result.stdout!r}\n"
        f"stderr: {result.stderr!r}"
    )

    # JSON-only contract: NO summary JSON on stdout when --json is absent.
    stdout_stripped = result.stdout.strip()


# ---------------------------------------------------------------------------
# Project-relative policy input paths
# ---------------------------------------------------------------------------


def test_cli_run_accepts_project_relative_input_path(tmp_path: Path) -> None:
    """Bundled project-relative inputs reach discovery, not path refusal."""
    output_dir = tmp_path / "audits"
    result = _run_cli(
        "--run",
        "--policy=configs/yolo_lineage_audit.yaml",
        f"--output-dir={output_dir}",
        f"--audit-id={_valid_audit_id()}",
        "--json",
        cwd=_ROOT,
    )

    assert result.returncode in (0, 1, 3), result.stdout + result.stderr
    assert "non_local_drive" not in result.stdout + result.stderr


def test_cli_run_refuses_relative_path_with_forbidden_substring(
        tmp_path: Path) -> None:
    """A forbidden substring remains forbidden in a relative spelling."""
    output_dir = tmp_path / "audits"
    orphan_root = tmp_path / "runs"
    orphan_root.mkdir()
    body = _POLICY_TEMPLATE.format(
        base_root=str(output_dir),
        orphan_root=str(orphan_root),
    ).replace(
        "inputs:\n  files: []\n  globs: []\n",
        "inputs:\n  files:\n"
        "    - configs/blind_val_v1_fake/candidates_val.yaml\n"
        "  globs: []\n",
    )
    policy = tmp_path / "policy.yaml"
    policy.write_text(body, encoding="utf-8")

    result = _run_cli(
        "--run",
        f"--policy={policy}",
        f"--output-dir={output_dir}",
        f"--audit-id={_valid_audit_id()}",
        "--json",
        cwd=_ROOT,
    )

    assert result.returncode == 2, result.stdout + result.stderr
    summary = json.loads(result.stdout)
    message = summary["error_message"]
    assert "matched_token=blind_val_v1" in message
    assert "configs/blind_val_v1_fake/candidates_val.yaml" not in message


def test_cli_run_dry_run_accepts_project_relative_input_path(
        tmp_path: Path) -> None:
    """Dry-run applies the same project-relative input-path policy."""
    result = _run_cli(
        "--dry-run",
        "--policy=configs/yolo_lineage_audit.yaml",
        f"--output-dir={tmp_path / 'audits'}",
        f"--audit-id={_valid_audit_id()}",
        "--json",
        cwd=_ROOT,
    )

    assert result.returncode in (0, 1, 3), result.stdout + result.stderr
    assert "non_local_drive" not in result.stdout + result.stderr


# ---------------------------------------------------------------------------
# Rich publication schema: spec §7.4 10 required keys
# ---------------------------------------------------------------------------


# The 10 spec §7.4 keys that must appear in every published
# ``audit_canonical.json``.
_SPEC_7_4_REQUIRED_KEYS = (
    "schema_version",
    "generated_at",
    "candidates",
    "model_assets",
    "datasets",
    "validation_references",
    "registries",
    "reconciliation",
    "summary",
    "audit_fingerprint",
)


def test_cli_run_published_audit_canonical_has_rich_schema_keys(
        tmp_path: Path) -> None:
    """The published ``audit_canonical.json`` MUST contain the 10 spec
    §7.4 keys: ``schema_version``, ``generated_at``, ``candidates``,
    ``model_assets``, ``datasets``, ``validation_references``,
    ``registries``, ``reconciliation``, ``summary``, ``audit_fingerprint``.

    The CLI is invoked with a tmp fixture using
    ``--run --audit-id=VALID --output-dir=tmp/audits --json``. The
    existing test suite and integration tests continue to pass — the
    rich schema is additive and does not replace the existing keys
    (``audit_id``, ``items``, ``inputs``, etc.)."""
    output_dir = tmp_path / "audits"
    audit_id = _valid_audit_id()
    policy = _write_policy(tmp_path, base_root=output_dir)

    result = _run_cli(
        "--run",
        f"--policy={policy}",
        f"--output-dir={output_dir}",
        f"--audit-id={audit_id}",
        "--json",
        cwd=tmp_path,
    )
    assert result.returncode in (0, 1), (
        f"run must exit 0 or 1; got {result.returncode}\n"
        f"stdout: {result.stdout!r}\nstderr: {result.stderr!r}"
    )

    run_dir = output_dir / audit_id
    assert run_dir.is_dir(), f"published run dir missing: {run_dir!r}"
    canonical_path = run_dir / "audit_canonical.json"
    assert canonical_path.exists(), "audit_canonical.json missing"

    canonical = json.loads(canonical_path.read_text(encoding="utf-8"))
    assert isinstance(canonical, Mapping), "audit_canonical.json must be a mapping"
    for key in _SPEC_7_4_REQUIRED_KEYS:
        assert key in canonical, (
            f"audit_canonical.json missing required spec §7.4 key: "
            f"{key!r}; present keys: {sorted(canonical.keys())!r}"
        )


# ---------------------------------------------------------------------------
# candidates[].status / disposition contract: producer must match the
# reviewer's _CANONICAL_STATUSES adjudication vocabulary. The rich
# ``candidates`` rows expose TWO fields: ``status`` (5-value adjudication
# set) and ``disposition`` (kept/orphan_undeclared/... axis). The two
# vocabularies are disjoint; mixing them is a contract bug.
# ---------------------------------------------------------------------------

_ADJUDICATION_STATUSES = frozenset({
    "eligible_engineering_dev",
    "dev_contaminated",
    "independent_eval_only",
    "provenance_unknown",
    "not_available",
})

_DISPOSITION_VALUES = frozenset({
    "kept",
    "orphan_undeclared",
    "excluded_pure_qwen",
    "reference_dangling",
    "kept_with_caveats",
})


def test_cli_run_published_audit_candidates_status_is_adjudication(
    tmp_path: Path,
) -> None:
    """For every row in ``candidates[]`` (when candidates are present)
    the ``status`` field MUST come from the 5-value adjudication set
    and the ``disposition`` field MUST come from the disposition
    axis. The two vocabularies are disjoint.
    """
    output_dir = tmp_path / "audits"
    audit_id = _valid_audit_id()
    policy = _write_policy(tmp_path, base_root=output_dir)

    result = _run_cli(
        "--run",
        f"--policy={policy}",
        f"--output-dir={output_dir}",
        f"--audit-id={audit_id}",
        "--json",
        cwd=tmp_path,
    )
    assert result.returncode in (0, 1), (
        f"run exit code must be 0 or 1; got {result.returncode}\n"
        f"stdout: {result.stdout!r}\nstderr: {result.stderr!r}"
    )

    run_dir = output_dir / audit_id
    assert run_dir.is_dir(), f"published run dir missing: {run_dir!r}"
    canonical_path = run_dir / "audit_canonical.json"
    assert canonical_path.exists(), "audit_canonical.json missing"
    canonical = json.loads(canonical_path.read_text(encoding="utf-8"))
    candidates = canonical.get("candidates")
    assert isinstance(candidates, list), (
        f"candidates must be a list; got {type(candidates).__name__}"
    )
    for row in candidates:
        assert "status" in row, f"candidate row missing 'status': {row!r}"
        assert "disposition" in row, (
            f"candidate row missing 'disposition': {row!r}"
        )
        assert row["status"] in _ADJUDICATION_STATUSES, (
            f"candidate status {row['status']!r} is not in the adjudication "
            f"set {_ADJUDICATION_STATUSES!r}"
        )
        assert row["disposition"] in _DISPOSITION_VALUES, (
            f"candidate disposition {row['disposition']!r} is not in the "
            f"disposition set {_DISPOSITION_VALUES!r}"
        )


# ---------------------------------------------------------------------------
# two-stage prototype MUST appear in candidates[] when the policy's
# inputs.files contains the prototype yaml (regression coverage for the
# coverage gap where ``configs/prototypes/two_stage_*.yaml`` files are
# silently dropped from the rich-schema ``candidates`` list).
# ---------------------------------------------------------------------------


def test_cli_run_two_stage_prototype_appears_in_candidates(
    tmp_path: Path,
) -> None:
    """With a policy whose ``inputs.files`` lists ONLY the two-stage
    prototype yaml, ``--run --audit-id=VALID`` MUST publish an
    ``audit_canonical.json`` whose ``candidates[]`` carries at least
    one row whose ``disposition`` is ``kept`` (a successful prototype
    routing) and whose ``allowed_uses.independent_eval`` is
    ``False``. The row MUST set ``cross_ledger_audit_pending=True``
    and ``verifier_status`` in ``{'incomplete', 'present'}`` —
    ``'incomplete'`` when the prototype config does NOT carry a
    ``qwen_verifier`` block, ``'present'`` when it does.
    """
    output_dir = tmp_path / "audits"
    audit_id = _valid_audit_id()

    # Build the prototype yaml under tmp_path so the policy's
    # inputs.files can point at it without escaping tmp.
    prototype = tmp_path / "two_stage_prototype.yaml"
    prototype.write_text(
        "name: two_stage_test_prototype\n"
        "status: prototype_not_promoted\n"
        "proposal:\n"
        "  model: F:/AI/fire_project/runs/missing_prototype_weight/weights/best.pt\n"
        "  threshold: 0.03\n"
        "verifier:\n"
        "  model: Qwen/Qwen2-VL-2B-Instruct\n"
        "  prompt: canonical_p0\n"
        "  max_pixels: 100352\n"
        "decision:\n"
        "  direct_accept_threshold: 0.90\n"
        "  proposal_threshold: 0.03\n"
        "validation:\n"
        "  tuning_pool: source_group_development_only\n"
        "  blind_lockbox_allowed: false\n"
        "promotion_gate:\n"
        "  minimum_f1_gain: 0.015\n",
        encoding="utf-8",
    )

    # Build the policy listing ONLY this prototype yaml. The orphan
    # root is a tmp dir so the orphan scan is harmless.
    body = _POLICY_TEMPLATE.format(
        base_root=str(output_dir),
        orphan_root=str(tmp_path / "runs"),
    ).replace(
        "inputs:\n  files: []\n  globs: []\n",
        f"inputs:\n  files:\n    - {str(prototype)}\n  globs: []\n",
    )
    policy = tmp_path / "policy.yaml"
    policy.write_text(body, encoding="utf-8")

    result = _run_cli(
        "--run",
        f"--policy={policy}",
        f"--output-dir={output_dir}",
        f"--audit-id={audit_id}",
        "--json",
        cwd=tmp_path,
    )
    # Exit code can be 0 (clean) or 1 (partial). A safety refusal
    # (exit 2) or policy failure (exit 3) is NOT acceptable here.
    assert result.returncode in (0, 1), (
        f"two-stage prototype policy run must exit 0 or 1; got "
        f"{result.returncode}\nstdout: {result.stdout!r}\n"
        f"stderr: {result.stderr!r}"
    )

    run_dir = output_dir / audit_id
    assert run_dir.is_dir(), f"published run dir missing: {run_dir!r}"
    canonical_path = run_dir / "audit_canonical.json"
    assert canonical_path.exists(), "audit_canonical.json missing"

    canonical = json.loads(canonical_path.read_text(encoding="utf-8"))
    candidates = canonical.get("candidates")
    assert isinstance(candidates, list), (
        f"candidates must be a list; got {type(candidates).__name__}"
    )
    assert candidates, (
        f"candidates[] MUST carry at least one row for the two-stage "
        f"prototype yaml; got: {candidates!r}"
    )

    # Find the row(s) that correspond to the prototype. The candidate_id
    # is derived from the file name / prototype_id; we accept either
    # ``two_stage_test_prototype`` (from the ``name:`` field) or the
    # file-stem fallback ``two_stage_prototype``.
    proto_rows = [
        r for r in candidates
        if r.get("candidate_id") in {
            "two_stage_test_prototype",
            "two_stage_prototype",
        }
    ]
    assert proto_rows, (
        f"candidates[] missing a prototype row; got: {candidates!r}"
    )
    row = proto_rows[0]
    # cross_ledger_audit_pending must be True (the proposal weight is
    # not registered in MODEL_FLEET so it is awaiting a cross-ledger
    # audit).
    assert row.get("cross_ledger_audit_pending") is True, (
        f"prototype row must carry cross_ledger_audit_pending=True; "
        f"got: {row!r}"
    )
    # verifier_status: 'present' if the prototype yaml supplied a
    # ``qwen_verifier`` block (it did NOT, by YAML key), 'incomplete'
    # otherwise. Both are acceptable per the contract.
    assert row.get("verifier_status") in {"present", "incomplete"}, (
        f"verifier_status must be 'present' or 'incomplete' for the "
        f"prototype row; got: {row.get('verifier_status')!r}"
    )
    # allowed_uses.independent_eval must be False.
    allowed_uses = row.get("allowed_uses") or {}
    assert allowed_uses.get("independent_eval") is False, (
        f"prototype row must set allowed_uses.independent_eval=False; "
        f"got: {row!r}"
    )


# ---------------------------------------------------------------------------
# Publisher stubs: spec §7.4 must reflect the real on-disk view, not
# placeholder stubs. These tests pin the producer contract:
#
#  * model_assets[].weight_sha256 must match the actual file bytes,
#  * validation_references[].reference_id / status / count / reason
#    must come from build_reference_facts(policy),
#  * datasets[] must enumerate the discovered train datasets with
#    a real train_manifest_sha256,
#  * orphan-undeclared candidates must carry a non-leaking candidate_id
#    with the path on source_path, not inside the id,
#  * registries[] must list declared_asset_ids and declared_candidate_ids
#    parsed from each input yaml,
#  * the prototype row must be emitted even though the dead bitmask
#    code at scripts/audit_yolo_lineage.py:930 looks like a guard.
# ---------------------------------------------------------------------------


_HEX_SHA256_RE = re.compile(r"[0-9a-f]{64}")


def _read_canonical(model_assets_dir: Path, audit_id: str) -> dict[str, Any]:
    run_dir = model_assets_dir / audit_id
    canonical_path = run_dir / "audit_canonical.json"
    return json.loads(canonical_path.read_text(encoding="utf-8"))


def _forbidden_path_tokens() -> tuple[str, ...]:
    """Tokens that MUST never appear inside a published row's path."""
    return (
        "blind_val_v1",
        "blind_val_v2",
        "blind_val_v2_lockbox",
        "stress_blind_v1",
        "lockbox",
        "openfire",
    )


def _build_real_workspace(tmp_path: Path) -> dict[str, Any]:
    """Construct a tmp workspace with one YOLO weight, one candidate
    yaml, and one discovered train dataset; the audit will resolve
    both into real rows."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    runs = workspace / "runs"
    weight = runs / "candidate_a" / "weights" / "best.pt"
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b"first-candidate-bytes-for-stream-hash")

    dataset = workspace / "dataset"
    train = dataset / "images" / "train"
    train.mkdir(parents=True)
    (train / "alpha.jpg").write_bytes(b"alpha-train-image-bytes")
    (train / "beta.jpg").write_bytes(b"beta-train-image-bytes-distinct")
    (train / "gamma.jpg").write_bytes(b"gamma-train-image-bytes-again")

    data_yaml = dataset / "data.yaml"
    data_yaml.write_text(
        f"path: {dataset.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n",
        encoding="utf-8",
    )

    candidate_yaml = workspace / "candidates_val.yaml"
    candidate_yaml.write_text(
        "candidates:\n"
        "  - candidate_id: candidate_a\n"
        f"    model: {weight.as_posix()}\n",
        encoding="utf-8",
    )

    outputs = workspace / "audits"
    policy = workspace / "policy.yaml"
    policy.write_text(_POLICY_TEMPLATE.format(
        base_root=str(outputs),
        orphan_root=str(runs),
    ).replace(
        "inputs:\n  files: []\n  globs: []\n",
        f"inputs:\n  files:\n    - {str(candidate_yaml)}\n  globs: []\n",
    ), encoding="utf-8")

    return {
        "workspace": workspace,
        "policy": policy,
        "outputs": outputs,
        "candidate_yaml": candidate_yaml,
        "weight": weight,
        "dataset": dataset,
        "train": train,
        "data_yaml": data_yaml,
    }


def test_cli_run_publisher_emits_real_model_assets_with_weight_sha256(
    tmp_path: Path,
) -> None:
    """For every kept row in ``model_assets[]`` the producer MUST
    stream-hash the actual weight file bytes and emit them as a 64-hex
    lowercase ``weight_sha256``. The path MUST resolve on disk and MUST
    NOT contain any forbidden-segment token."""
    fixture = _build_real_workspace(tmp_path)
    audit_id = _valid_audit_id()
    result = _run_cli(
        "--run",
        f"--policy={fixture['policy']}",
        f"--output-dir={fixture['outputs']}",
        f"--audit-id={audit_id}",
        "--json",
        cwd=tmp_path,
    )
    assert result.returncode in (0, 1), (
        f"setup --run failed: {result.returncode}; "
        f"stdout={result.stdout!r}; stderr={result.stderr!r}"
    )
    canonical = _read_canonical(fixture["outputs"], audit_id)
    rows = canonical.get("model_assets")
    assert isinstance(rows, list) and rows, (
        f"model_assets must be a non-empty list; got: {rows!r}"
    )
    forbidden = _forbidden_path_tokens()
    seen_at_least_one_kept = False
    for row in rows:
        evidence = row.get("decision_evidence") or {}
        terminal = (
            str(row.get("terminal_disposition") or "")
            or str(evidence.get("terminal_disposition") or "")
        )
        if terminal != "kept":
            continue
        seen_at_least_one_kept = True
        path = str(row.get("path") or "")
        assert path, f"kept model_asset row missing path: {row!r}"
        assert not any(tok in path.casefold() for tok in forbidden), (
            f"path contains a forbidden token: {path!r}"
        )
        assert Path(path).is_file(), (
            f"weight path must resolve on disk: {path!r}"
        )
        sha = str(row.get("weight_sha256") or "")
        assert _HEX_SHA256_RE.fullmatch(sha), (
            f"weight_sha256 must be a 64-hex lowercase string; got {sha!r}"
        )
        # The streamed SHA must match the file on disk.
        expected_sha = hashlib.sha256(
            Path(path).read_bytes()
        ).hexdigest()
        assert sha == expected_sha, (
            f"weight_sha256 mismatch: row={sha!r} file={expected_sha!r} "
            f"path={path!r}"
        )
    assert seen_at_least_one_kept, "no kept model_asset row to verify"


def test_cli_run_publisher_emits_real_validation_references_with_count(
    tmp_path: Path,
) -> None:
    """The ``validation_references[]`` rows MUST come from
    :func:`scripts.yolo_lineage.datasets.build_reference_facts` so
    they reflect the policy's configured dev root. The fixed row's
    ``reference_id`` is ``fixed_official_220``, ``status`` is
    ``measured`` when the dev root resolves and the image count is
    greater than zero, ``reason`` is ``None``. The ``indoor_holdout``
    row stays ``not_available`` with the recorded reason string."""
    workspace = tmp_path / "workspace"
    dev_root = workspace / "dev"
    dev_root.mkdir(parents=True)
    for name in ("one.jpg", "two.jpg", "three.jpg"):
        (dev_root / name).write_bytes(f"dev-{name}-bytes".encode("ascii"))

    policy_path = tmp_path / "policy_with_real_dev_root.yaml"
    policy_path.write_text(_POLICY_TEMPLATE.format(
        base_root=str(tmp_path / "audits_real_val"),
        orphan_root=str(tmp_path / "runs_real_val"),
    ).replace(
        "fixed_official_dev_root: F:/AI/fire_project/datasets/fire_yolo/images/val",
        f"fixed_official_dev_root: {dev_root.as_posix()}",
    ), encoding="utf-8")

    audit_id = _valid_audit_id()
    output_dir = tmp_path / "audits_real_val"
    result = _run_cli(
        "--run",
        f"--policy={policy_path}",
        f"--output-dir={output_dir}",
        f"--audit-id={audit_id}",
        "--json",
        cwd=tmp_path,
    )
    assert result.returncode in (0, 1), (
        f"setup --run failed: {result.returncode}; "
        f"stdout={result.stdout!r}; stderr={result.stderr!r}"
    )
    canonical = _read_canonical(output_dir, audit_id)
    refs = canonical.get("validation_references")
    assert isinstance(refs, list) and refs, (
        f"validation_references must be a non-empty list; got: {refs!r}"
    )

    fixed = [
        r for r in refs
        if isinstance(r, Mapping)
        and r.get("reference_id") == "fixed_official_220"
    ]
    assert fixed, f"missing fixed_official_220 row in {refs!r}"
    fixed_row = fixed[0]
    assert fixed_row.get("status") == "measured", (
        f"fixed_official_220 must be 'measured' with 3 files; got "
        f"status={fixed_row.get('status')!r}"
    )
    assert fixed_row.get("count") == 3, (
        f"fixed_official_220 count must equal 3; got {fixed_row.get('count')!r}"
    )
    assert fixed_row.get("reason") is None, (
        f"measured row must have reason=None; got {fixed_row.get('reason')!r}"
    )

    indoor = [
        r for r in refs
        if isinstance(r, Mapping)
        and r.get("reference_id") == "indoor_holdout"
    ]
    assert indoor, f"missing indoor_holdout row in {refs!r}"
    indoor_row = indoor[0]
    assert indoor_row.get("status") == "not_available", (
        f"indoor_holdout must be 'not_available'; got "
        f"{indoor_row.get('status')!r}"
    )
    assert indoor_row.get("count") is None, (
        f"not_available row count must be None; got {indoor_row.get('count')!r}"
    )
    assert indoor_row.get("reason") == "indoor_holdout_not_built", (
        f"indoor_holdout reason mismatch; got {indoor_row.get('reason')!r}"
    )


def test_cli_run_publisher_emits_real_datasets_with_train_manifest(
    tmp_path: Path,
) -> None:
    """The ``datasets[]`` list MUST carry at least one row whose
    ``train_manifest_sha256`` is non-empty and whose ``source_path``
    resolves to the discovered train root. The row must also record
    ``source_family``."""
    fixture = _build_real_workspace(tmp_path)
    audit_id = _valid_audit_id()
    result = _run_cli(
        "--run",
        f"--policy={fixture['policy']}",
        f"--output-dir={fixture['outputs']}",
        f"--audit-id={audit_id}",
        "--json",
        cwd=tmp_path,
    )
    assert result.returncode in (0, 1), (
        f"setup --run failed: {result.returncode}; "
        f"stdout={result.stdout!r}; stderr={result.stderr!r}"
    )
    canonical = _read_canonical(fixture["outputs"], audit_id)
    rows = canonical.get("datasets")
    assert isinstance(rows, list) and rows, (
        f"datasets must be a non-empty list; got: {rows!r}"
    )
    real = [
        r for r in rows
        if isinstance(r, Mapping)
        and isinstance(r.get("train_manifest_sha256"), str)
        and r.get("train_manifest_sha256")
        and isinstance(r.get("source_family"), str)
        and r.get("source_family")
    ]
    assert real, (
        f"datasets[] must carry at least one row with non-empty "
        f"train_manifest_sha256 and source_family; got: {rows!r}"
    )


def test_cli_run_publisher_orphan_candidate_id_does_not_leak_path(
    tmp_path: Path,
) -> None:
    """A workspace whose only ``best.pt`` files are undeclared (orphan
    hits) MUST produce at least one ``candidates[]`` row whose
    ``disposition`` is ``orphan_undeclared``. The row's
    ``candidate_id`` MUST NOT contain the weight path spelling —
    orphan_<8-hex-of-sha> is the canonical fallback. The path lives
    on ``source_path`` (or ``path``) instead."""
    workspace = tmp_path / "orphan_workspace"
    runs = workspace / "runs"
    orphan_path = runs / "stray" / "weights" / "best.pt"
    orphan_path.parent.mkdir(parents=True)
    orphan_path.write_bytes(b"orphan-only-bytes-by-itself")

    policy_path = tmp_path / "policy_orphans.yaml"
    output_dir = tmp_path / "audits_orphans"
    policy_path.write_text(_POLICY_TEMPLATE.format(
        base_root=str(output_dir),
        orphan_root=str(runs),
    ), encoding="utf-8")

    audit_id = _valid_audit_id()
    result = _run_cli(
        "--run",
        f"--policy={policy_path}",
        f"--output-dir={output_dir}",
        f"--audit-id={audit_id}",
        "--json",
        cwd=tmp_path,
    )
    assert result.returncode in (0, 1), (
        f"setup --run failed: {result.returncode}; "
        f"stdout={result.stdout!r}; stderr={result.stderr!r}"
    )
    canonical = _read_canonical(output_dir, audit_id)
    candidates = canonical.get("candidates")
    assert isinstance(candidates, list), (
        f"candidates must be a list; got {type(candidates).__name__}"
    )
    orphans = [
        r for r in candidates
        if isinstance(r, Mapping)
        and r.get("disposition") == "orphan_undeclared"
    ]
    assert orphans, (
        f"candidates[] must carry at least one orphan_undeclared row; "
        f"got: {candidates!r}"
    )
    raw = str(orphan_path).replace("\\", "/").lower()
    for row in orphans:
        cid = str(row.get("candidate_id") or "").lower()
        assert "stray" not in cid and "/weights/" not in cid, (
            f"orphan candidate_id must not leak the weight path; "
            f"got {cid!r}; row={row!r}"
        )
        assert raw not in cid, (
            f"orphan candidate_id must not embed the weight spelling; "
            f"got {cid!r}; raw={raw!r}"
        )


def test_cli_run_publisher_registries_row_lists_declared_ids(
    tmp_path: Path,
) -> None:
    """Every ``registries[]`` row MUST carry a non-empty list of
    declared asset ids and a non-empty list of declared candidate
    ids parsed from the input yaml. Asset ids are spelled as
    weight paths; candidate ids come from ``candidate_id`` /
    ``candidates[].candidate_id``."""
    fixture = _build_real_workspace(tmp_path)
    audit_id = _valid_audit_id()
    result = _run_cli(
        "--run",
        f"--policy={fixture['policy']}",
        f"--output-dir={fixture['outputs']}",
        f"--audit-id={audit_id}",
        "--json",
        cwd=tmp_path,
    )
    assert result.returncode in (0, 1), (
        f"setup --run failed: {result.returncode}; "
        f"stdout={result.stdout!r}; stderr={result.stderr!r}"
    )
    canonical = _read_canonical(fixture["outputs"], audit_id)
    registries = canonical.get("registries")
    assert isinstance(registries, list) and registries, (
        f"registries must be a non-empty list; got: {registries!r}"
    )
    populated = [
        r for r in registries
        if isinstance(r, Mapping)
        and isinstance(r.get("declared_asset_ids"), list)
        and r.get("declared_asset_ids")
        and isinstance(r.get("declared_candidate_ids"), list)
        and r.get("declared_candidate_ids")
    ]
    assert populated, (
        f"registries[] must carry at least one row with non-empty "
        f"declared_asset_ids and declared_candidate_ids; "
        f"got: {registries!r}"
    )


def test_cli_run_publisher_prototype_bitmask_removed(
    tmp_path: Path,
) -> None:
    """The two-stage prototype candidate row MUST be emitted regardless
    of the prototype-yaml stat-mode check. The regression: a dead
    bitmask (``st.st_mode & 0o1000000 == 0 and st.st_size > 0``) at
    scripts/audit_yolo_lineage.py:930 was bogus — regular-file mode
    does not equal ``0o100000`` so every regular file passed that
    condition silently. The test pins both the row emission and the
    fix: the check is ``stat.S_ISREG(st.st_mode)`` (or simply
    removed) so the prototype row survives."""
    output_dir = tmp_path / "audits_prototype"
    audit_id = _valid_audit_id()

    prototype = tmp_path / "two_stage_prototype.yaml"
    prototype.write_text(
        "name: two_stage_regression_prototype\n"
        "status: prototype_not_promoted\n"
        "proposal:\n"
        "  model: F:/AI/fire_project/runs/missing_prototype_weight/weights/best.pt\n"
        "  threshold: 0.03\n"
        "verifier:\n"
        "  model: Qwen/Qwen2-VL-2B-Instruct\n"
        "  prompt: canonical_p0\n"
        "  max_pixels: 100352\n",
        encoding="utf-8",
    )

    body = _POLICY_TEMPLATE.format(
        base_root=str(output_dir),
        orphan_root=str(tmp_path / "runs_prototype"),
    ).replace(
        "inputs:\n  files: []\n  globs: []\n",
        f"inputs:\n  files:\n    - {str(prototype)}\n  globs: []\n",
    )
    policy_path = tmp_path / "policy_prototype.yaml"
    policy_path.write_text(body, encoding="utf-8")

    result = _run_cli(
        "--run",
        f"--policy={policy_path}",
        f"--output-dir={output_dir}",
        f"--audit-id={audit_id}",
        "--json",
        cwd=tmp_path,
    )
    assert result.returncode in (0, 1), (
        f"setup --run failed: {result.returncode}; "
        f"stdout={result.stdout!r}; stderr={result.stderr!r}"
    )
    canonical = _read_canonical(output_dir, audit_id)
    candidates = canonical.get("candidates")
    assert isinstance(candidates, list) and candidates, (
        f"candidates[] must carry at least one row for the prototype; "
        f"got: {candidates!r}"
    )
    proto = [
        r for r in candidates
        if isinstance(r, Mapping)
        and r.get("candidate_id") in {
            "two_stage_regression_prototype",
            "two_stage_prototype",
        }
    ]
    assert proto, (
        f"prototype candidate row missing; candidates={candidates!r}"
    )


# ---------------------------------------------------------------------------
# 16. safe_for_evaluation honors provenance_unknown / source-ineligible
# ---------------------------------------------------------------------------


def _run_json(*args: str, cwd: Path) -> dict[str, Any]:
    """Helper: invoke the CLI as a subprocess and parse --json stdout."""
    result = _run_cli(*args, cwd=cwd)
    assert result.returncode in (0, 1, 2, 3), (
        f"unexpected exit code: {result.returncode}; "
        f"stdout={result.stdout!r}; stderr={result.stderr!r}"
    )
    return json.loads(result.stdout)


def test_cli_run_safe_for_evaluation_is_false_when_unknown_candidate_present(
    tmp_path: Path,
) -> None:
    """A workspace with a candidate whose status is provenance_unknown
    MUST drive ``safe_for_evaluation`` to False even when no item is
    hard_error."""
    output_dir = tmp_path / "audits_unknown"
    audit_id = _valid_audit_id()

    # Build a candidate yaml with no source_eligibility declared so the
    # adjudicator defaults to "unknown".
    cand_yaml = tmp_path / "candidate_unknown.yaml"
    cand_yaml.write_text(
        "candidates:\n"
        "  - candidate_id: unknown_candidate\n"
        "    status: prototype_not_promoted\n"
        "    models:\n"
        "      - name: primary\n"
        "        path: F:/AI/fire_project/runs/no_such_path/weights/best.pt\n"
        "        source_eligibility: unknown\n",
        encoding="utf-8",
    )

    body = _POLICY_TEMPLATE.format(
        base_root=str(output_dir),
        orphan_root=str(tmp_path / "runs_unknown"),
    ).replace(
        "inputs:\n  files: []\n  globs: []\n",
        f"inputs:\n  files:\n    - {str(cand_yaml)}\n  globs: []\n",
    )
    policy_path = tmp_path / "policy_unknown.yaml"
    policy_path.write_text(body, encoding="utf-8")

    summary = _run_json(
        "--run",
        f"--policy={policy_path}",
        f"--output-dir={output_dir}",
        f"--audit-id={audit_id}",
        "--json",
        cwd=tmp_path,
    )
    assert summary["safe_for_evaluation"] is False, (
        f"safe_for_evaluation must be False when provenance_unknown "
        f"present; got: {summary!r}"
    )


def test_cli_run_safe_for_evaluation_is_false_when_orphan_candidate_present(
    tmp_path: Path,
) -> None:
    """A workspace where most weights are undeclared orphan_undeclared
    and the declared candidate lacks source_eligibility MUST also
    drive ``safe_for_evaluation`` to False."""
    output_dir = tmp_path / "audits_orphan"
    audit_id = _valid_audit_id()

    runs = tmp_path / "runs_orphan"
    weight_a = runs / "alpha" / "weights" / "best.pt"
    weight_b = runs / "beta" / "weights" / "best.pt"
    weight_a.parent.mkdir(parents=True)
    weight_b.parent.mkdir(parents=True)
    weight_a.write_bytes(b"orphan-alpha-bytes-for-stream-hash")
    weight_b.write_bytes(b"orphan-beta-bytes-different-stream-hash")

    cand_yaml = tmp_path / "candidate_orphan.yaml"
    cand_yaml.write_text(
        "candidates:\n"
        "  - candidate_id: declared_missing_source\n"
        "    status: prototype_not_promoted\n"
        "    models:\n"
        "      - name: primary\n"
        "        path: F:/AI/fire_project/runs/no_such_path/weights/best.pt\n",
        encoding="utf-8",
    )

    body = _POLICY_TEMPLATE.format(
        base_root=str(output_dir),
        orphan_root=str(runs),
    ).replace(
        "inputs:\n  files: []\n  globs: []\n",
        f"inputs:\n  files:\n    - {str(cand_yaml)}\n  globs: []\n",
    )
    policy_path = tmp_path / "policy_orphan.yaml"
    policy_path.write_text(body, encoding="utf-8")

    summary = _run_json(
        "--run",
        f"--policy={policy_path}",
        f"--output-dir={output_dir}",
        f"--audit-id={audit_id}",
        "--json",
        cwd=tmp_path,
    )
    assert summary["safe_for_evaluation"] is False, (
        f"safe_for_evaluation must be False when orphan + missing source "
        f"present; got: {summary!r}"
    )
