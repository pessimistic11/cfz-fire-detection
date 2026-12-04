"""Subprocess probe verifying the audit_canonical.json contract
clauses for tasks #2 and #3.

It does NOT edit any project file. It uses pytest temp dir to build the
workspace, then invokes the two CLI scripts as subprocesses.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]  # tests/ -> repo root
_SCRIPT = _ROOT / "scripts" / "audit_yolo_lineage.py"
_REVIEWER = _ROOT / "scripts" / "review_yolo_lineage_audit.py"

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

_AUDIT_ID = "20260725_120000_aabbccdd"
_HEX_RE = re.compile(r"[0-9a-f]{64}")


def _run_cli(args, cwd):
    bootstrap_path = _ROOT / "_probe_bootstrap.py"
    script_posix = str(_SCRIPT).replace("\\", "/")
    root_posix = str(_ROOT).replace("\\", "/")
    bootstrap_path.write_text(
        "import runpy, sys\n"
        f"sys.path.insert(0, {root_posix!r})\n"
        "sys.argv = [sys.argv[0]] + sys.argv[2:]\n"
        f"runpy.run_path({script_posix!r}, run_name='__main__')\n",
        encoding="utf-8",
    )
    try:
        proc = subprocess.run(
            [sys.executable, str(bootstrap_path), "_BOOTSTRAP_", *args],
            capture_output=True,
            cwd=str(cwd),
            check=False,
        )
    finally:
        try:
            bootstrap_path.unlink()
        except OSError:
            pass
    proc.stdout = proc.stdout.decode("utf-8", errors="replace") if proc.stdout else ""
    proc.stderr = proc.stderr.decode("utf-8", errors="replace") if proc.stderr else ""
    return proc


def _build_workspace(tmp_path):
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

    dev_root = workspace / "dev_root"
    dev_root.mkdir(parents=True)
    for name in ("one.jpg", "two.jpg", "three.jpg"):
        (dev_root / name).write_bytes(f"dev-{name}-bytes".encode("ascii"))

    outputs = workspace / "audits"
    policy = workspace / "policy.yaml"
    policy.write_text(_POLICY_TEMPLATE.format(
        base_root=str(outputs),
        orphan_root=str(runs),
    ).replace(
        "inputs:\n  files: []\n  globs: []\n",
        f"inputs:\n  files:\n    - {str(candidate_yaml)}\n  globs: []\n",
    ).replace(
        "fixed_official_dev_root: F:/AI/fire_project/datasets/fire_yolo/images/val",
        f"fixed_official_dev_root: {dev_root.as_posix()}",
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
        "dev_root": dev_root,
    }


def _read_canonical(outputs: Path) -> dict:
    run_dir = outputs / _AUDIT_ID
    return json.loads((run_dir / "audit_canonical.json").read_text(encoding="utf-8"))


def test_audit_canonical_contract(tmp_path):
    fixture = _build_workspace(tmp_path)
    result = _run_cli(
        [
            "--run",
            f"--policy={fixture['policy']}",
            f"--output-dir={fixture['outputs']}",
            f"--audit-id={_AUDIT_ID}",
            "--json",
        ],
        cwd=tmp_path,
    )
    assert result.returncode in (0, 1), (
        f"setup --run failed: rc={result.returncode}; "
        f"stdout={result.stdout!r}; stderr={result.stderr!r}"
    )
    out_run = fixture["outputs"] / _AUDIT_ID
    if not (out_run / "audit_canonical.json").exists():
        # Surface what actually appeared on disk for diagnostics
        seen = [str(p) for p in fixture["outputs"].iterdir()] if fixture["outputs"].exists() else None
        raise AssertionError(
            f"audit_canonical.json missing under {out_run}; "
            f"output-dir contents: {seen!r}; "
            f"stdout={result.stdout!r}; stderr={result.stderr!r}"
        )
    canonical = _read_canonical(fixture["outputs"])

    # (a) model_assets[].weight_sha256 is real 64-hex for every kept row
    model_assets = canonical.get("model_assets")
    assert isinstance(model_assets, list) and model_assets, model_assets
    kept_rows = [r for r in model_assets if (
        str(r.get("terminal_disposition") or "")
        or str((r.get("decision_evidence") or {}).get("terminal_disposition") or "")
    ) == "kept"]
    assert kept_rows, f"no kept model_asset row in {model_assets!r}"
    for row in kept_rows:
        path = str(row.get("path") or "")
        sha = str(row.get("weight_sha256") or "")
        assert path and Path(path).is_file(), f"path does not resolve: {path!r}"
        assert _HEX_RE.fullmatch(sha), f"weight_sha256 not 64-hex: {sha!r}"
        expected = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        assert sha == expected, (sha, expected)

    # (b) validation_references[] — 'reference_id' key and 'measured' status when dev root has files
    refs = canonical.get("validation_references")
    assert isinstance(refs, list) and refs
    for r in refs:
        assert "reference_id" in r, f"missing reference_id key: {r!r}"
        assert "pool_id" not in r, f"legacy pool_id key leaked: {r!r}"
    fixed = [r for r in refs if r.get("reference_id") == "fixed_official_220"]
    assert fixed and fixed[0].get("status") == "measured", fixed

    # (c) datasets[] has at least one row when there are train paths
    datasets = canonical.get("datasets")
    assert isinstance(datasets, list) and datasets, datasets

    # (d) orphan candidate_id never contains the raw weight path
    orphan_workspace = tmp_path / "orphan_workspace"
    runs = orphan_workspace / "runs"
    orphan_path = runs / "stray" / "weights" / "best.pt"
    orphan_path.parent.mkdir(parents=True)
    orphan_path.write_bytes(b"orphan-only-bytes-by-itself")
    policy_orph = tmp_path / "policy_orph.yaml"
    outputs_orph = tmp_path / "audits_orphans"
    policy_orph.write_text(_POLICY_TEMPLATE.format(
        base_root=str(outputs_orph),
        orphan_root=str(runs),
    ), encoding="utf-8")
    audit_id_orph = "20260725_130000_eeff0011"
    result_o = _run_cli(
        [
            "--run",
            f"--policy={policy_orph}",
            f"--output-dir={outputs_orph}",
            f"--audit-id={audit_id_orph}",
            "--json",
        ],
        cwd=tmp_path,
    )
    assert result_o.returncode in (0, 1), result_o.stdout + result_o.stderr
    cann = json.loads(
        (outputs_orph / audit_id_orph / "audit_canonical.json").read_text(encoding="utf-8")
    )
    cands = cann.get("candidates") or []
    raw_weight_spell = str(orphan_path).replace("\\", "/").lower()
    raw_parts = [p for p in raw_weight_spell.split("/") if p]
    for r in cands:
        if r.get("disposition") != "orphan_undeclared":
            continue
        cid = str(r.get("candidate_id") or "").lower()
        assert raw_weight_spell not in cid, (cid, raw_weight_spell)
        # also ensure no path component leaks
        for p in raw_parts:
            assert p.lower() not in cid, (cid, p)

    # (e) registries[] rows have non-empty declared_asset_ids/declared_candidate_ids
    registries = canonical.get("registries")
    assert isinstance(registries, list) and registries, registries
    populated = [
        r for r in registries
        if isinstance(r.get("declared_asset_ids"), list) and r["declared_asset_ids"]
        and isinstance(r.get("declared_candidate_ids"), list) and r["declared_candidate_ids"]
    ]
    assert populated, registries

    # ---- task #3: reviewer exits 0 on the published run dir
    run_dir = fixture["outputs"] / _AUDIT_ID
    rev = subprocess.run(
        [sys.executable, str(_REVIEWER), "--run-dir", str(run_dir), "--json"],
        capture_output=True, cwd=str(_ROOT), check=False,
    )
    rev.stdout = rev.stdout.decode("utf-8", errors="replace") if rev.stdout else ""
    rev.stderr = rev.stderr.decode("utf-8", errors="replace") if rev.stderr else ""
    assert rev.returncode == 0, (
        f"review_yolo_lineage_audit.py must exit 0; got {rev.returncode}\n"
        f"stdout: {rev.stdout!r}\nstderr: {rev.stderr!r}"
    )
    # Verify --json output is itself parseable when present.
    if rev.stdout.strip():
        rev_summary = json.loads(rev.stdout)
        assert rev_summary.get("exit_code", -1) == 0, rev_summary
