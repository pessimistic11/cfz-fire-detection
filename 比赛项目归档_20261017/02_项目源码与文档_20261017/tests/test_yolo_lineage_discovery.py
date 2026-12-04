"""Unit tests for scripts.yolo_lineage.discovery.

Task 3 of the lineage plan
(``docs/superpowers/plans/2026-07-23-yolo-lineage-ledger.md``):
discovery, reference extraction, and discovery collection conservation.

These tests cover the v1 contract from
``docs/superpowers/specs/2026-07-23-yolo-lineage-ledger-design.md``
§4.1 / §5 / §9 (no torch / ultralytics / transformers / PIL).

The tests use ``tmp_path`` exclusively. They:

* build a synthetic in-tree fixture (MODEL_FLEET + candidate + frozen
  + two-stage prototype + orphan ``best.pt`` + a forbidden-named child
  + a pure-Qwen config);
* assert that ``discover()`` returns items covering fleet, candidate,
  frozen, prototype, orphan_scan, and scope_exclusion source channels;
* assert that ``discovered_count == sum(terminal_disposition counts)``
  (the conservation invariant from the spec §9);
* assert that orphan scanning uses ``iter_safe_files('**/weights/best.pt')``
  and refuses to descend into forbidden-named or reparse children;
* assert that the same YOLO weight referenced by multiple owners
  resolves to a single :class:`AssetReference` whose ``owners`` list
  is the union of owner ids;
* assert that pure-Qwen configs (framework in ``{transformers,
  transformers_peft}`` or mode ``qwen2_vl``) are flagged
  ``scope_exclusion`` with reason ``deferred_to_pure_qwen_ledger``
  before any artifact-like scalar is interpreted as a YOLO weight;
* assert that every input file has size / mtime / SHA-256 captured;
* assert that the discovery fingerprint excludes timestamp and output
  location;
* assert that trailing partial-path errors (missing file / guarded
  refuse) become ``scan_errors`` with sanitized ``kind`` / ``token``
  rather than being silently dropped.

These tests are RED until ``scripts.yolo_lineage.discovery`` is
implemented per the constraint that no model-deserialization /
weight-hashing / historical-asset-mutation is performed.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


# ---------------------------------------------------------------------------
# Fixture helpers (synthetic, no F-drive access)
# ---------------------------------------------------------------------------


def _write_yaml(path: Path, body: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(body, ensure_ascii=False, sort_keys=False),
        encoding="utf-8",
    )


def _write_fleet(cfg_dir: Path) -> Path:
    """Write a minimal MODEL_FLEET.yaml that contains one YOLO model and
    one pure-Qwen model. The YOLO model is referenced from the active
    candidate config; the pure-Qwen model is referenced from a separate
    config that discovery must treat as scope_exclusion."""
    body = {
        "schema_version": 1,
        "models": [
            {
                "model_id": "yolo_fire_dev01",
                "framework": "ultralytics_yolo",
                "artifact": {
                    "weights_path": "configs/fixtures/yolo/yolo_fire_dev01/best.pt",
                    "training_args": "configs/fixtures/yolo/yolo_fire_dev01/args.yaml",
                },
            },
            {
                "model_id": "qwen_lora_v1",
                "framework": "transformers_peft",
                "artifact": {
                    "weights_path": "configs/fixtures/qwen/qwen_lora_v1/adapter",
                    "training_args": "configs/fixtures/qwen/qwen_lora_v1/args.yaml",
                },
            },
        ],
    }
    path = cfg_dir / "MODEL_FLEET.yaml"
    _write_yaml(path, body)
    return path


def _write_active_candidate(cfg_dir: Path) -> Path:
    """Active candidate that references the YOLO model by single ``model``."""
    body = {
        "schema_version": 1,
        "candidates": [
            {
                "candidate_id": "cand_active",
                "registry_alias": "cand_active",
                "model": "configs/fixtures/yolo/yolo_fire_dev01/best.pt",
                "threshold": 0.5,
                "fusion_rule": "single",
            },
        ],
    }
    path = cfg_dir / "candidates_val.yaml"
    _write_yaml(path, body)
    return path


def _write_frozen_candidate(cfg_dir: Path) -> Path:
    """A frozen snapshot referencing the SAME weight path as the active
    candidate (so multi-owner aggregation can be asserted)."""
    frozen_dir = cfg_dir / "frozen_candidates"
    body = {
        "schema_version": 1,
        "snapshot_of_candidate_id": "cand_active",
        "candidate_id": "cand_frozen",
        "model": "configs/fixtures/yolo/yolo_fire_dev01/best.pt",
        "threshold": 0.5,
        "fusion_rule": "single",
    }
    path = frozen_dir / "20260101_000000_cand_frozen.yaml"
    _write_yaml(path, body)
    return path


def _write_two_stage(cfg_dir: Path) -> Path:
    """Two-stage prototype referencing YOLO proposal + Qwen verifier."""
    proto_dir = cfg_dir / "prototypes"
    body = {
        "schema_version": 1,
        "prototype_id": "two_stage_yolo_vlm_v1",
        "stage_one": {
            "kind": "yolo_proposal",
            "proposal": {
                "model": "configs/fixtures/yolo/yolo_other/best.pt",
                "weights": "configs/fixtures/yolo/yolo_other/best.pt",
            },
        },
        "stage_two": {
            "kind": "qwen_verifier",
            "base_model_id": "Qwen/Qwen2-VL-2B-Instruct",
            "adapter_declared": "configs/fixtures/qwen/adapter",
            "prompt_id": "p_v1",
            "max_pixels": 1003520,
            "crop_rule": "tight",
            "aggregation_rule": "vote",
        },
    }
    path = proto_dir / "two_stage_yolo_vlm_v1.yaml"
    _write_yaml(path, body)
    return path


def _write_pure_qwen_config(cfg_dir: Path) -> Path:
    """An additional candidates file that references a pure-Qwen weight
    path. The framework / mode detection must mark the item as
    scope_exclusion BEFORE any artifact-like scalar is interpreted as a
    YOLO weight."""
    body = {
        "schema_version": 1,
        "candidates": [
            {
                "candidate_id": "cand_pure_qwen",
                "mode": "qwen2_vl",
                "frameworks": ["transformers", "transformers_peft"],
                "model": "configs/fixtures/qwen/qwen_lora_v1/adapter",
                "threshold": 0.5,
                "fusion_rule": "single",
            },
        ],
    }
    path = cfg_dir / "candidates_pure_qwen.yaml"
    _write_yaml(path, body)
    return path


def _write_models_array_candidate(cfg_dir: Path) -> Path:
    """A candidate that uses ``models[].path`` plus a ``trigger_model`` and
    ``slice_model`` so reference extraction can be asserted across all
    three legacy reference forms."""
    body = {
        "schema_version": 1,
        "candidates": [
            {
                "candidate_id": "cand_models_array",
                "models": [
                    {"alias": "primary", "path": "configs/fixtures/yolo/yolo_fire_dev01/best.pt"},
                    {"alias": "secondary", "path": "configs/fixtures/yolo/yolo_other/best.pt"},
                ],
                "trigger_model": "configs/fixtures/yolo/yolo_other/best.pt",
                "slice_model": "configs/fixtures/yolo/yolo_other/best.pt",
                "threshold": 0.5,
                "fusion_rule": "ensemble",
            },
        ],
    }
    path = cfg_dir / "candidates_models_array.yaml"
    _write_yaml(path, body)
    return path


def _make_policy(
    cfg_dir: Path,
    *,
    orphan_root: Path | None,
    inputs_files: list[str],
    inputs_globs: list[str],
    forbidden_segments: list[str],
) -> dict[str, Any]:
    """Build a fully v1-compliant policy mapping for the test fixtures."""
    return {
        "schema_version": 1,
        "rules_version": "1.0.0",
        "inputs": {
            "files": list(inputs_files),
            "globs": list(inputs_globs),
        },
        "orphan_root": str(orphan_root) if orphan_root is not None else None,
        "fixed_official_dev_root": str(cfg_dir / "fixtures" / "dev"),
        "forbidden_segments": list(forbidden_segments),
        "dfire_control": {
            "status": "not_available",
            "root": None,
            "manifest": None,
            "allowed_components": [],
            "evidence_ref": "docs/coordination/项目当前状态.md",
        },
        "indoor_holdout": {
            "status": "not_available",
            "reason": "indoor_holdout_not_built",
        },
        "source_family_rules": [],
        "plan_tier_rules": [],
        "status_rules": {
            "statuses": [
                "eligible_engineering_dev",
                "dev_contaminated",
                "independent_eval_only",
                "provenance_unknown",
            ],
        },
        "selection_provenance_overrides": [
            {
                "candidate_selector": "any_unknown",
                "value": "unknown",
                "evidence_ref": "tests/test_yolo_lineage_discovery.py",
                "evidence_sha256": "0" * 64,
            }
        ],
        "dhash": {
            "enabled": False,
            "algorithm": "project_dhash64_9x8_luma",
            "bits": 64,
            "hamming_threshold": 4,
        },
        "outputs": {"base_root": str(cfg_dir / "out")},
        "output_schema_version": 1,
    }


def _build_full_fixture(tmp_path: Path) -> dict[str, Path]:
    """Construct a fully-populated synthetic audit tree under tmp_path.

    Returns a dict with absolute paths to every file the test will
    reference. No F-drive / no OpenFire / no blind / no lockbox."""
    cfg_dir = tmp_path / "configs"
    fixtures = tmp_path / "fixtures"
    assets_dir = cfg_dir / "fixtures"
    yolo_dir = assets_dir / "yolo"
    qwen_dir = assets_dir / "qwen"
    runs_dir = tmp_path / "runs"

    # Create the YOLO weight files referenced by configs.
    (yolo_dir / "yolo_fire_dev01").mkdir(parents=True, exist_ok=True)
    (yolo_dir / "yolo_other").mkdir(parents=True, exist_ok=True)
    (yolo_dir / "yolo_fire_dev01" / "best.pt").write_bytes(b"PT-PRIMARY")
    (yolo_dir / "yolo_other" / "best.pt").write_bytes(b"PT-OTHER")

    # Create a synthetic args.yaml for the YOLO models.
    (yolo_dir / "yolo_fire_dev01" / "args.yaml").write_text(
        "seed: 42\nmodel: yolov8n.pt\ndata: data.yaml\n",
        encoding="utf-8",
    )
    (yolo_dir / "yolo_other" / "args.yaml").write_text(
        "seed: 7\nmodel: yolov8s.pt\ndata: data.yaml\n",
        encoding="utf-8",
    )

    # Create Qwen adapter / args (we never read them; they only exist
    # so the existence/SHA capture path can be exercised).
    (qwen_dir / "qwen_lora_v1").mkdir(parents=True, exist_ok=True)
    (qwen_dir / "qwen_lora_v1" / "adapter").write_bytes(b"ADAPTER")
    (qwen_dir / "qwen_lora_v1" / "args.yaml").write_text(
        "base_model_id: Qwen/Qwen2-VL-2B-Instruct\n",
        encoding="utf-8",
    )

    # Orphan scan root: runs/<a>/weights/best.pt and
    # runs/<b>/weights/best.pt, plus a forbidden-named child
    # ``runs/blind_val_v1/weights/best.pt`` that must be skipped.
    (runs_dir / "a" / "weights").mkdir(parents=True, exist_ok=True)
    (runs_dir / "b" / "weights").mkdir(parents=True, exist_ok=True)
    (runs_dir / "blind_val_v1" / "weights").mkdir(parents=True, exist_ok=True)
    (runs_dir / "a" / "weights" / "best.pt").write_bytes(b"PT-ORPHAN-A")
    (runs_dir / "b" / "weights" / "best.pt").write_bytes(b"PT-ORPHAN-B")
    (runs_dir / "blind_val_v1" / "weights" / "best.pt").write_bytes(b"PT-FORBIDDEN")

    # Fixed official dev root (empty is fine; we never read it here).
    (fixtures / "dev").mkdir(parents=True, exist_ok=True)

    _write_fleet(cfg_dir)
    _write_active_candidate(cfg_dir)
    _write_frozen_candidate(cfg_dir)
    _write_two_stage(cfg_dir)
    _write_pure_qwen_config(cfg_dir)
    _write_models_array_candidate(cfg_dir)

    return {
        "cfg_dir": cfg_dir,
        "fixtures": fixtures,
        "assets_dir": assets_dir,
        "yolo_dir": yolo_dir,
        "qwen_dir": qwen_dir,
        "orphan_root": runs_dir,
        "primary_pt": yolo_dir / "yolo_fire_dev01" / "best.pt",
        "other_pt": yolo_dir / "yolo_other" / "best.pt",
        "orphan_a": runs_dir / "a" / "weights" / "best.pt",
        "orphan_b": runs_dir / "b" / "weights" / "best.pt",
        "forbidden_orphan": runs_dir / "blind_val_v1" / "weights" / "best.pt",
        "frozen_file": cfg_dir / "frozen_candidates" / "20260101_000000_cand_frozen.yaml",
        "prototype_file": cfg_dir / "prototypes" / "two_stage_yolo_vlm_v1.yaml",
        "pure_qwen_file": cfg_dir / "candidates_pure_qwen.yaml",
        "models_array_file": cfg_dir / "candidates_models_array.yaml",
        "fleet_file": cfg_dir / "MODEL_FLEET.yaml",
        "active_candidate_file": cfg_dir / "candidates_val.yaml",
    }


def _build_policy(roots: dict[str, Path]) -> dict[str, Any]:
    return _make_policy(
        roots["cfg_dir"],
        orphan_root=roots["orphan_root"],
        inputs_files=[
            str(roots["fleet_file"]),
            str(roots["active_candidate_file"]),
            str(roots["models_array_file"]),
            str(roots["pure_qwen_file"]),
        ],
        inputs_globs=[
            str(roots["cfg_dir"] / "frozen_candidates" / "*.yaml"),
            str(roots["cfg_dir"] / "prototypes" / "two_stage_*.yaml"),
        ],
        forbidden_segments=[
            "blind_val_v1",
            "blind_val_v2",
            "blind_val_v2_lockbox",
            "stress_blind_v1",
            "lockbox",
            "openfire",
        ],
    )


# ---------------------------------------------------------------------------
# 1. Source-channel coverage
# ---------------------------------------------------------------------------


def test_discovery_covers_all_required_source_channels(tmp_path: Path) -> None:
    """``discover()`` must produce items covering fleet, candidate,
    frozen, prototype, orphan_scan, and scope_exclusion. The proof of
    full coverage is the set of source channels, not the cardinality
    of any single channel."""
    from scripts.yolo_lineage.discovery import discover

    roots = _build_full_fixture(tmp_path)
    policy = _build_policy(roots)

    result = discover(policy)
    channels = {item["source_channel"] for item in result["items"]}
    assert channels == {
        "fleet",
        "candidate",
        "frozen",
        "prototype",
        "orphan_scan",
        "scope_exclusion",
    }


def test_discovery_conservation_invariant_holds(tmp_path: Path) -> None:
    """``discovered_count`` MUST equal the sum of
    ``terminal_disposition`` counts. Any silent omission breaks the
    invariant and the audit must refuse to publish a final ledger."""
    from scripts.yolo_lineage.discovery import discover

    roots = _build_full_fixture(tmp_path)
    policy = _build_policy(roots)

    result = discover(policy)
    summed = sum(result["disposition_counts"].values())
    assert result["discovered_count"] == summed
    assert result["discovered_count"] == len(result["items"])


# ---------------------------------------------------------------------------
# 2. Reference extraction from candidate / fleet / prototype / frozen
# ---------------------------------------------------------------------------


def test_reference_extraction_covers_all_legacy_forms(tmp_path: Path) -> None:
    """``discover()`` must extract references from:

    * ``candidate.model`` (single)
    * ``candidate.models[].path`` (array)
    * ``candidate.trigger_model`` and ``candidate.slice_model``
    * ``prototype.proposal.model`` and ``prototype.proposal.weights``
    * ``fleet.artifact`` (weights_path + training_args)
    * frozen snapshot files (treated as a separate source channel)

    Each declared reference becomes exactly one ``AssetReference`` row
    per source channel; multi-owner aggregation is tested separately."""
    from scripts.yolo_lineage.discovery import discover

    roots = _build_full_fixture(tmp_path)
    policy = _build_policy(roots)

    result = discover(policy)
    keys = {
        (item["source_channel"], item.get("field_origin"), item["path"])
        for item in result["items"]
    }

    # Normalise declared paths so we can match against resolved-file
    # paths. The YAML files store relative paths; the discovery
    # layer emits the *as-written* spelling without resolving, so we
    # must compare against the as-written string the test fixture
    # produced.
    primary_decl = "configs/fixtures/yolo/yolo_fire_dev01/best.pt"
    other_decl = "configs/fixtures/yolo/yolo_other/best.pt"

    # Single-model candidate — candidate.channel, model.
    assert any(
        item["source_channel"] == "candidate"
        and item["path"] == primary_decl
        for item in result["items"]
    ), "expected a candidate-channel item pointing at primary_decl"

    # Two-stage prototype — prototype.channel, proposal.model.
    assert any(
        item["source_channel"] == "prototype"
        and item["path"] == other_decl
        for item in result["items"]
    ), "expected a prototype-channel item pointing at other_decl"

    # Fleet.artifact — fleet.channel, artifact.weights_path.
    assert any(
        item["source_channel"] == "fleet"
        and item["path"] == primary_decl
        for item in result["items"]
    ), "expected a fleet-channel item pointing at primary_decl"

    # Frozen snapshot — frozen.channel, model.
    assert any(
        item["source_channel"] == "frozen"
        and item["path"] == primary_decl
        for item in result["items"]
    ), "expected a frozen-channel item pointing at primary_decl"

    # models[].path — candidate.channel, field_origin in {"models[].path"}.
    assert any(
        item["source_channel"] == "candidate"
        and item.get("field_origin") == "models[].path"
        and item["path"] == other_decl
        for item in result["items"]
    ), "expected a candidate-channel models[].path item pointing at other_decl"

    # trigger_model / slice_model — candidate.channel, field_origin in
    # {"trigger_model", "slice_model"}.
    assert any(
        item["source_channel"] == "candidate"
        and item.get("field_origin") == "trigger_model"
        for item in result["items"]
    ), "expected a candidate-channel trigger_model item"
    assert any(
        item["source_channel"] == "candidate"
        and item.get("field_origin") == "slice_model"
        for item in result["items"]
    ), "expected a candidate-channel slice_model item"

    # training_args is a non-weight declaration; it must still be
    # captured but with a separate field_origin so the asset layer can
    # treat it as a metadata file, not a weight.
    assert any(
        item["source_channel"] == "fleet"
        and item.get("field_origin") == "training_args"
        for item in result["items"]
    ), "expected a fleet-channel training_args item"

    # Anchor the truthy-set check on ``keys`` so it cannot be skipped.
    assert keys  # truthy: at least one (channel, field_origin, path) row


# ---------------------------------------------------------------------------
# 3. Multi-owner aggregation
# ---------------------------------------------------------------------------


def test_same_path_multiple_owners_is_one_asset_reference(tmp_path: Path) -> None:
    """A single YOLO weight referenced by the active candidate AND the
    frozen snapshot AND fleet.artifact MUST collapse into ONE
    ``AssetReference`` whose ``owners`` list is the union of owner ids.
    The total discovery count covers items, NOT owner-paths."""
    from scripts.yolo_lineage.discovery import discover

    roots = _build_full_fixture(tmp_path)
    policy = _build_policy(roots)

    result = discover(policy)
    primary = "configs/fixtures/yolo/yolo_fire_dev01/best.pt"
    refs = result["asset_references"]
    matches = [r for r in refs if r["path"] == primary]
    assert len(matches) == 1, (
        f"expected exactly one AssetReference for {primary}, got "
        f"{len(matches)}"
    )
    agg = matches[0]
    # The spec says "same path under multiple owners is one
    # AssetReference with owners list union". The owners list is the
    # union of alias ids across every source channel that
    # referenced the path. The source-channel union is exposed
    # separately so callers can tell which channels observed the
    # asset.
    assert "candidate" in agg["channels"]
    assert "frozen" in agg["channels"]
    assert "fleet" in agg["channels"]
    assert "cand_active" in agg["owners"]
    assert "cand_frozen" in agg["owners"]
    assert "yolo_fire_dev01" in agg["owners"]
    # discovered_count counts items, not owner-paths: the size
    # relationship ``discovered_count == len(asset_references)`` is
    # NOT guaranteed (items can reference the same path multiple times
    # across different field_origins within a single channel) but the
    # per-path cardinality is constrained to ONE reference.
    assert result["discovered_count"] == len(result["items"])


# ---------------------------------------------------------------------------
# 4. Pure-Qwen scope exclusion (must precede artifact-like interpretation)
# ---------------------------------------------------------------------------


def test_pure_qwen_config_is_scope_exclusion_before_scalar_interpretation(
    tmp_path: Path,
) -> None:
    """A candidate whose ``framework`` ∈ {transformers, transformers_peft}
    or whose ``mode == qwen2_vl`` MUST be marked as a ``scope_exclusion``
    with reason ``deferred_to_pure_qwen_ledger`` BEFORE any artifact-like
    scalar field is interpreted as a YOLO weight."""
    from scripts.yolo_lineage.discovery import discover

    roots = _build_full_fixture(tmp_path)
    policy = _build_policy(roots)

    result = discover(policy)
    pure_qwen_items = [
        item for item in result["items"]
        if item["source_channel"] == "scope_exclusion"
        and item["declared_candidate_id"] == "cand_pure_qwen"
    ]
    assert pure_qwen_items, "expected one scope_exclusion item for cand_pure_qwen"
    assert all(
        item["reason"] == "deferred_to_pure_qwen_ledger" for item in pure_qwen_items
    )
    # Crucially: the pure-Qwen config's "model" string MUST NOT appear
    # as a candidate-channel YOLO weight item.
    pure_qwen_path = str(roots["qwen_dir"] / "qwen_lora_v1" / "adapter")
    bad = [
        item for item in result["items"]
        if item["source_channel"] == "candidate"
        and item["path"] == pure_qwen_path
    ]
    assert not bad, (
        "pure-Qwen adapter path leaked into candidate channel; the "
        "pure-Qwen detection must fire before reference extraction"
    )


# ---------------------------------------------------------------------------
# 5. Orphan scan: forbidden child + reparse child, before descent
# ---------------------------------------------------------------------------


def test_orphan_scan_skips_forbidden_child_without_descending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``orphan_scan`` MUST use ``iter_safe_files('**/weights/best.pt')``
    inside the allowed ``orphan_root``; the forbidden-named child
    ``blind_val_v1/weights/best.pt`` is skipped before descent and
    never reaches the result list. The ``scan_errors`` block carries
    a sanitized ``kind`` and ``matched_token`` for the skipped child."""
    from scripts.yolo_lineage import discovery
    from scripts.yolo_lineage.discovery import discover as discover_fn
    from scripts.yolo_lineage.safety import iter_safe_files

    roots = _build_full_fixture(tmp_path)
    policy = _build_policy(roots)

    # Spy on iter_safe_files to confirm discovery calls it with the
    # required pattern and the policy's forbidden_segments.
    captured = {}

    def _spy(root_fact, *, pattern, forbidden_segments):
        captured["pattern"] = pattern
        captured["forbidden_segments"] = list(forbidden_segments)
        return iter_safe_files(
            root_fact, pattern=pattern, forbidden_segments=forbidden_segments,
        )

    monkeypatch.setattr(discovery, "iter_safe_files", _spy)

    result = discover_fn(policy)

    assert captured["pattern"] == "**/weights/best.pt"
    assert "blind_val_v1" in captured["forbidden_segments"]

    orphan_paths = {
        item["path"] for item in result["items"]
        if item["source_channel"] == "orphan_scan"
    }
    assert str(roots["orphan_a"]) in orphan_paths
    assert str(roots["orphan_b"]) in orphan_paths
    assert str(roots["forbidden_orphan"]) not in orphan_paths

    # Sanitized scan error must mention the forbidden token but not the
    # forbidden path.
    err_kinds = [e.get("kind") for e in result["scan_errors"]]
    assert "forbidden_segment" in err_kinds
    relevant = [
        e for e in result["scan_errors"]
        if e.get("kind") == "forbidden_segment"
    ]
    assert any(
        e.get("matched_token") == "blind_val_v1" for e in relevant
    )
    for err in relevant:
        assert str(roots["forbidden_orphan"]) not in json.dumps(err)


def test_orphan_scan_skips_reparse_child_without_descending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reparse-point child inside ``orphan_root`` MUST be skipped via
    ``iter_safe_files`` BEFORE the discovery layer touches it. The
    error is sanitized (kind + owner_index only, no full path)."""
    from scripts.yolo_lineage import discovery
    from scripts.yolo_lineage.discovery import discover as discover_fn
    from scripts.yolo_lineage.safety import PathFact

    roots = _build_full_fixture(tmp_path)

    # Build a synthetic ``iter_safe_files`` that returns the real
    # orphan_a / orphan_b files plus a reparse-style error that
    # simulates ``iter_safe_files`` having skipped a reparse child.
    def _fake(root_fact, *, pattern, forbidden_segments):
        # Sanity: the root fact MUST be a real PathFact (not a string).
        assert isinstance(root_fact, PathFact)
        files = [roots["orphan_a"], roots["orphan_b"]]
        errors = [{
            "kind": "reparse_child_skipped",
            "owner_index": -1,
        }]
        return files, errors

    monkeypatch.setattr(discovery, "iter_safe_files", _fake)

    policy = _build_policy(roots)
    result = discover_fn(policy)

    # Orphan scan still has the two safe hits.
    orphan_paths = {
        item["path"] for item in result["items"]
        if item["source_channel"] == "orphan_scan"
    }
    assert str(roots["orphan_a"]) in orphan_paths
    assert str(roots["orphan_b"]) in orphan_paths

    # The reparse scanning error is captured with sanitized kind.
    assert any(
        e.get("kind") == "reparse_child_skipped"
        for e in result["scan_errors"]
    )


# ---------------------------------------------------------------------------
# 6. Input capture: size / mtime / SHA-256
# ---------------------------------------------------------------------------


def test_inputs_capture_size_mtime_and_sha256(tmp_path: Path) -> None:
    """Every input file (configs + orphan hits) MUST have size, mtime,
    and SHA-256 captured. The SHA-256 of a known-byte file is the
    hashlib check value."""
    from scripts.yolo_lineage.discovery import discover

    roots = _build_full_fixture(tmp_path)
    policy = _build_policy(roots)

    result = discover(policy)
    inputs = result["inputs"]
    by_path = {entry["path"]: entry for entry in inputs}

    expected_sha = hashlib.sha256(b"PT-ORPHAN-A").hexdigest()
    target = by_path[str(roots["orphan_a"])]
    assert target["size"] == len(b"PT-ORPHAN-A")
    assert target["sha256"] == expected_sha
    assert "mtime" in target
    assert isinstance(target["mtime"], (int, float))


def test_discovery_fingerprint_excludes_timestamp_and_output(
    tmp_path: Path,
) -> None:
    """The ``discovery_fingerprint`` MUST be stable across repeated
    invocations on the same fixture. It MUST NOT include
    ``generated_at`` or any output-location field. Two consecutive
    calls therefore produce the same fingerprint."""
    from scripts.yolo_lineage.discovery import discover

    roots = _build_full_fixture(tmp_path)
    policy = _build_policy(roots)

    first = discover(policy)
    second = discover(policy)
    assert first["discovery_fingerprint"] == second["discovery_fingerprint"]
    assert "generated_at" not in first["discovery_fingerprint"]
    assert "out" not in first["discovery_fingerprint"].lower()


# ---------------------------------------------------------------------------
# 7. Scan errors: missing / guarded refuse are not silently dropped
# ---------------------------------------------------------------------------


def test_trailing_partial_path_errors_become_scan_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A trailing partial-path error (missing file, guarded refuse)
    becomes a sanitized ``scan_error`` entry — it must NOT be silently
    dropped. The error carries ``kind`` and ``token``; the full path
    is never echoed."""
    from scripts.yolo_lineage import discovery
    from scripts.yolo_lineage.discovery import discover as discover_fn
    from scripts.yolo_lineage.safety import iter_safe_files

    roots = _build_full_fixture(tmp_path)

    # iter_safe_files reports a missing_root error for the orphan scan.
    def _spy(root_fact, *, pattern, forbidden_segments):
        return [roots["orphan_a"]], [{
            "kind": "missing_root",
            "owner_index": -1,
        }]

    monkeypatch.setattr(discovery, "iter_safe_files", _spy)
    policy = _build_policy(roots)
    result = discover_fn(policy)

    kinds = [e.get("kind") for e in result["scan_errors"]]
    assert "missing_root" in kinds
    # Verify the missing-root error is sanitized: no full path leaks.
    for err in result["scan_errors"]:
        assert str(roots["forbidden_orphan"]) not in json.dumps(err)
        assert str(roots["orphan_root"]) not in json.dumps(err)


def test_missing_file_in_inputs_becomes_scan_error_with_dummy_fact(
    tmp_path: Path,
) -> None:
    """A configured input file that does not exist must be turned into
    a sanitized scan error rather than crashing the audit. The missing
    input still appears in ``inputs`` with ``exists=False`` and a null
    SHA-256 so downstream reconciliation can route it."""
    from scripts.yolo_lineage.discovery import discover

    roots = _build_full_fixture(tmp_path)
    missing = roots["cfg_dir"] / "missing_active.yaml"
    roots["cfg_dir"]  # silence unused
    policy = _build_policy(roots)
    # Inject a missing input file into the policy.
    policy["inputs"]["files"] = list(policy["inputs"]["files"]) + [str(missing)]

    result = discover(policy)
    by_path = {entry["path"]: entry for entry in result["inputs"]}
    assert str(missing) in by_path
    assert by_path[str(missing)]["exists"] is False
    assert by_path[str(missing)]["sha256"] is None
    assert any(
        e.get("kind") == "missing_input_file" for e in result["scan_errors"]
    )


# ---------------------------------------------------------------------------
# 8. Static guard: no forbidden libraries are imported
# ---------------------------------------------------------------------------


def test_discovery_module_does_not_import_forbidden_libraries(
    tmp_path: Path,
) -> None:
    """v1 forbids torch / ultralytics / transformers / PIL inside the
    lineage package. The discovery module source must not import any
    of them — they would make the package unsafe to load inside an
    untrusted environment and they would violate the read-only
    contract."""
    import importlib

    from scripts.yolo_lineage import discovery

    # Loading the module must not have side-imported torch / ultralytics
    # / transformers / PIL. We check the module's __dict__ for known
    # names; the absence of these names in ``sys.modules`` (through the
    # discovery module's attribute namespace) is the assertion.
    forbidden = ("torch", "ultralytics", "transformers", "PIL", "safetensors")
    for name in forbidden:
        # The package may not have its own attribute; we check the
        # loaded module file's source instead.
        importlib.reload(discovery)
        assert not hasattr(discovery, name), (
            f"discovery module leaked a {name!r} attribute via import"
        )

    # Static source check: read the source file and reject any
    # ``import torch`` / ``from torch`` / ``import ultralytics`` /
    # ``from transformers`` / ``import PIL`` / ``from PIL`` /
    # ``import safetensors`` lines.
    import re

    src_path = Path(discovery.__file__)
    text = src_path.read_text(encoding="utf-8")
    bad_patterns = [
        r"^\s*import\s+torch\b",
        r"^\s*from\s+torch\b",
        r"^\s*import\s+ultralytics\b",
        r"^\s*from\s+ultralytics\b",
        r"^\s*import\s+transformers\b",
        r"^\s*from\s+transformers\b",
        r"^\s*import\s+PIL\b",
        r"^\s*from\s+PIL\b",
        r"^\s*import\s+safetensors\b",
        r"^\s*from\s+safetensors\b",
    ]
    for pat in bad_patterns:
        match = re.search(pat, text, flags=re.MULTILINE)
        assert match is None, (
            f"forbidden import matched {pat!r} in {src_path}: {match.group(0)!r}"
        )


# ---------------------------------------------------------------------------
# 9. Pure-Qwen fleet models are deferred (framework-based scope exclusion)
# ---------------------------------------------------------------------------


def test_fleet_pure_qwen_framework_becomes_scope_exclusion(
    tmp_path: Path,
) -> None:
    """A MODEL_FLEET model whose ``framework`` is ``transformers_peft``
    (or ``transformers``) is a pure-Qwen model. It MUST be deferred to
    the pure-Qwen ledger: zero kept references are registered for it and
    a single ``scope_exclusion`` item with reason
    ``deferred_to_pure_qwen_ledger`` is emitted instead.

    The fleet fixture carries a ``qwen_lora_v1`` model with
    ``framework=transformers_peft``; neither its ``weights_path`` nor its
    ``training_args`` may leak into a kept fleet reference."""
    from scripts.yolo_lineage.discovery import discover

    roots = _build_full_fixture(tmp_path)
    policy = _build_policy(roots)

    result = discover(policy)

    qwen_weights = "configs/fixtures/qwen/qwen_lora_v1/adapter"
    qwen_args = "configs/fixtures/qwen/qwen_lora_v1/args.yaml"
    fleet_paths = {
        item["path"] for item in result["items"]
        if item["source_channel"] == "fleet"
    }
    assert qwen_weights not in fleet_paths, (
        "pure-Qwen fleet weights_path leaked into a kept fleet reference"
    )
    assert qwen_args not in fleet_paths, (
        "pure-Qwen fleet training_args leaked into a kept fleet reference"
    )
    # It must never appear as an asset reference either.
    ref_paths = {r["path"] for r in result["asset_references"]}
    assert qwen_weights not in ref_paths
    assert qwen_args not in ref_paths

    excl = [
        item for item in result["items"]
        if item["source_channel"] == "scope_exclusion"
        and item.get("owner") == "qwen_lora_v1"
    ]
    assert len(excl) == 1, (
        "expected exactly one scope_exclusion item for the pure-Qwen "
        f"fleet model, got {len(excl)}"
    )
    assert excl[0]["reason"] == "deferred_to_pure_qwen_ledger"


# ---------------------------------------------------------------------------
# 10. Discovery fingerprint is content-only (mtime is excluded)
# ---------------------------------------------------------------------------


def test_discovery_fingerprint_is_content_only(tmp_path: Path) -> None:
    """Loading the same fixture and changing ONLY ``st_mtime`` (no
    content change) MUST leave ``discovery_fingerprint`` byte-for-byte
    identical. The fingerprint payload is content+path+exists+size+sha
    only; timestamps never enter it."""
    import os as _os
    import time as _time

    from scripts.yolo_lineage.discovery import discover

    roots = _build_full_fixture(tmp_path)
    policy = _build_policy(roots)

    first = discover(policy)["discovery_fingerprint"]

    # Bump mtime only, with no content change, on several inputs.
    new_time = _time.time() + 10_000
    for p in (roots["orphan_a"], roots["primary_pt"], roots["fleet_file"]):
        _os.utime(p, (new_time, new_time))

    second = discover(policy)["discovery_fingerprint"]
    assert first == second, (
        "discovery_fingerprint changed after an mtime-only bump; the "
        "fingerprint must be content-only"
    )


# ---------------------------------------------------------------------------
# 11. Forbidden token matched as a substring inside a path segment
# ---------------------------------------------------------------------------


def test_forbidden_substring_in_path_segment_is_caught(tmp_path: Path) -> None:
    """A reference whose path segment merely CONTAINS a forbidden token
    (e.g. ``blind_val_v1_attacker``) MUST be recorded as a
    ``scan_error`` with ``kind='forbidden_segment'``. The
    ``matched_token`` echoes the original forbidden token
    ``blind_val_v1`` — never the wider parent segment."""
    from scripts.yolo_lineage.discovery import discover

    roots = _build_full_fixture(tmp_path)

    attacker = roots["cfg_dir"] / "candidates_attacker.yaml"
    _write_yaml(attacker, {
        "schema_version": 1,
        "candidates": [
            {
                "candidate_id": "cand_attacker",
                "model": "configs/fixtures/yolo/blind_val_v1_attacker/best.pt",
                "threshold": 0.5,
                "fusion_rule": "single",
            },
        ],
    })

    policy = _build_policy(roots)
    policy["inputs"]["files"] = list(policy["inputs"]["files"]) + [str(attacker)]
    # Disable the orphan scan so the ONLY possible source of a
    # forbidden_segment error is the attacker candidate's substring
    # path — otherwise the fixture's exact-match ``runs/blind_val_v1``
    # dir would mask whether the substring rule fired at all.
    policy["orphan_root"] = None

    result = discover(policy)

    forbidden_errs = [
        e for e in result["scan_errors"]
        if e.get("kind") == "forbidden_segment"
    ]
    assert any(
        e.get("matched_token") == "blind_val_v1" for e in forbidden_errs
    ), "expected a forbidden_segment scan_error with matched_token blind_val_v1"
    # The matched_token must be the token, never the wider parent segment.
    assert all(
        e.get("matched_token") != "blind_val_v1_attacker"
        for e in forbidden_errs
    )
    # The attacker reference must terminate as a hard_error item, not a
    # kept candidate reference.
    attacker_items = [
        item for item in result["items"]
        if item["path"] == "configs/fixtures/yolo/blind_val_v1_attacker/best.pt"
    ]
    assert attacker_items, "expected a discovery item for the attacker path"
    assert all(
        item["terminal_disposition"] == "hard_error" for item in attacker_items
    )


def test_iter_safe_files_skips_substring_forbidden_dir(tmp_path: Path) -> None:
    """The same substring rule holds on disk: ``iter_safe_files`` MUST
    skip a child directory whose name merely CONTAINS a forbidden token
    (``blind_val_v1_attacker``) and never descend into it. The sanitized
    error echoes the token ``blind_val_v1``, not the wider segment."""
    from scripts.yolo_lineage.safety import guard_path, iter_safe_files

    root = tmp_path / "runs"
    root.mkdir()
    (root / "exp_safe" / "weights").mkdir(parents=True)
    (root / "exp_safe" / "weights" / "best.pt").write_bytes(b"ok")

    attacker = root / "blind_val_v1_attacker" / "weights"
    attacker.mkdir(parents=True)
    (attacker / "best.pt").write_bytes(b"leak")

    root_fact = guard_path(
        root,
        allowed_roots=[tmp_path],
        forbidden_segments=[],
        must_exist=True,
    )

    files, errors = iter_safe_files(
        root_fact,
        pattern="**/weights/best.pt",
        forbidden_segments=["blind_val_v1"],
    )

    rels = [str(p).replace("\\", "/") for p in files]
    assert any("exp_safe/weights/best.pt" in r for r in rels)
    assert not any("blind_val_v1_attacker" in r for r in rels), (
        "iter_safe_files descended into a substring-forbidden directory"
    )

    forbidden_errs = [
        e for e in errors if e.get("kind") == "forbidden_segment"
    ]
    assert any(
        e.get("matched_token") == "blind_val_v1" for e in forbidden_errs
    )
    assert all(
        e.get("matched_token") != "blind_val_v1_attacker"
        for e in forbidden_errs
    )


# ---------------------------------------------------------------------------
# 2026-07-26: slash-canonicalization dedup (Windows path identity)
# ---------------------------------------------------------------------------


def test_orphan_vs_kept_dedup_uses_forward_slash_canonical_form(
    tmp_path: Path,
) -> None:
    """Regression for the v1.1 dedup fix (2026-07-26).

    The active candidate spells a YOLO weight with forward slashes
    (``F:/AI/.../weights/best.pt``) while the orphan scan on Windows
    reports the same physical file with native backslashes
    (``F:\\AI\\...\\weights\\best.pt``). The discovery layer MUST
    suppress the duplicate orphan item so a single physical weight is
    recognised once via the asset_references aggregator. Without
    the canonical-form dedup, items[] double-counts the same file
    and ``safe_for_evaluation`` would falsely report
    ``provenance_unknown`` candidates that are actually eligible.

    The fixture creates a single ``weights/best.pt`` under the
    orphan root and references it from a candidate yaml with a
    forward-slash spelling. The orphan scan produces a single
    ``orphan_scan`` row with a Windows-backslash spelling; the
    dedup MUST drop that row from ``items`` (the file fact is still
    captured under ``inputs`` so the SHA is preserved).
    """
    from scripts.yolo_lineage.discovery import discover

    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    runs_root = tmp_path / "runs"
    run_dir = runs_root / "yolo_b_layer_one"
    (run_dir / "weights").mkdir(parents=True)
    weight = run_dir / "weights" / "best.pt"
    weight.write_bytes(b"fake-weight-bytes")

    # Candidate yaml declares the SAME file with a forward-slash
    # spelling (POSIX-style) — the typical YAML convention used by
    # every other candidates_*.yaml in the repo.
    cand = {
        "candidates": [
            {
                "candidate_id": "b_yolo_b_layer_one",
                "registry_alias": "b_yolo_b_layer_one",
                "model": str(weight).replace("\\", "/"),
                "threshold": 0.14,
            },
        ],
    }
    (cfg_dir / "candidates_b_layer_test.yaml").write_text(
        json.dumps(cand, ensure_ascii=False, sort_keys=False),
        encoding="utf-8",
    )

    policy = {
        "schema_version": 1,
        "rules_version": "1.0.0",
        "inputs": {
            "files": [str((cfg_dir / "candidates_b_layer_test.yaml").relative_to(tmp_path)).replace("\\", "/")],
            "globs": [],
        },
        "orphan_root": str(runs_root).replace("\\", "/"),
        "fixed_official_dev_root": str(tmp_path / "dev_root"),
        "forbidden_segments": [
            "blind_val_v1", "blind_val_v2", "blind_val_v2_lockbox",
            "stress_blind_v1", "lockbox", "openfire",
        ],
        "dfire_control": {"status": "not_available", "root": None, "manifest": None, "allowed_components": []},
        "indoor_holdout": {"status": "not_available", "reason": "indoor_holdout_not_built"},
        "source_family_rules": [],
        "plan_tier_rules": [],
        "status_rules": {"statuses": [
            "eligible_engineering_dev", "dev_contaminated",
            "independent_eval_only", "provenance_unknown",
        ]},
        "selection_provenance_overrides": [],
        "dhash": {"enabled": False, "algorithm": "x", "bits": 64, "hamming_threshold": 4},
        "outputs": {"base_root": str(tmp_path / "out_root")},
        "output_schema_version": 1,
    }
    (cfg_dir / "policy.yaml").write_text(
        json.dumps(policy, ensure_ascii=False, sort_keys=False),
        encoding="utf-8",
    )
    import os as _os
    saved = _os.getcwd()
    try:
        _os.chdir(tmp_path)
        loaded = json.loads((cfg_dir / "policy.yaml").read_text(encoding="utf-8"))
        result = discover(loaded)
    finally:
        _os.chdir(saved)

    items = list(result["items"] or [])
    candidate_items = [
        i for i in items
        if str(i.get("source_channel")) == "candidate"
        and "yolo_b_layer_one" in str(i.get("path") or "")
    ]
    orphan_items = [
        i for i in items
        if str(i.get("source_channel")) == "orphan_scan"
        and "yolo_b_layer_one" in str(i.get("path") or "")
    ]

    assert len(candidate_items) == 1, (
        f"expected exactly one kept item, got {len(candidate_items)}"
    )
    assert len(orphan_items) == 0, (
        "orphan_scan produced an item for a path the candidate "
        "already covered (backslash-vs-forward-slash equality): "
        f"{[i.get('path') for i in orphan_items]}"
    )

    inputs = list(result["inputs"] or [])
    weight_facts = [
        f for f in inputs
        if "yolo_b_layer_one/weights/best.pt" in str(f.get("path") or "").replace("\\", "/")
    ]
    assert weight_facts, "best.pt input fact was not preserved"
    assert weight_facts[0]["sha256"], "best.pt input fact lacks sha256"
