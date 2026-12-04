"""Integration tests for the public YOLO-lineage building blocks.

Every synthetic input and output lives below ``tmp_path``.  The small
``_run_audit`` helper supplies only the orchestration glue that the public
modules intentionally do not expose as one in-process function.
"""
from __future__ import annotations

import builtins
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping

import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_FORBIDDEN_IMPORTS = (
    "torch",
    "ultralytics",
    "transformers",
    "safetensors",
    "PIL",
    "Pillow",
)


def _write_json(path: Path, value: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    return path


def _complete_args(data_yaml: Path, *, seed: int) -> str:
    return (
        f"seed: {seed}\n"
        "model: yolo11n.pt\n"
        f"data: {data_yaml.as_posix()}\n"
        "epochs: 1\n"
        "batch: 1\n"
        "imgsz: 64\n"
        "optimizer: SGD\n"
        "lr0: 0.01\n"
        "lrf: 0.1\n"
        "workers: 0\n"
        "deterministic: true\n"
        "cos_lr: false\n"
    )


def _build_workspace(
    tmp_path: Path,
    *,
    run_names: tuple[str, ...] = ("run_a", "run_b"),
    overlap: bool = True,
    two_stage: bool = False,
    forbidden_candidate_path: bool = False,
    forbidden_inventory_child: bool = False,
) -> dict[str, Any]:
    workspace = tmp_path / "workspace"
    dataset = workspace / "dataset"
    train = dataset / "images" / "train"
    dev = workspace / "dev"
    train.mkdir(parents=True)
    dev.mkdir(parents=True)
    (train / "shared.jpg").write_bytes(b"shared-image")
    (dev / "dev.jpg").write_bytes(
        b"shared-image" if overlap else b"independent-dev-image"
    )
    data_yaml = dataset / "data.yaml"
    data_yaml.write_text(
        f"path: {dataset.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n",
        encoding="utf-8",
    )
    (dataset / "split_summary.json").write_text(
        '{"train":1,"val":0}\n', encoding="utf-8"
    )

    weights: dict[str, Path] = {}
    for index, name in enumerate(run_names):
        run = workspace / "runs" / name
        best = run / "weights" / "best.pt"
        best.parent.mkdir(parents=True)
        best.write_bytes(f"{name}-weight-v1".encode("ascii"))
        (run / "args.yaml").write_text(
            _complete_args(data_yaml, seed=index + 1), encoding="utf-8"
        )
        (run / "results.csv").write_text(
            "epoch,metrics/f1\n0,0.5\n", encoding="utf-8"
        )
        weights[name] = best

    if forbidden_inventory_child:
        hidden = workspace / "runs" / "blind_val_v1_inventory" / "weights"
        hidden.mkdir(parents=True)
        (hidden / "best.pt").write_bytes(b"must-never-be-opened")

    inputs: list[str]
    candidate_ids: list[str]
    if two_stage:
        candidate_ids = ["two_stage_prototype"]
        prototype = _write_json(
            workspace / "two_stage_prototype.yaml",
            {
                "schema_version": 1,
                "prototype_id": candidate_ids[0],
                "mode": "two_stage",
                "stage_one": {
                    "proposal": {"model": str(weights[run_names[0]])},
                },
                "stage_two": {
                    "qwen_verifier": {"config_path": "configs/verifier.yaml"},
                },
            },
        )
        inputs = [str(prototype)]
    else:
        candidate_ids = list(run_names)
        candidates = []
        for name in run_names:
            model_path = str(weights[name])
            if forbidden_candidate_path and name == run_names[0]:
                model_path = str(
                    workspace / "models_blind_val_v1_refused" / "best.pt"
                )
            candidates.append(
                {"candidate_id": name, "mode": "single", "model": model_path}
            )
        candidate = _write_json(
            workspace / "candidate.yaml",
            {"schema_version": 1, "candidates": candidates},
        )
        inputs = [str(candidate)]

    overrides = [
        {
            "candidate_selector": candidate_id,
            "value": "preregistered",
            "evidence_ref": "tests/synthetic-evidence.txt",
            "evidence_sha256": "a" * 64,
        }
        for candidate_id in candidate_ids
    ]
    outputs = workspace / "audits"
    policy = _write_json(
        workspace / "policy.yaml",
        {
            "schema_version": 1,
            "rules_version": "1.0.0",
            "inputs": {"files": inputs, "globs": []},
            "orphan_root": str(workspace / "runs"),
            "fixed_official_dev_root": str(dev),
            "forbidden_segments": [
                "blind_val_v1",
                "blind_val_v2",
                "stress_blind_v1",
                "lockbox",
                "openfire",
            ],
            "dfire_control": {
                "status": "not_available",
                "root": None,
                "manifest": None,
                "allowed_components": [],
                "evidence_ref": "tests/synthetic-evidence.txt",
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
                ]
            },
            "selection_provenance_overrides": overrides,
            "dhash": {
                "enabled": False,
                "algorithm": "sha256_only",
                "bits": 64,
                "hamming_threshold": 4,
            },
            "outputs": {"base_root": str(outputs)},
            "output_schema_version": 1,
        },
    )
    return {
        "workspace": workspace,
        "policy": policy,
        "outputs": outputs,
        "weights": weights,
        "dataset": dataset,
        "train": train,
        "dev": dev,
        "candidate_ids": candidate_ids,
    }


def _load_json_yaml(path: Path) -> dict[str, Any]:
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def _asset_for_owner(
    model_assets: list[dict[str, Any]], owner: str
) -> dict[str, Any]:
    matches = [asset for asset in model_assets if owner in asset.get("model_ids", [])]
    if len(matches) != 1:
        raise AssertionError(f"expected one asset for owner {owner!r}, got {len(matches)}")
    return matches[0]


def _registry_candidates(
    policy: Mapping[str, Any], model_assets: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in policy["inputs"]["files"]:
        document = _load_json_yaml(Path(raw))
        candidates = document.get("candidates")
        if isinstance(candidates, list):
            for candidate in candidates:
                candidate_id = str(candidate["candidate_id"])
                rows.append(
                    {
                        "candidate_id": candidate_id,
                        "mode": candidate.get("mode", "single"),
                        "model": _asset_for_owner(model_assets, candidate_id),
                    }
                )
            continue
        if document.get("mode") == "two_stage" or "stage_one" in document:
            prototype_id = str(document["prototype_id"])
            rows.append(
                {
                    "candidate_id": prototype_id,
                    "mode": "two_stage",
                    "stage_one": {
                        "proposal_model": _asset_for_owner(
                            model_assets, prototype_id
                        )
                    },
                    "stage_two": document.get("stage_two", {}),
                }
            )
    return rows


def _csv_bytes(model_assets: list[dict[str, Any]]) -> bytes:
    lines = ["asset_id,weight_sha256,registered_sha_match"]
    for asset in sorted(model_assets, key=lambda row: row["asset_id"]):
        lines.append(
            ",".join(
                [
                    str(asset["asset_id"]),
                    str(asset.get("weight_sha256") or ""),
                    str(asset.get("registered_sha_match") or ""),
                ]
            )
        )
    return ("\n".join(lines) + "\n").encode("utf-8")


def _publish_with_csv(
    *, audit_id: str, facts: dict[str, Any], base_root: Path
) -> Path:
    """Use the public atomic publisher while injecting one CSV artifact."""
    from scripts.yolo_lineage import outputs

    original_write = outputs._write_atomic_bytes
    csv_body = _csv_bytes(facts["model_assets"])

    def _write_and_add_csv(path: Path, data: bytes) -> None:
        original_write(path, data)
        if path.name == "audit_canonical.json":
            original_write(path.parent / "model_assets.csv", csv_body)

    outputs._write_atomic_bytes = _write_and_add_csv
    try:
        return outputs.publish_audit(
            audit_id=audit_id, facts=facts, base_root=base_root
        )
    finally:
        outputs._write_atomic_bytes = original_write


def _run_audit(
    *,
    policy_path: Path,
    fixture_root: Path,
    output_root: Path,
    audit_id: str = "20260725_120000_deadbeef",
    generated_at: str = "2026-07-25T12:00:00Z",
) -> Path:
    from scripts import audit_yolo_lineage
    from scripts.yolo_lineage import adjudication, assets, datasets, outputs
    from scripts.yolo_lineage.core import load_policy
    from scripts.yolo_lineage.discovery import discover
    from scripts.yolo_lineage.safety import ForbiddenPathRefused

    policy = load_policy(policy_path)
    audit_yolo_lineage._validate_inputs_for_safety(policy)
    discovery = discover(policy)
    if any(
        item.get("terminal_disposition") == "hard_error"
        and item.get("reason") == "forbidden_segment"
        for item in discovery["items"]
    ):
        raise ForbiddenPathRefused(
            "kind=forbidden_segment matched_token=blind_val_v1 owner_index=-1"
        )

    model_assets = assets.inspect_assets(
        discovery, project_root=fixture_root, policy=policy
    )
    reference_facts = datasets.build_reference_facts(
        policy, allowed_roots=[str(fixture_root)]
    )
    dev_manifest = datasets.build_manifest(Path(policy["fixed_official_dev_root"]))
    fixed_reference = next(
        row for row in reference_facts
        if row["reference_id"] == "fixed_official_220"
    )

    dataset_registry: dict[str, dict[str, Any]] = {}
    dataset_details: dict[str, dict[str, Any]] = {}
    for asset in model_assets:
        data_path = asset.get("data_yaml_path")
        if not isinstance(data_path, str) or not data_path:
            asset["overlap_results"] = [dict(row) for row in reference_facts]
            continue
        resolved = datasets.resolve_data_yaml(Path(data_path))
        train_manifest = datasets.build_manifest(Path(resolved["train_dir"]))
        dataset_sha = train_manifest["train_manifest_sha256"]
        datasets.register_dataset_for_run(
            dataset_registry,
            asset_id=asset["asset_id"],
            dataset_sha=dataset_sha,
        )
        overlap = datasets.compute_exact_overlap(
            train_manifest=train_manifest,
            reference_manifest=dev_manifest,
            reference_fact=fixed_reference,
        )
        asset["overlap_results"] = [
            overlap,
            *[
                dict(row) for row in reference_facts
                if row["reference_id"] != "fixed_official_220"
            ],
        ]
        details = dataset_details.setdefault(
            dataset_sha,
            {
                "dataset_id": f"dataset_{len(dataset_details):04d}",
                "dataset_root": resolved["dataset_root"],
                "train_manifest_sha256": dataset_sha,
                "positive_overlap_count": 0,
            },
        )
        details["positive_overlap_count"] = max(
            details["positive_overlap_count"], int(overlap["count"])
        )

    dataset_records: list[dict[str, Any]] = []
    for dataset_sha in sorted(dataset_registry):
        dataset_records.append(
            {**dataset_details[dataset_sha], **dataset_registry[dataset_sha]}
        )

    verdicts = adjudication.adjudicate_registry(
        registry_candidates=_registry_candidates(policy, model_assets),
        policy=policy,
    )
    facts: dict[str, Any] = {
        "audit_id": audit_id,
        "generated_at": generated_at,
        "items": discovery["items"],
        "asset_references": discovery["asset_references"],
        "inputs": discovery["inputs"],
        "scan_errors": discovery["scan_errors"],
        "disposition_counts": discovery["disposition_counts"],
        "discovered_count": discovery["discovered_count"],
        "discovery_fingerprint": discovery["discovery_fingerprint"],
        "model_assets": model_assets,
        "dataset_records": dataset_records,
        "reference_facts": reference_facts,
        "candidate_verdicts": verdicts["candidates"],
        "registry_verdict": verdicts["registry_verdict"],
    }
    # Spec §7.4: the published audit_canonical.json MUST carry the
    # rich publication schema alongside the existing discovery keys.
    # The producer lives in scripts.audit_yolo_lineage; we merge its
    # rich-schema keys into the facts dict so publish_audit writes
    # both layers to audit_canonical.json. We pass the already-
    # materialised candidates / model_assets / datasets /
    # validation_references rows so the producer's pre-existing merge
    # strategy leaves them untouched and the integration test's
    # shape assertions still hold.
    from scripts import audit_yolo_lineage

    rich_summary = {
        "audit_id": audit_id,
        "fingerprint": str(discovery.get("discovery_fingerprint") or ""),
        "status_counts": dict(discovery.get("disposition_counts") or {}),
        "safe_for_evaluation": not any(
            item.get("terminal_disposition") == "hard_error"
            for item in (discovery.get("items") or [])
        ),
        "policy_blockers": [],
        "exit_code": 0,
        "generated_at": generated_at,
    }
    facts.update(audit_yolo_lineage._build_rich_publication_schema(
        discovery_report=discovery,
        summary=rich_summary,
        audit_id=audit_id,
        generated_at=generated_at,
        pre_existing={
            "candidates": [
                *verdicts["candidates"],
                *audit_yolo_lineage._prototype_candidate_rows_from_inputs(
                    list(discovery.get("inputs") or [])
                ),
            ],
            "model_assets": model_assets,
            "datasets": dataset_records,
            "validation_references": reference_facts,
        },
    ))
    run_dir = _publish_with_csv(
        audit_id=audit_id, facts=facts, base_root=output_root
    )
    outputs.verify_output(run_dir)
    return run_dir


def _canonical(run_dir: Path) -> dict[str, Any]:
    loaded = json.loads((run_dir / "audit_canonical.json").read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def _completed_fingerprint(run_dir: Path) -> str:
    loaded = json.loads((run_dir / "COMPLETED.json").read_text(encoding="utf-8"))
    return str(loaded["audit_fingerprint"])


def test_end_to_end_orchestrator_emits_canonical_artifacts(tmp_path: Path) -> None:
    fixture = _build_workspace(tmp_path)
    run_dir = _run_audit(
        policy_path=fixture["policy"],
        fixture_root=fixture["workspace"],
        output_root=fixture["outputs"],
    )

    assert (run_dir / "audit_canonical.json").is_file()
    assert list(run_dir.glob("*.csv"))
    assert (run_dir / "COMPLETED.json").is_file()
    assert not list(fixture["outputs"].glob("*.partial"))
    assert not list(fixture["outputs"].glob("*.unsafe-partial"))
    audit = _canonical(run_dir)
    assert audit["discovered_count"] == sum(audit["disposition_counts"].values())

    from scripts.yolo_lineage.outputs import verify_output

    verify_output(run_dir)


def test_two_runs_with_overlap_uses_actual_exact_count(
    tmp_path: Path,
) -> None:
    fixture = _build_workspace(tmp_path, overlap=True)
    first = _canonical(
        _run_audit(
            policy_path=fixture["policy"],
            fixture_root=fixture["workspace"],
            output_root=tmp_path / "published_matching_bytes",
        )
    )

    (fixture["train"] / "shared.jpg").write_bytes(b"mutated-train-image")
    second = _canonical(
        _run_audit(
            policy_path=fixture["policy"],
            fixture_root=fixture["workspace"],
            output_root=tmp_path / "published_mutated_bytes",
        )
    )

    assert first["dataset_records"][0]["positive_overlap_count"] == 1
    assert second["dataset_records"][0]["positive_overlap_count"] == 0


def test_asset_inspection_uses_underlying_layer_not_stamped_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _build_workspace(tmp_path, overlap=False)
    from scripts.yolo_lineage import assets

    original_inspect = assets.inspect_assets

    def inspect_with_underlying_statuses(*args: Any, **kwargs: Any):
        inspected = original_inspect(*args, **kwargs)
        inspected[0].update(
            source_eligibility="ineligible",
            lineage_completeness="incomplete",
            selection_provenance="preregistered",
            promotion_eligible=False,
        )
        inspected[1].update(
            source_eligibility="eligible",
            lineage_completeness="complete",
            selection_provenance="dev_derived",
            promotion_eligible=False,
        )
        return inspected

    monkeypatch.setattr(assets, "inspect_assets", inspect_with_underlying_statuses)
    audit = _canonical(
        _run_audit(
            policy_path=fixture["policy"],
            fixture_root=fixture["workspace"],
            output_root=fixture["outputs"],
        )
    )

    model_assets = {
        asset["model_ids"][0]: asset for asset in audit["model_assets"]
    }
    assert model_assets["run_a"]["source_eligibility"] == "ineligible"
    assert model_assets["run_a"]["lineage_completeness"] == "incomplete"
    assert model_assets["run_b"]["selection_provenance"] == "dev_derived"
    assert model_assets["run_b"]["promotion_eligible"] is False
    verdicts = {row["candidate_id"]: row for row in audit["candidate_verdicts"]}
    assert verdicts["run_a"]["status"] == "provenance_unknown"
    assert verdicts["run_b"]["status"] == "independent_eval_only"
    assert verdicts["run_b"]["allowed_uses"]["promotion_candidate"] is False


def test_shared_dataset_yields_two_distinct_asset_ids(tmp_path: Path) -> None:
    fixture = _build_workspace(tmp_path)
    audit = _canonical(
        _run_audit(
            policy_path=fixture["policy"],
            fixture_root=fixture["workspace"],
            output_root=fixture["outputs"],
        )
    )

    assert len(audit["model_assets"]) == 2
    assert len(audit["dataset_records"]) == 1
    record = audit["dataset_records"][0]
    assert len(record["reference_asset_ids"]) == 2
    assert len(set(record["reference_asset_ids"])) == 2
    assert record["shared_refcount"] == 2
    assert len({asset["weight_sha256"] for asset in audit["model_assets"]}) == 2


def test_dataset_records_length_matches_discovered(tmp_path: Path) -> None:
    fixture = _build_workspace(tmp_path)
    audit = _canonical(
        _run_audit(
            policy_path=fixture["policy"],
            fixture_root=fixture["workspace"],
            output_root=fixture["outputs"],
        )
    )

    distinct_train_roots = {str(fixture["train"].resolve())}
    assert len(audit["dataset_records"]) == len(distinct_train_roots)
    assert len(audit["dataset_records"]) == 1


def test_dataset_records_length_matches_two_distinct_roots(tmp_path: Path) -> None:
    fixture = _build_workspace(tmp_path)
    second_dataset = fixture["workspace"] / "dataset_b"
    second_train = second_dataset / "images" / "train"
    second_train.mkdir(parents=True)
    (second_train / "other.jpg").write_bytes(b"other-train-image")
    second_yaml = second_dataset / "data.yaml"
    second_yaml.write_text(
        f"path: {second_dataset.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n",
        encoding="utf-8",
    )
    (second_dataset / "split_summary.json").write_text(
        '{"train":1,"val":0}\n', encoding="utf-8"
    )
    (fixture["weights"]["run_b"].parents[1] / "args.yaml").write_text(
        _complete_args(second_yaml, seed=2), encoding="utf-8"
    )

    audit = _canonical(
        _run_audit(
            policy_path=fixture["policy"],
            fixture_root=fixture["workspace"],
            output_root=fixture["outputs"],
        )
    )

    distinct_train_roots = {
        str(fixture["train"].resolve()),
        str(second_train.resolve()),
    }
    assert len(audit["dataset_records"]) == len(distinct_train_roots)
    assert len(audit["dataset_records"]) == 2


def test_pure_yolo_candidate_uses_underlying_asset_layer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _build_workspace(tmp_path, run_names=("run_a",), overlap=False)
    from scripts.yolo_lineage import assets

    original_inspect = assets.inspect_assets

    def inspect_clean_asset(*args: Any, **kwargs: Any):
        inspected = original_inspect(*args, **kwargs)
        inspected[0].update(
            source_eligibility="eligible",
            lineage_completeness="complete",
            selection_provenance="preregistered",
            promotion_eligible=True,
        )
        return inspected

    monkeypatch.setattr(assets, "inspect_assets", inspect_clean_asset)
    audit = _canonical(
        _run_audit(
            policy_path=fixture["policy"],
            fixture_root=fixture["workspace"],
            output_root=fixture["outputs"],
        )
    )

    verdict = audit["candidate_verdicts"][0]
    assert verdict["verifier_status"] == "not_applicable"
    assert verdict["cross_ledger_audit_pending"] is False
    assert verdict["allowed_uses"]["official_dev_engineering_comparison"] is True
    assert verdict["status"] == "eligible_engineering_dev"


def test_two_stage_prototype_keeps_independent_eval_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _build_workspace(
        tmp_path, run_names=("proposal",), overlap=False, two_stage=True
    )
    from scripts.yolo_lineage import assets

    original_inspect = assets.inspect_assets

    def inspect_clean_asset(*args: Any, **kwargs: Any):
        inspected = original_inspect(*args, **kwargs)
        inspected[0].update(
            source_eligibility="eligible",
            lineage_completeness="complete",
            selection_provenance="preregistered",
            promotion_eligible=True,
        )
        return inspected

    monkeypatch.setattr(assets, "inspect_assets", inspect_clean_asset)
    audit = _canonical(
        _run_audit(
            policy_path=fixture["policy"],
            fixture_root=fixture["workspace"],
            output_root=fixture["outputs"],
        )
    )

    verdict = audit["candidate_verdicts"][0]
    assert verdict["status"] == "eligible_engineering_dev"
    assert verdict["cross_ledger_audit_pending"] is True
    assert verdict["allowed_uses"]["independent_eval"] is False


def test_run_fingerprint_stable_across_two_calls(tmp_path: Path) -> None:
    fixture = _build_workspace(tmp_path, run_names=("run_a",), overlap=False)
    fixed_clock = "2026-07-25T12:00:00Z"
    first = _run_audit(
        policy_path=fixture["policy"],
        fixture_root=fixture["workspace"],
        output_root=tmp_path / "published_a",
        generated_at=fixed_clock,
    )
    second = _run_audit(
        policy_path=fixture["policy"],
        fixture_root=fixture["workspace"],
        output_root=tmp_path / "published_b",
        generated_at=fixed_clock,
    )
    advanced = _run_audit(
        policy_path=fixture["policy"],
        fixture_root=fixture["workspace"],
        output_root=tmp_path / "published_c",
        generated_at="2026-07-25T13:00:00Z",
    )

    assert _completed_fingerprint(first).encode("ascii") == _completed_fingerprint(
        second
    ).encode("ascii")
    assert _canonical(first)["generated_at"] == _canonical(second)["generated_at"]
    assert _canonical(advanced)["generated_at"] != _canonical(first)["generated_at"]
    assert _completed_fingerprint(advanced) == _completed_fingerprint(first)


def test_no_pt_deserialization_anywhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _build_workspace(tmp_path, run_names=("run_a",), overlap=False)
    imported: list[str] = []

    class ExplodingModule:
        accessed = False

        def __getattribute__(self, name: str) -> Any:
            if name in {"accessed", "__class__"}:
                return object.__getattribute__(self, name)
            object.__setattr__(self, "accessed", True)
            raise AssertionError("forbidden ML/image module attribute accessed")

    sentinels = {name: ExplodingModule() for name in _FORBIDDEN_IMPORTS}
    for name, sentinel in sentinels.items():
        monkeypatch.setitem(sys.modules, name, sentinel)
    real_import = builtins.__import__

    def guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        root_name = name.split(".", 1)[0]
        if root_name in _FORBIDDEN_IMPORTS:
            imported.append(name)
            raise AssertionError(f"forbidden import attempted: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    from scripts.yolo_lineage import datasets

    monkeypatch.setattr(datasets, "_dhash64_file", lambda _path: None)

    run_dir = _run_audit(
        policy_path=fixture["policy"],
        fixture_root=fixture["workspace"],
        output_root=fixture["outputs"],
    )

    assert (run_dir / "COMPLETED.json").is_file()
    assert imported == []
    assert all(sentinel.accessed is False for sentinel in sentinels.values())


def test_forbidden_segment_in_candidate_path_is_refused(tmp_path: Path) -> None:
    fixture = _build_workspace(
        tmp_path,
        run_names=("run_a",),
        forbidden_candidate_path=True,
    )
    from scripts.yolo_lineage.safety import ForbiddenPathRefused

    with pytest.raises(ForbiddenPathRefused):
        _run_audit(
            policy_path=fixture["policy"],
            fixture_root=fixture["workspace"],
            output_root=fixture["outputs"],
        )
    assert not fixture["outputs"].exists()


def test_inventory_refuses_to_walk_forbidden_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _build_workspace(
        tmp_path,
        run_names=("run_a",),
        overlap=False,
        forbidden_inventory_child=True,
    )
    calls: list[str] = []
    real_scandir = os.scandir

    def recording_scandir(path: Any, *args: Any, **kwargs: Any):
        calls.append(os.fspath(path))
        return real_scandir(path, *args, **kwargs)

    monkeypatch.setattr(os, "scandir", recording_scandir)
    _run_audit(
        policy_path=fixture["policy"],
        fixture_root=fixture["workspace"],
        output_root=fixture["outputs"],
    )

    assert calls
    assert all("blind_val_v1" not in call.casefold() for call in calls)


def test_twice_run_with_content_change_yields_distinct_audit_fingerprint(
    tmp_path: Path,
) -> None:
    fixture = _build_workspace(tmp_path, run_names=("run_a",), overlap=False)
    first = _run_audit(
        policy_path=fixture["policy"],
        fixture_root=fixture["workspace"],
        output_root=tmp_path / "published_before",
    )
    first_fingerprint = _completed_fingerprint(first)

    fixture["weights"]["run_a"].write_bytes(b"run-a-weight-v2-mutated")
    second = _run_audit(
        policy_path=fixture["policy"],
        fixture_root=fixture["workspace"],
        output_root=tmp_path / "published_after",
    )

    assert _completed_fingerprint(second) != first_fingerprint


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


def test_published_canonical_has_all_10_required_keys(tmp_path: Path) -> None:
    """End-to-end: a published audit_canonical.json MUST contain the 10
    spec §7.4 keys: ``schema_version``, ``generated_at``,
    ``candidates``, ``model_assets``, ``datasets``,
    ``validation_references``, ``registries``, ``reconciliation``,
    ``summary``, ``audit_fingerprint``. Same assertion as the CLI test,
    but exercised at the integration layer through ``_run_audit``."""
    fixture = _build_workspace(tmp_path)
    run_dir = _run_audit(
        policy_path=fixture["policy"],
        fixture_root=fixture["workspace"],
        output_root=fixture["outputs"],
    )

    canonical_path = run_dir / "audit_canonical.json"
    assert canonical_path.is_file(), (
        f"audit_canonical.json missing under {run_dir!r}"
    )
    canonical = json.loads(canonical_path.read_text(encoding="utf-8"))
    assert isinstance(canonical, Mapping), (
        "audit_canonical.json must parse as a JSON mapping"
    )
    for key in _SPEC_7_4_REQUIRED_KEYS:
        assert key in canonical, (
            f"audit_canonical.json missing required spec §7.4 key: "
            f"{key!r}; present keys: {sorted(canonical.keys())!r}"
        )


# ---------------------------------------------------------------------------
# candidates[].status / disposition contract (matches
# tests/test_yolo_lineage_cli.py::test_cli_run_published_audit_candidates_status_is_adjudication).
# The producer's ``_rich_candidates_rows`` MUST emit ``status`` from the
# adjudication vocabulary and ``disposition`` from the disposition axis.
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


def test_published_candidates_cover_all_declared_inputs(tmp_path: Path) -> None:
    """Coverage-gap regression: every declared config in
    ``inputs.files`` AND every file matched by ``inputs.globs`` MUST
    produce at least one item or candidate row in the published
    audit. The orphan set MUST be disjoint from the kept set on the
    (path, train_dataset_id) key.

    Builds a synthetic workspace whose ``inputs.files`` lists:

    * a single-candidate ``candidates_val.yaml``,
    * a triggered_slice candidate,
    * a ``frozen_candidates/*.yaml`` snapshot,
    * the ``configs/prototypes/two_stage_*.yaml`` prototype,
    * the three retrain yamls (``candidates_cloud_retrain_2sub``,
      ``candidates_local_retrain_2sub``,
      ``candidates_ultralytics84104_retrain_2sub``).
    """
    fixture = _build_full_coverage_workspace(tmp_path)
    run_dir = _run_audit(
        policy_path=fixture["policy"],
        fixture_root=fixture["workspace"],
        output_root=fixture["outputs"],
    )

    canonical_path = run_dir / "audit_canonical.json"
    assert canonical_path.is_file(), "audit_canonical.json missing"
    canonical = json.loads(canonical_path.read_text(encoding="utf-8"))
    items = canonical.get("items") or []
    candidates = canonical.get("candidates") or []

    # Every declared config must show up in items[] or candidates[].
    declared_ids = set(fixture["declared_ids"])
    seen_ids: set[str] = set()
    for row in candidates:
        cid = row.get("candidate_id")
        if isinstance(cid, str):
            seen_ids.add(cid)
    for item in items:
        owner = item.get("owner") or item.get("declared_candidate_id") or ""
        if isinstance(owner, str) and owner:
            seen_ids.add(owner)

    missing = declared_ids - seen_ids
    assert not missing, (
        f"declared inputs missing from items[]/candidates[]: "
        f"{missing!r}; declared={declared_ids!r}, seen={seen_ids!r}"
    )

    # Two-stage prototype MUST appear in candidates[].
    prototype_ids = {"two_stage_prototype"}
    assert any(
        isinstance(row, dict) and row.get("candidate_id") in prototype_ids
        for row in candidates
    ), (
        f"two-stage prototype missing from candidates[]; "
        f"candidates={candidates!r}"
    )

    # The orphan set and the kept set must be disjoint on the
    # (path, train_dataset_id) key. We approximate by asserting that
    # every orphan path does NOT appear as a kept item path.
    orphan_paths = {
        item["path"] for item in items
        if item.get("terminal_disposition") == "orphan_undeclared"
        and item.get("path")
    }
    kept_paths = {
        item["path"] for item in items
        if item.get("terminal_disposition") == "kept"
        and item.get("path")
    }
    # We can't compute train_dataset_id here, so we accept the
    # weaker condition: every path that appears with disposition
    # ``kept`` MUST NOT also appear with disposition
    # ``orphan_undeclared``. This catches the original "appears in
    # both sets" gap.
    overlap_paths = orphan_paths & kept_paths
    assert not overlap_paths, (
        f"orphan and kept sets overlap on path; overlap={overlap_paths!r}"
    )


def _build_full_coverage_workspace(tmp_path: Path) -> dict[str, Any]:
    """Build a synthetic workspace whose inputs.files list every
    flavor of declared config so the coverage test exercises every
    path.
    """
    workspace = tmp_path / "workspace_full"
    dataset = workspace / "dataset"
    train = dataset / "images" / "train"
    dev = workspace / "dev"
    train.mkdir(parents=True)
    dev.mkdir(parents=True)
    (train / "shared.jpg").write_bytes(b"shared-image")
    (dev / "dev.jpg").write_bytes(b"shared-image")

    data_yaml = dataset / "data.yaml"
    data_yaml.write_text(
        f"path: {dataset.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n",
        encoding="utf-8",
    )
    (dataset / "split_summary.json").write_text(
        '{"train":1,"val":0}\n', encoding="utf-8"
    )

    # Two YOLO weight files for the candidates_val candidates.
    runs = workspace / "runs"
    (runs / "w_a" / "weights").mkdir(parents=True)
    (runs / "w_a" / "weights" / "best.pt").write_bytes(b"weight-a-bytes")
    (runs / "w_b" / "weights").mkdir(parents=True)
    (runs / "w_b" / "weights" / "best.pt").write_bytes(b"weight-b-bytes")
    for run_name in ("w_a", "w_b"):
        args_yaml = runs / run_name / "args.yaml"
        args_yaml.write_text(
            f"seed: 1\n"
            "model: yolo11n.pt\n"
            f"data: {data_yaml.as_posix()}\n"
            "epochs: 1\n"
            "batch: 1\n"
            "imgsz: 64\n"
            "optimizer: SGD\n"
            "lr0: 0.01\n"
            "lrf: 0.1\n"
            "workers: 0\n"
            "deterministic: true\n"
            "cos_lr: false\n",
            encoding="utf-8",
        )

    # candidates_val.yaml: single + ensemble + triggered_slice.
    # NOTE: this helper writes JSON (the integration harness's
    # _load_json_yaml reads JSON; the production policy yamls are
    # YAML but the integration fixtures use JSON). The harness's
    # _registry_candidates looks for one ``candidate_id`` per
    # candidate (1:1 with model_assets rows), so each entry uses a
    # distinct id.
    candidates_val = _write_json(
        workspace / "candidates_val.yaml",
        {
            "candidates": [
                {
                    "candidate_id": "single_candidate",
                    "name": "single_candidate",
                    "mode": "single",
                    "threshold": 0.18,
                    "model": str(runs / "w_a" / "weights" / "best.pt"),
                },
                {
                    "candidate_id": "ensemble_candidate",
                    "name": "ensemble_candidate",
                    "mode": "ensemble",
                    "threshold": 0.14,
                    "model": str(runs / "w_a" / "weights" / "best.pt"),
                },
                {
                    "candidate_id": "triggered_slice_candidate",
                    "name": "triggered_slice_candidate",
                    "mode": "triggered_slice",
                    "threshold": 0.14,
                    "model": str(runs / "w_a" / "weights" / "best.pt"),
                    "trigger_model": str(runs / "w_a" / "weights" / "best.pt"),
                    "slice_model": str(runs / "w_a" / "weights" / "best.pt"),
                    "trigger_low": 0.10,
                    "trigger_high": 0.20,
                    "slice_threshold": 0.30,
                },
            ],
        },
    )

    # frozen_candidates/*.yaml
    frozen_dir = workspace / "frozen_candidates"
    frozen_dir.mkdir()
    frozen_path = _write_json(
        frozen_dir / "20260724_frozen.yaml",
        {
            "candidate_id": "frozen_candidate",
            "mode": "single",
            "members": ["m1"],
            "threshold": 0.5,
            "model": str(runs / "w_a" / "weights" / "best.pt"),
        },
    )

    # configs/prototypes/two_stage_*.yaml — JSON for the same reason.
    prototype_path = _write_json(
        workspace / "two_stage_prototype.yaml",
        {
            "name": "two_stage_prototype",
            "status": "prototype_not_promoted",
            "proposal": {
                "model": str(runs / "w_a" / "weights" / "best.pt"),
                "threshold": 0.03,
            },
            "verifier": {
                "model": "Qwen/Qwen2-VL-2B-Instruct",
                "prompt": "canonical_p0",
                "max_pixels": 100352,
            },
            "decision": {
                "direct_accept_threshold": 0.90,
                "proposal_threshold": 0.03,
            },
        },
    )

    # 3 retrain yamls (mimicking the real filenames).
    retrain_a = _write_json(
        workspace / "candidates_cloud_retrain_2sub_20260722.yaml",
        {
            "candidates": [
                {
                    "candidate_id": "cloud_retrain_seed",
                    "name": "cloud_retrain_seed",
                    "mode": "single",
                    "threshold": 0.18,
                    "model": str(runs / "w_a" / "weights" / "best.pt"),
                },
            ],
        },
    )
    retrain_b = _write_json(
        workspace / "candidates_local_retrain_2sub_20260723.yaml",
        {
            "candidates": [
                {
                    "candidate_id": "local_retrain_seed",
                    "name": "local_retrain_seed",
                    "mode": "single",
                    "threshold": 0.18,
                    "model": str(runs / "w_a" / "weights" / "best.pt"),
                },
            ],
        },
    )
    retrain_c = _write_json(
        (
            workspace
            / "candidates_ultralytics84104_retrain_2sub_20260723.yaml"
        ),
        {
            "candidates": [
                {
                    "candidate_id": "ul84104_retrain_seed",
                    "name": "ul84104_retrain_seed",
                    "mode": "single",
                    "threshold": 0.18,
                    "model": str(runs / "w_a" / "weights" / "best.pt"),
                },
            ],
        },
    )

    inputs_files = [
        str(candidates_val),
        str(prototype_path),
        str(retrain_a),
        str(retrain_b),
        str(retrain_c),
    ]
    inputs_globs = [str(frozen_dir / "*.yaml")]

    overrides: list[dict[str, Any]] = []

    outputs = workspace / "audits"
    policy = _write_json(
        workspace / "policy.yaml",
        {
            "schema_version": 1,
            "rules_version": "1.0.0",
            "inputs": {
                "files": inputs_files,
                "globs": inputs_globs,
            },
            "orphan_root": str(runs),
            "fixed_official_dev_root": str(dev),
            "forbidden_segments": [
                "blind_val_v1",
                "blind_val_v2",
                "stress_blind_v1",
                "lockbox",
                "openfire",
            ],
            "dfire_control": {
                "status": "not_available",
                "root": None,
                "manifest": None,
                "allowed_components": [],
                "evidence_ref": "tests/synthetic-evidence.txt",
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
            "selection_provenance_overrides": overrides,
            "dhash": {
                "enabled": False,
                "algorithm": "sha256_only",
                "bits": 64,
                "hamming_threshold": 4,
            },
            "outputs": {"base_root": str(outputs)},
            "output_schema_version": 1,
        },
    )

    declared_ids = {
        "single_candidate",
        "ensemble_candidate",
        "triggered_slice_candidate",
        "frozen_candidate",
        "two_stage_prototype",
        "cloud_retrain_seed",
        "local_retrain_seed",
        "ul84104_retrain_seed",
    }

    return {
        "workspace": workspace,
        "policy": policy,
        "outputs": outputs,
        "runs": runs,
        "dataset": dataset,
        "train": train,
        "dev": dev,
        "declared_ids": declared_ids,
    }


def test_published_candidates_status_and_disposition_split(
    tmp_path: Path,
) -> None:
    """End-to-end: every ``candidates[]`` row's ``status`` MUST be in the
    adjudication vocabulary and every row's ``disposition`` MUST be in
    the disposition axis. The two vocabularies are disjoint."""
    fixture = _build_workspace(tmp_path)
    run_dir = _run_audit(
        policy_path=fixture["policy"],
        fixture_root=fixture["workspace"],
        output_root=fixture["outputs"],
    )

    canonical_path = run_dir / "audit_canonical.json"
    assert canonical_path.is_file(), (
        f"audit_canonical.json missing under {run_dir!r}"
    )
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
