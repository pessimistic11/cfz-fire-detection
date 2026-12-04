"""Contract tests for read-only YOLO asset inspection."""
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


def _reference(path: Path, *, owner: str = "model", origin: str = "model") -> dict[str, Any]:
    return {
        "path": str(path),
        "owners": [owner],
        "channels": ["candidate"],
        "field_origins": [origin],
        "terminal_disposition": "kept",
    }


def _inspect_one(weight: Path, *, project_root: Path) -> dict[str, Any]:
    from scripts.yolo_lineage.assets import inspect_assets

    facts = inspect_assets(
        {"asset_references": [_reference(weight)]},
        project_root=project_root,
    )
    assert len(facts) == 1
    return facts[0]


def test_args_seed_overrides_directory_name(tmp_path: Path) -> None:
    run = tmp_path / "seed20260626"
    weight = run / "weights" / "best.pt"
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b"fake-weight")
    (run / "args.yaml").write_text("seed: 0\n", encoding="utf-8")

    fact = _inspect_one(weight, project_root=tmp_path)

    assert fact["training_params"]["seed"] == {
        "value": 0,
        "parse_status": "present",
    }


def test_pt_only_stream_hashed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.yolo_lineage import assets

    payload = b"not-a-real-checkpoint"
    weight = tmp_path / "run" / "weights" / "best.pt"
    weight.parent.mkdir(parents=True)
    weight.write_bytes(payload)

    class ExplodingTorch:
        accessed = False

        def __getattribute__(self, name: str) -> Any:
            if name in {"accessed", "__class__"}:
                return object.__getattribute__(self, name)
            object.__setattr__(self, "accessed", True)
            raise AssertionError("checkpoint deserialization attempted")

    sentinel = ExplodingTorch()
    monkeypatch.setitem(sys.modules, "torch", sentinel)
    real_import = __import__
    imported: list[str] = []

    def guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "torch" or name.startswith("torch."):
            imported.append(name)
            raise AssertionError("torch must never be imported")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", guarded_import)

    fact = assets.inspect_assets(
        {"asset_references": [_reference(weight)]},
        project_root=tmp_path,
    )[0]

    assert fact["weight_sha256"] == hashlib.sha256(payload).hexdigest()
    assert imported == []
    assert sentinel.accessed is False
    assert sys.modules["torch"] is sentinel


def test_expected_sha_join_is_matched_mismatch_unregistered_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts.yolo_lineage import assets

    matched = tmp_path / "matched" / "weights" / "best.pt"
    mismatch = tmp_path / "mismatch" / "weights" / "best.pt"
    unregistered = tmp_path / "unregistered" / "weights" / "best.pt"
    missing = tmp_path / "missing" / "weights" / "best.pt"
    for path, body in ((matched, b"same"), (mismatch, b"current"), (unregistered, b"free")):
        path.parent.mkdir(parents=True)
        path.write_bytes(body)

    matched_sha = hashlib.sha256(b"same").hexdigest()
    registered_mismatch_sha = hashlib.sha256(b"expected").hexdigest()
    monkeypatch.setattr(assets, "EXPECTED_SHA", {
        str(matched): matched_sha,
        str(mismatch): registered_mismatch_sha,
        str(missing): "f" * 64,
    })

    facts = assets.inspect_assets(
        {
            "asset_references": [
                _reference(matched, owner="matched"),
                _reference(mismatch, owner="mismatch"),
                _reference(unregistered, owner="unregistered"),
                _reference(missing, owner="missing"),
            ]
        },
        project_root=tmp_path,
    )
    by_owner = {fact["model_ids"][0]: fact for fact in facts}

    assert by_owner["matched"]["registered_sha_match"] == "matched"
    assert by_owner["matched"]["registered_sha256"] == matched_sha
    assert by_owner["mismatch"]["registered_sha_match"] == "mismatch"
    assert by_owner["mismatch"]["registered_sha256"] == registered_mismatch_sha
    assert by_owner["unregistered"]["registered_sha_match"] == "unregistered"
    assert by_owner["unregistered"]["registered_sha256"] is None
    assert by_owner["missing"]["registered_sha_match"] == "missing"
    assert by_owner["missing"]["registered_sha256"] is None
    assert by_owner["missing"]["weight_sha256"] is None


def test_static_forbidden_imports() -> None:
    source = (_ROOT / "scripts" / "yolo_lineage" / "assets.py").read_text(
        encoding="utf-8"
    )
    for forbidden in (
        "import torch",
        "import ultralytics",
        "import transformers",
        "import safetensors",
    ):
        assert forbidden not in source


def test_typed_training_params_present_missing_invalid(tmp_path: Path) -> None:
    run = tmp_path / "typed"
    weight = run / "weights" / "best.pt"
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b"typed")
    (run / "args.yaml").write_text(
        "seed: 0\n"
        "model: yolo11n.pt\n"
        "epochs: true\n"
        "batch: null\n"
        "imgsz: '640'\n"
        "optimizer: 7\n"
        "lr0: 0.01\n"
        "lrf: nope\n"
        "workers: 2\n"
        "deterministic: false\n"
        "cos_lr: 'false'\n",
        encoding="utf-8",
    )

    params = _inspect_one(weight, project_root=tmp_path)["training_params"]

    assert params["seed"] == {"value": 0, "parse_status": "present"}
    assert params["model"] == {"value": "yolo11n.pt", "parse_status": "present"}
    assert params["data"] == {"value": None, "parse_status": "missing"}
    assert params["epochs"] == {"value": True, "parse_status": "invalid"}
    assert params["batch"] == {"value": None, "parse_status": "invalid"}
    assert params["optimizer"] == {"value": 7, "parse_status": "invalid"}
    assert params["lr0"] == {"value": 0.01, "parse_status": "present"}
    assert params["lrf"] == {"value": "nope", "parse_status": "invalid"}
    assert params["workers"] == {"value": 2, "parse_status": "present"}
    assert params["deterministic"] == {"value": False, "parse_status": "present"}
    # ``imgsz: '640'`` and ``cos_lr: 'false'`` are canonical YAML string forms
    # of a known numeric / bool field; they coerce to ``present`` while
    # preserving the original text (see the coercion contract below).
    assert params["imgsz"]["value"] == 640
    assert params["imgsz"]["parse_status"] == "present"
    assert params["imgsz"]["original_text"] == "640"
    assert params["cos_lr"]["value"] is False
    assert params["cos_lr"]["parse_status"] == "present"
    assert params["cos_lr"]["original_text"] == "false"


def test_declared_non_best_pt_weight_is_still_inspected(tmp_path: Path) -> None:
    from scripts.yolo_lineage.assets import inspect_assets
    from scripts.yolo_lineage.discovery import discover

    run = tmp_path / "runs" / "declared"
    last = run / "weights" / "last.pt"
    best = tmp_path / "runs" / "orphan" / "weights" / "best.pt"
    last.parent.mkdir(parents=True)
    best.parent.mkdir(parents=True)
    last.write_bytes(b"declared-last")
    best.write_bytes(b"orphan-best")
    (run / "args.yaml").write_text("seed: 3\n", encoding="utf-8")

    fleet = tmp_path / "MODEL_FLEET.yaml"
    fleet.write_text(
        json.dumps({
            "models": [{
                "model_id": "declared_last",
                "framework": "ultralytics_yolo",
                "artifact": {
                    "weights_path": str(last),
                    "training_args": str(run / "args.yaml"),
                },
            }]
        }),
        encoding="utf-8",
    )
    policy = {
        "inputs": {"files": [str(fleet)], "globs": []},
        "orphan_root": str(tmp_path / "runs"),
        "fixed_official_dev_root": str(tmp_path / "dev"),
        "forbidden_segments": [],
    }

    found = discover(policy)
    orphan_paths = {
        item["path"] for item in found["items"]
        if item["source_channel"] == "orphan_scan"
    }
    facts = inspect_assets(found, project_root=tmp_path)
    by_path = {fact["resolved_path"]: fact for fact in facts}

    assert str(last.resolve()).replace("\\", "/") in by_path
    assert by_path[str(last.resolve()).replace("\\", "/")]["weight_sha256"] == hashlib.sha256(
        b"declared-last"
    ).hexdigest()
    assert str(last) not in orphan_paths
    assert orphan_paths == {str(best)}


def test_data_yaml_and_split_summary_facts(tmp_path: Path) -> None:
    present_run = tmp_path / "present"
    present_weight = present_run / "weights" / "best.pt"
    present_weight.parent.mkdir(parents=True)
    present_weight.write_bytes(b"present")
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    data_yaml = dataset / "data.yaml"
    split_summary = dataset / "split_summary.json"
    data_yaml.write_bytes(b"path: .\ntrain: images/train\n")
    split_summary.write_bytes(b'{"train": 10, "val": 2}\n')
    (present_run / "args.yaml").write_text(
        f"data: {data_yaml.as_posix()}\n", encoding="utf-8"
    )

    missing_run = tmp_path / "missing_data"
    missing_weight = missing_run / "weights" / "best.pt"
    missing_weight.parent.mkdir(parents=True)
    missing_weight.write_bytes(b"missing-data")
    missing_data = tmp_path / "absent" / "data.yaml"
    (missing_run / "args.yaml").write_text(
        f"data: {missing_data.as_posix()}\n", encoding="utf-8"
    )

    from scripts.yolo_lineage.assets import inspect_assets

    facts = inspect_assets(
        {
            "asset_references": [
                _reference(present_weight, owner="present"),
                _reference(missing_weight, owner="missing"),
            ]
        },
        project_root=tmp_path,
    )
    by_owner = {fact["model_ids"][0]: fact for fact in facts}

    present = by_owner["present"]
    assert present["data_yaml_sha256"] == hashlib.sha256(data_yaml.read_bytes()).hexdigest()
    assert present["data_yaml_parse_status"] == "present"
    assert present["split_summary_sha256"] == hashlib.sha256(
        split_summary.read_bytes()
    ).hexdigest()
    assert present["split_summary_parse_status"] == "present"

    missing = by_owner["missing"]
    assert missing["data_yaml_sha256"] is None
    assert missing["data_yaml_parse_status"] == "missing"
    assert missing["split_summary_sha256"] is None
    assert missing["split_summary_parse_status"] == "missing"


def test_results_csv_sha_recorded_when_present_and_missing(tmp_path: Path) -> None:
    from scripts.yolo_lineage.assets import inspect_assets

    present_run = tmp_path / "with_results"
    present_weight = present_run / "weights" / "best.pt"
    present_weight.parent.mkdir(parents=True)
    present_weight.write_bytes(b"present-weight")
    results_csv = present_run / "results.csv"
    results_csv.write_bytes(b"epoch,metrics/precision\n0,0.5\n")
    (present_run / "args.yaml").write_text("seed: 0\n", encoding="utf-8")

    missing_run = tmp_path / "no_results"
    missing_weight = missing_run / "weights" / "best.pt"
    missing_weight.parent.mkdir(parents=True)
    missing_weight.write_bytes(b"missing-weight")
    (missing_run / "args.yaml").write_text("seed: 1\n", encoding="utf-8")

    facts = inspect_assets(
        {
            "asset_references": [
                _reference(present_weight, owner="present"),
                _reference(missing_weight, owner="missing"),
            ]
        },
        project_root=tmp_path,
    )
    by_owner = {fact["model_ids"][0]: fact for fact in facts}

    present = by_owner["present"]
    assert present["results_path"] is not None
    assert present["results_sha256"] == hashlib.sha256(
        results_csv.read_bytes()
    ).hexdigest()
    assert present["results_parse_status"] == "present"

    missing = by_owner["missing"]
    assert missing["results_path"] is not None
    assert missing["results_sha256"] is None
    assert missing["results_parse_status"] == "missing"


def test_typed_params_accept_canonical_yaml_strings(tmp_path: Path) -> None:
    run = tmp_path / "canonical"
    weight = run / "weights" / "best.pt"
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b"canonical")
    (run / "args.yaml").write_text(
        "lr0: 1e-3\n"
        "lrf: 1.0e-5\n"
        'workers: "2"\n'
        'cos_lr: "true"\n'
        'deterministic: "false"\n',
        encoding="utf-8",
    )

    params = _inspect_one(weight, project_root=tmp_path)["training_params"]

    assert params["lr0"]["parse_status"] == "present"
    assert params["lr0"]["value"] == pytest.approx(1e-3)
    assert params["lrf"]["parse_status"] == "present"
    assert params["lrf"]["value"] == pytest.approx(1.0e-5)
    assert params["workers"]["parse_status"] == "present"
    assert params["workers"]["value"] == 2
    assert params["cos_lr"]["parse_status"] == "present"
    assert params["cos_lr"]["value"] is True
    assert params["deterministic"]["parse_status"] == "present"
    assert params["deterministic"]["value"] is False


def test_data_yaml_path_sandbox_rejects_parent_traversal(tmp_path: Path) -> None:
    from scripts.yolo_lineage import assets
    from scripts.yolo_lineage.assets import inspect_assets

    dataset_root = tmp_path / "datasets"
    (dataset_root / "fire_yolo").mkdir(parents=True)
    good_data = dataset_root / "fire_yolo" / "data.yaml"
    good_data.write_bytes(b"path: .\ntrain: images/train\n")

    # An outside file that MUST NOT be opened by the traversal path.
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "data.yaml").write_bytes(b"path: .\ntrain: images/train\n")

    orphan_root = dataset_root / "runs"
    orphan_root.mkdir()

    def _policy() -> dict[str, Any]:
        return {"orphan_root": str(orphan_root)}

    # --- traversal rejected before any hash ---
    evil_run = tmp_path / "evil"
    evil_weight = evil_run / "weights" / "best.pt"
    evil_weight.parent.mkdir(parents=True)
    evil_weight.write_bytes(b"evil")
    (evil_run / "args.yaml").write_text(
        "data: ../outside/data.yaml\n", encoding="utf-8"
    )

    evil_fact = inspect_assets(
        {"asset_references": [_reference(evil_weight, owner="evil")]},
        project_root=tmp_path,
        policy=_policy(),
    )[0]

    assert evil_fact["data_yaml_parse_status"] == "outside_allowed_root"
    assert evil_fact["data_yaml_sha256"] is None
    err = evil_fact["data_yaml_error"]
    assert isinstance(err, str) and err
    assert ("AssetReference" in err) or ("AssetInspectionError" in err)

    # --- normal relative path resolved against args_path.parent, accepted ---
    good_run = dataset_root / "fire_yolo"
    good_weight = good_run / "weights" / "best.pt"
    good_weight.parent.mkdir(parents=True)
    good_weight.write_bytes(b"good")
    (good_run / "args.yaml").write_text(
        "data: data.yaml\n", encoding="utf-8"
    )

    good_fact = inspect_assets(
        {"asset_references": [_reference(good_weight, owner="good")]},
        project_root=tmp_path,
        policy=_policy(),
    )[0]

    assert good_fact["data_yaml_parse_status"] == "present"
    assert good_fact["data_yaml_sha256"] == hashlib.sha256(
        good_data.read_bytes()
    ).hexdigest()


def test_data_yaml_path_must_resolve_inside_declared_dataset_root(
    tmp_path: Path,
) -> None:
    from scripts.yolo_lineage.assets import inspect_assets

    dataset_root = tmp_path / "datasets"
    (dataset_root / "fire_yolo").mkdir(parents=True)
    orphan_root = dataset_root / "runs"
    orphan_root.mkdir()

    # ``data`` points at an absolute path outside every configured dataset
    # root; the fact must be flagged and no file opened.
    unrelated = tmp_path / "elsewhere"
    unrelated.mkdir()
    outside_data = unrelated / "data.yaml"
    outside_data.write_bytes(b"path: .\ntrain: images/train\n")

    run = tmp_path / "run"
    weight = run / "weights" / "best.pt"
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b"w")
    (run / "args.yaml").write_text(
        f"data: {outside_data.as_posix()}\n", encoding="utf-8"
    )

    fact = inspect_assets(
        {"asset_references": [_reference(weight, owner="ext")]},
        project_root=tmp_path,
        policy={"orphan_root": str(orphan_root)},
    )[0]

    assert fact["data_yaml_parse_status"] == "outside_allowed_root"
    assert fact["data_yaml_sha256"] is None
    assert fact["split_summary_sha256"] is None
