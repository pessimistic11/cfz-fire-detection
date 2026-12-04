"""Audit model, candidate, validation, and frozen-candidate artifacts.

This is the project control-plane preflight. It does not load model weights;
it verifies that every declared path exists and can optionally hash artifact
files for recovery and provenance records.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import yaml


def read_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return data


def candidate_artifacts(candidate: dict[str, Any]) -> Iterable[tuple[str, str]]:
    name = str(candidate.get("name") or candidate.get("candidate") or "unnamed")
    mode = candidate.get("mode")
    if mode == "single" and candidate.get("model"):
        yield f"candidate:{name}:model", str(candidate["model"])
    for model in candidate.get("models") or []:
        if model.get("path"):
            yield f"candidate:{name}:model:{model.get('name', 'unnamed')}", str(model["path"])
    if mode == "triggered_slice":
        for field in ("trigger_model", "slice_model"):
            if candidate.get(field):
                yield f"candidate:{name}:{field}", str(candidate[field])
    if mode == "qwen2_vl" and candidate.get("predictions_path"):
        yield f"candidate:{name}:predictions", str(candidate["predictions_path"])


def fleet_artifacts(fleet: dict[str, Any]) -> Iterable[tuple[str, str, bool]]:
    for model in fleet.get("models") or []:
        model_id = str(model.get("id") or "unnamed")
        if model.get("artifact"):
            yield f"fleet:{model_id}:artifact", str(model["artifact"]), True
        for field in ("training_args", "training_summary", "evaluation_summary", "evidence"):
            if model.get(field):
                yield f"fleet:{model_id}:{field}", str(model[field]), False


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def audit_project(
    candidates_path: Path,
    fleet_path: Path,
    validation_path: Path,
    frozen_dir: Path,
    include_hashes: bool = False,
) -> dict[str, Any]:
    candidates_cfg = read_yaml(candidates_path)
    fleet_cfg = read_yaml(fleet_path)
    validation_cfg = read_yaml(validation_path)

    refs: dict[str, dict[str, Any]] = {}
    owners: defaultdict[str, list[str]] = defaultdict(list)

    def add_ref(owner: str, raw_path: str, required: bool, kind: str) -> None:
        normalized = str(Path(raw_path))
        owners[normalized].append(owner)
        current = refs.setdefault(normalized, {"path": raw_path, "required": False, "kinds": set()})
        current["required"] = bool(current["required"] or required)
        current["kinds"].add(kind)

    for candidate in candidates_cfg.get("candidates") or []:
        for owner, path in candidate_artifacts(candidate):
            add_ref(owner, path, True, "candidate_artifact")

    for owner, path, required in fleet_artifacts(fleet_cfg):
        add_ref(owner, path, required, "fleet_artifact" if required else "fleet_metadata")

    frozen_files = sorted(frozen_dir.glob("*.yaml")) if frozen_dir.exists() else []
    frozen_parse_errors = []
    for frozen_path in frozen_files:
        try:
            frozen = read_yaml(frozen_path)
            for owner, path in candidate_artifacts(frozen):
                add_ref(f"frozen:{frozen_path.name}:{owner}", path, True, "frozen_artifact")
        except Exception as exc:
            frozen_parse_errors.append({"path": str(frozen_path), "error": str(exc)})

    validation_pools = []
    for pool_name, pool in validation_cfg.items():
        if not isinstance(pool, dict):
            continue
        status = str(pool.get("status", "unknown"))
        pool_record = {"name": pool_name, "status": status, "paths": []}
        for field in ("images", "labels", "manifest"):
            raw_path = pool.get(field)
            if not raw_path:
                continue
            path = Path(str(raw_path))
            exists = path.exists()
            pool_record["paths"].append({"field": field, "path": str(raw_path), "exists": exists})
        for map_field in ("images_by_split", "labels_by_split", "manifests_by_split"):
            mapping = pool.get(map_field) or {}
            if not isinstance(mapping, dict):
                continue
            for split_name, raw_path in mapping.items():
                path = Path(str(raw_path))
                pool_record["paths"].append({
                    "field": f"{map_field}.{split_name}",
                    "path": str(raw_path),
                    "exists": path.exists(),
                })
        validation_pools.append(pool_record)

    artifacts = []
    errors = []
    warnings = []
    for normalized, item in sorted(refs.items()):
        path = Path(item["path"])
        exists = path.exists()
        record: dict[str, Any] = {
            "path": item["path"],
            "exists": exists,
            "required": item["required"],
            "kinds": sorted(item["kinds"]),
            "owners": sorted(owners[normalized]),
        }
        if exists:
            record["type"] = "directory" if path.is_dir() else "file"
            if path.is_file():
                record["bytes"] = path.stat().st_size
                if include_hashes and "fleet_artifact" in item["kinds"]:
                    record["sha256"] = sha256_file(path)
        else:
            problem = {"path": item["path"], "owners": sorted(owners[normalized])}
            (errors if item["required"] else warnings).append(problem)
        artifacts.append(record)

    for pool in validation_pools:
        missing = [entry for entry in pool["paths"] if not entry["exists"]]
        if missing and pool["status"] == "active":
            errors.append({"validation_pool": pool["name"], "missing": missing})
        elif missing:
            warnings.append({"validation_pool": pool["name"], "missing": missing})
        if pool["status"] == "empty_scaffold":
            warnings.append({"validation_pool": pool["name"], "warning": "empty_scaffold"})

    errors.extend(frozen_parse_errors)
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "inputs": {
            "candidates": str(candidates_path),
            "fleet": str(fleet_path),
            "validation": str(validation_path),
            "frozen_dir": str(frozen_dir),
        },
        "summary": {
            "fleet_models": len(fleet_cfg.get("models") or []),
            "live_candidates": len(candidates_cfg.get("candidates") or []),
            "frozen_candidates": len(frozen_files),
            "unique_artifacts": len(artifacts),
            "errors": len(errors),
            "warnings": len(warnings),
        },
        "artifacts": artifacts,
        "validation_pools": validation_pools,
        "errors": errors,
        "warnings": warnings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=Path("configs/candidates_val.yaml"))
    parser.add_argument("--fleet", type=Path, default=Path("configs/MODEL_FLEET.yaml"))
    parser.add_argument("--validation", type=Path, default=Path("configs/validation_sets.yaml"))
    parser.add_argument("--frozen-dir", type=Path, default=Path("configs/frozen_candidates"))
    parser.add_argument("--hash", action="store_true", dest="include_hashes")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = audit_project(
        args.candidates,
        args.fleet,
        args.validation,
        args.frozen_dir,
        include_hashes=args.include_hashes,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    if report["errors"]:
        print("Required artifact errors:")
        for error in report["errors"]:
            print(f"- {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
