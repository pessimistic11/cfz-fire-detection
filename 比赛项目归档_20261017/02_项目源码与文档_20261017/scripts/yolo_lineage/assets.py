"""Read-only YOLO weight and training-metadata facts.

Checkpoint files are only stream-hashed.  This module never deserializes a
``.pt`` file and intentionally depends only on the standard library, PyYAML,
and the read-only ``EXPECTED_SHA`` registry.
"""
from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from scripts.yolo_repro_db import EXPECTED_SHA


class AssetInspectionError(ValueError):
    """Raised (or recorded as a sentinel) when an asset reference cannot be
    inspected safely — e.g. a declared ``data`` path that resolves outside
    every allowed dataset root. The audit never opens the offending file; the
    message carries the class name and a ``kind`` token, never the full path.
    """



_TRAINING_PARAM_TYPES: dict[str, tuple[type, ...]] = {
    "seed": (int,),
    "model": (str,),
    "data": (str,),
    "epochs": (int,),
    "batch": (int,),
    "imgsz": (int,),
    "optimizer": (str,),
    "lr0": (int, float),
    "lrf": (int, float),
    "workers": (int,),
    "deterministic": (bool,),
    "cos_lr": (bool,),
}
_WEIGHT_ORIGINS = frozenset({
    "model",
    "models[].path",
    "trigger_model",
    "slice_model",
    "artifact.weights_path",
    "stage_one.proposal.model",
    "stage_one.proposal.weights",
    "best.pt",
})

# Canonical YAML bool spellings accepted when the field expects a bool but
# PyYAML delivered a quoted string (e.g. ``cos_lr: "true"``).
_BOOL_STRINGS: dict[str, bool] = {"true": True, "false": False}

# Known numeric / bool fields whose canonical string forms are coerced.  The
# spec (§7.2) emits only the twelve fields in ``_TRAINING_PARAM_TYPES``; the
# extra names ``close_mosaic``/``patience`` are listed here for parity with the
# ultralytics arg schema even though they are not emitted in v1.
_COERCIBLE_FIELDS = frozenset({
    "lr0", "lrf", "epochs", "batch", "imgsz", "workers",
    "deterministic", "cos_lr", "close_mosaic", "patience",
})


def _coerce_yaml_scalar(
    value: Any, expected_types: tuple[type, ...]
) -> tuple[Any, bool]:
    """Coerce a canonical YAML *string* form into the expected numeric / bool
    type.

    Returns ``(coerced_value, changed)``. ``changed`` is ``True`` only when a
    string was successfully converted to a different type (so the caller can
    preserve the original text). Non-string values, and strings that do not
    parse to the expected type, return ``(value, False)``.
    """
    if not isinstance(value, str):
        return value, False
    text = value.strip()
    if bool in expected_types:
        lowered = text.lower()
        if lowered in _BOOL_STRINGS:
            return _BOOL_STRINGS[lowered], True
        return value, False
    if int in expected_types:
        try:
            return int(text), True
        except (TypeError, ValueError):
            pass
    if float in expected_types:
        try:
            return float(text), True
        except (TypeError, ValueError):
            pass
    return value, False



def _stream_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _display(path: Path) -> str:
    return str(path).replace("\\", "/")


def _resolve_declared_path(raw: str, project_root: Path) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = project_root / path
    return path


def _is_same_path(left: Path, right: Path) -> bool:
    try:
        return os.path.samefile(left, right)
    except OSError:
        try:
            return left.resolve(strict=False) == right.resolve(strict=False)
        except OSError:
            return os.path.abspath(left) == os.path.abspath(right)


def _expected_registry(project_root: Path) -> list[tuple[Path, str]]:
    return [
        (_resolve_declared_path(str(raw), project_root), sha)
        for raw, sha in EXPECTED_SHA.items()
        if isinstance(raw, str) and isinstance(sha, str)
    ]


def _registered_sha(path: Path, registry: Sequence[tuple[Path, str]]) -> str | None:
    for registered_path, sha in registry:
        if _is_same_path(path, registered_path):
            return sha
    return None


def _typed_params(args: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    facts: dict[str, dict[str, Any]] = {}
    for name, expected_types in _TRAINING_PARAM_TYPES.items():
        if args is None or name not in args:
            facts[name] = {"value": None, "parse_status": "missing"}
            continue
        value = args[name]
        original_text: str | None = None
        # Accept canonical YAML string forms of known numeric / bool fields
        # (e.g. ``imgsz: '640'``, ``cos_lr: "true"``) by coercing before the
        # type check.  The coerced value carries ``parse_status='present'`` and
        # the original text is preserved only when the type actually changed.
        if name in _COERCIBLE_FIELDS:
            coerced, changed = _coerce_yaml_scalar(value, expected_types)
            if changed:
                original_text = value
                value = coerced
        valid = isinstance(value, expected_types)
        if bool not in expected_types and isinstance(value, bool):
            valid = False
        fact = {
            "value": value,
            "parse_status": "present" if valid else "invalid",
        }
        if original_text is not None and valid:
            fact["original_text"] = original_text
        facts[name] = fact
    return facts


def _load_args(path: Path) -> tuple[Mapping[str, Any] | None, str | None, str]:
    if not path.is_file():
        return None, None, "missing"
    sha = _stream_sha256(path)
    try:
        with path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
    except (OSError, UnicodeError, yaml.YAMLError):
        return None, sha, "invalid"
    if not isinstance(loaded, Mapping):
        return None, sha, "invalid"
    return loaded, sha, "present"


def _metadata_fact(path: Path | None) -> tuple[str | None, str | None, str]:
    if path is None:
        return None, None, "missing"
    if not path.is_file():
        return _display(path), None, "missing"
    try:
        return _display(path.resolve()), _stream_sha256(path), "present"
    except OSError:
        return _display(path), None, "invalid"


def _run_root(weight: Path) -> Path:
    if weight.parent.name.lower() == "weights":
        return weight.parent.parent
    return weight.parent


def _find_training_args(
    reference: Mapping[str, Any],
    references: Sequence[Mapping[str, Any]],
    weight: Path,
    project_root: Path,
) -> Path:
    owners = set(reference.get("owners") or [])
    for other in references:
        origins = set(other.get("field_origins") or [])
        if "training_args" not in origins:
            continue
        if owners and not owners.intersection(other.get("owners") or []):
            continue
        return _resolve_declared_path(str(other["path"]), project_root)
    return _run_root(weight) / "args.yaml"


def _collect_weight_references(
    discovery: Mapping[str, Any],
) -> list[Mapping[str, Any]]:
    references = discovery.get("asset_references") or []
    out: list[Mapping[str, Any]] = []
    for reference in references:
        if not isinstance(reference, Mapping) or not isinstance(reference.get("path"), str):
            continue
        origins = set(reference.get("field_origins") or [])
        path = str(reference["path"])
        if origins.intersection(_WEIGHT_ORIGINS) or path.lower().endswith(".pt"):
            out.append(reference)
    return out


def _dataset_roots(policy: Mapping[str, Any] | None) -> list[Path]:
    """Allowed dataset roots for the ``args.data`` sandbox.

    The roots come from the policy's ``orphan_root`` parent (the runs and
    datasets trees share a common parent under ``F:/AI/fire_project``) plus an
    optional explicit ``dataset_roots`` list. An empty result disables the
    sandbox — callers that pass no policy keep the historical behaviour of
    resolving ``args.data`` relative to ``args.yaml``.
    """
    if not policy:
        return []
    roots: list[Path] = []
    orphan_root = policy.get("orphan_root")
    if isinstance(orphan_root, str) and orphan_root:
        roots.append(Path(orphan_root).parent)
    extra = policy.get("dataset_roots")
    if isinstance(extra, Sequence) and not isinstance(extra, str):
        for item in extra:
            if isinstance(item, str) and item:
                roots.append(Path(item))
    return roots


def _resolve_for_containment(path: Path) -> str:
    try:
        return os.path.normpath(str(path.resolve(strict=False)))
    except OSError:
        return os.path.normpath(os.path.abspath(str(path)))


def _is_inside_roots(target: Path, roots: Sequence[Path]) -> bool:
    """Return True if *target* resolves inside any allowed root.

    An empty *roots* list means no sandbox is configured, so every path is
    accepted. Resolution normalises ``..`` traversal before the containment
    check, but never opens the target file.
    """
    if not roots:
        return True
    target_res = _resolve_for_containment(target)
    for root in roots:
        root_res = _resolve_for_containment(root)
        try:
            common = os.path.commonpath([target_res, root_res])
        except ValueError:
            continue
        if common == root_res:
            return True
    return False


def inspect_assets(
    discovery: Mapping[str, Any],
    *,
    project_root: str | Path = ".",
    policy: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Inspect discovered YOLO weights without loading checkpoint objects.

    Declared weights include non-``best.pt`` files. Physical aliases are
    collapsed with :func:`os.path.samefile`; the discovery layer remains
    responsible for keeping orphan scans scoped to ``**/weights/best.pt``.

    When *policy* configures dataset roots (via ``orphan_root``'s parent or an
    explicit ``dataset_roots`` list), the declared ``args.data`` path must
    resolve inside one of them; a path that escapes is flagged
    ``outside_allowed_root`` and its file is never opened.
    """
    root = Path(project_root)
    dataset_roots = _dataset_roots(policy)
    references = [
        ref for ref in (discovery.get("asset_references") or [])
        if isinstance(ref, Mapping)
    ]
    registry = _expected_registry(root)
    groups: list[dict[str, Any]] = []

    for reference in _collect_weight_references(discovery):
        raw_path = str(reference["path"])
        weight = _resolve_declared_path(raw_path, root)
        group = next(
            (existing for existing in groups if _is_same_path(weight, existing["path"])),
            None,
        )
        if group is None:
            group = {
                "path": weight,
                "raw_paths": [],
                "model_ids": set(),
                "references": [],
            }
            groups.append(group)
        if raw_path not in group["raw_paths"]:
            group["raw_paths"].append(raw_path)
        group["model_ids"].update(reference.get("owners") or [])
        group["references"].append(reference)

    facts: list[dict[str, Any]] = []
    for index, group in enumerate(groups):
        weight = group["path"]
        exists = weight.is_file()
        try:
            weight_sha = _stream_sha256(weight) if exists else None
        except OSError:
            exists = False
            weight_sha = None

        registered_sha = _registered_sha(weight, registry) if exists else None
        if not exists:
            match = "missing"
        elif registered_sha is None:
            match = "unregistered"
        elif weight_sha == registered_sha:
            match = "matched"
        else:
            match = "mismatch"

        representative = group["references"][0]
        args_path = _find_training_args(representative, references, weight, root)
        args, args_sha, args_status = _load_args(args_path)
        params = _typed_params(args)

        results_path = _run_root(weight) / "results.csv"
        results_display, results_sha, results_status = _metadata_fact(results_path)

        data_value = params["data"]
        data_path: Path | None = None
        data_error: str | None = None
        if data_value["parse_status"] == "present":
            declared = Path(data_value["value"])
            if declared.is_absolute():
                data_path = declared
            else:
                data_path = args_path.parent / declared
            # Sandbox: the resolved data path (after ``..`` normalisation) must
            # live inside one of the configured dataset roots. A path that
            # escapes is flagged and NEVER opened.
            if not _is_inside_roots(data_path, dataset_roots):
                data_error = (
                    f"{AssetInspectionError.__name__}: "
                    "kind=outside_allowed_root"
                )
                data_display: str | None = _display(data_path)
                data_sha = None
                data_status = "outside_allowed_root"
                split_display = None
                split_sha = None
                split_status = "outside_allowed_root"
                data_path = None  # suppress split lookup below
        if data_error is None:
            data_display, data_sha, data_status = _metadata_fact(data_path)
            split_path = (
                data_path.parent / "split_summary.json" if data_path else None
            )
            split_display, split_sha, split_status = _metadata_fact(split_path)

        resolved = None
        if exists:
            try:
                resolved = _display(weight.resolve())
            except OSError:
                resolved = _display(weight)

        facts.append({
            "asset_id": f"asset_{index:04d}",
            "model_ids": sorted(group["model_ids"]),
            "raw_paths": group["raw_paths"],
            "resolved_path": resolved,
            "weight_sha256": weight_sha,
            "registered_sha256": registered_sha,
            "registered_sha_match": match,
            "args_path": _display(args_path),
            "args_sha256": args_sha,
            "args_parse_status": args_status,
            "training_params": params,
            "base_model_declared": params["model"]["value"],
            "data_yaml_declared": params["data"]["value"],
            "data_yaml_path": data_display,
            "data_yaml_sha256": data_sha,
            "data_yaml_parse_status": data_status,
            "data_yaml_error": data_error,
            "results_path": results_display,
            "results_sha256": results_sha,
            "results_parse_status": results_status,
            "split_summary_path": split_display,
            "split_summary_sha256": split_sha,
            "split_summary_parse_status": split_status,
        })

    return facts


__all__ = ["inspect_assets", "AssetInspectionError"]
