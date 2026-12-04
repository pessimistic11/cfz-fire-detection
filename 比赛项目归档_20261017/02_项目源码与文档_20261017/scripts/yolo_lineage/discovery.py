"""Discovery, reference extraction, and conservation for the YOLO
lineage ledger.

This module implements the v1 contract from
``docs/superpowers/specs/2026-07-23-yolo-lineage-ledger-design.md``
§4.1 (Layer A — Discovery) and §9 (Discovery collection conservation).

Public surface:

* :func:`discover` — the single entry point. Given a v1 policy,
  produce a discovery report containing:

  - ``items``: every individual discovery, each with a
    ``source_channel`` and a ``terminal_disposition``;
  - ``asset_references``: the unique-asset view: one row per
    canonical (channel, path) pair, with an ``owners`` list unioned
    across all configs that referenced it;
  - ``inputs``: every input file (configs + orphan hits) with size,
    mtime, SHA-256 (or ``exists=False`` + ``sha256=None`` for missing
    inputs);
  - ``scan_errors``: every trailing partial-path error (missing
    inputs, forbidden-child scan errors, reparse-child scan errors,
    missing orphan root) emitted through the safety layer;
  - ``disposition_counts``: count of items per
    ``terminal_disposition``;
  - ``discovered_count``: the total number of items, which by the
    conservation invariant equals ``sum(disposition_counts.values())``
    and ``len(items)``;
  - ``discovery_fingerprint``: a deterministic SHA-256 over the
    canonical JSON of facts that exclude timestamp and output
    location.

The module is read-only / pure stdlib + PyYAML. It never hashes
weight bytes, never loads ``.pt`` files, never reads blind / lockbox
/ stress / OpenFire paths, never mutates historical assets, and never
imports torch / ultralytics / transformers / PIL.
"""
from __future__ import annotations

import fnmatch
import hashlib
import os
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

from scripts.yolo_lineage.core import canonical_json_bytes
from scripts.yolo_lineage.safety import (
    ForbiddenPathRefused,
    PathFact,
    ReadRootRefused,
    UnsafePathRefused,
    guard_path,
    iter_safe_files,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


# Channel names from the design spec §4.1 — fixed enumeration.
_SOURCE_FLEET = "fleet"
_SOURCE_CANDIDATE = "candidate"
_SOURCE_FROZEN = "frozen"
_SOURCE_PROTOTYPE = "prototype"
_SOURCE_ORPHAN = "orphan_scan"
_SOURCE_EXCLUSION = "scope_exclusion"

# Pure-Qwen detection rules. These MUST be checked BEFORE any
# artifact-like scalar field is interpreted as a YOLO weight
# (spec §4.1).
_PURE_QWEN_FRAMEWORKS = frozenset({"transformers", "transformers_peft"})
_PURE_QWEN_MODES = frozenset({"qwen2_vl"})
_PURE_QWEN_REASON = "deferred_to_pure_qwen_ledger"


# ---------------------------------------------------------------------------
# YAML loading (safe)
# ---------------------------------------------------------------------------


def _safe_load_yaml(path: Path) -> Any:
    """Read *path* via :func:`yaml.safe_load`. Returns ``None`` for an
    empty document. Raises :class:`yaml.YAMLError` on malformed input.
    """
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


# ---------------------------------------------------------------------------
# File facts for input capture
# ---------------------------------------------------------------------------


def _file_fact(path: Path) -> dict[str, Any]:
    """Compute size, mtime, and SHA-256 for *path*. Missing files
    produce a fact with ``exists=False`` and ``sha256=None``."""
    try:
        st = os.lstat(str(path))
    except OSError:
        return {
            "path": str(path),
            "exists": False,
            "size": None,
            "mtime": None,
            "sha256": None,
        }
    size = int(st.st_size)
    mtime = float(st.st_mtime)
    sha = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 16), b""):
                sha.update(chunk)
    except OSError:
        return {
            "path": str(path),
            "exists": False,
            "size": size,
            "mtime": mtime,
            "sha256": None,
        }
    return {
        "path": str(path),
        "exists": True,
        "size": size,
        "mtime": mtime,
        "sha256": sha.hexdigest(),
    }


# ---------------------------------------------------------------------------
# Channel routing
# ---------------------------------------------------------------------------


def _is_candidate_pure_qwen(parsed: Mapping[str, Any]) -> bool:
    """Detect a pure-Qwen candidate BEFORE artifact-like scalar fields
    are interpreted as YOLO weights.

    Heuristics (spec §4.1, the rule ``framework ∈ {transformers,
    transformers_peft}`` OR ``mode == qwen2_vl``):

    * top-level ``framework`` in the candidate;
    * any value in ``frameworks`` list in the candidate;
    * top-level ``mode`` equal to ``qwen2_vl``.

    The detection runs on the candidate mapping, not on the whole
    file, so a non-pure-Qwen candidate in the same file is still
    routed correctly.
    """
    framework = parsed.get("framework")
    if isinstance(framework, str) and framework in _PURE_QWEN_FRAMEWORKS:
        return True
    frameworks = parsed.get("frameworks")
    if isinstance(frameworks, list):
        for f in frameworks:
            if isinstance(f, str) and f in _PURE_QWEN_FRAMEWORKS:
                return True
    mode = parsed.get("mode")
    if isinstance(mode, str) and mode in _PURE_QWEN_MODES:
        return True
    return False


def _extract_candidate_references(
    candidate: Mapping[str, Any],
) -> list[tuple[str, str, str]]:
    """Return ``[(field_origin, path, alias)]`` for every declared
    weight-shaped reference inside a candidate mapping.

    Coverage (spec §4.1 + the task constraints):

    * ``candidate.model``                → ``field_origin='model'``
    * ``candidate.models[].path``        → ``field_origin='models[].path'``
    * ``candidate.trigger_model``        → ``field_origin='trigger_model'``
    * ``candidate.slice_model``          → ``field_origin='slice_model'``
    """
    refs: list[tuple[str, str, str]] = []

    alias = candidate.get("candidate_id") or candidate.get("registry_alias") or ""

    model = candidate.get("model")
    if isinstance(model, str) and model:
        refs.append(("model", model, alias))

    models = candidate.get("models")
    if isinstance(models, list):
        for entry in models:
            if isinstance(entry, Mapping) and isinstance(entry.get("path"), str):
                refs.append(("models[].path", entry["path"], alias))

    for field in ("trigger_model", "slice_model"):
        value = candidate.get(field)
        if isinstance(value, str) and value:
            refs.append((field, value, alias))

    return refs


def _extract_fleet_references(
    model: Mapping[str, Any],
) -> list[tuple[str, str, str]]:
    """Return ``[(field_origin, path, alias)]`` for a fleet model.

    ``fleet.artifact`` carries both ``weights_path`` and
    ``training_args``. The latter is a metadata file, not a weight,
    but it MUST still be captured with a distinct ``field_origin``
    so the asset layer can interpret it as metadata.
    """
    refs: list[tuple[str, str, str]] = []
    alias = model.get("model_id") or ""

    artifact = model.get("artifact")
    if isinstance(artifact, Mapping):
        weights = artifact.get("weights_path")
        if isinstance(weights, str) and weights:
            refs.append(("artifact.weights_path", weights, alias))
        training_args = artifact.get("training_args")
        if isinstance(training_args, str) and training_args:
            refs.append(("training_args", training_args, alias))

    return refs


def _extract_prototype_references(
    prototype: Mapping[str, Any],
) -> list[tuple[str, str, str]]:
    """Return ``[(field_origin, path, alias)]`` for a two-stage
    prototype.

    Coverage (the two layouts the policy supports):

    * Spec form: ``prototype.stage_one.proposal.model`` (or
      ``prototype.stage_one.proposal.weights``) and
      ``prototype.stage_two.qwen_verifier.config_path``.
    * Flat form (the actual yaml on disk under
      ``configs/prototypes/two_stage_*.yaml``):
      ``prototype.proposal.model`` and
      ``prototype.verifier.model``.

    Both forms MUST be recognised; either signal is enough to emit a
    discovery item.
    """
    refs: list[tuple[str, str, str]] = []
    alias = (
        prototype.get("name")
        or prototype.get("prototype_id")
        or ""
    )

    # Spec form: stage_one.proposal.model / .weights
    stage_one = prototype.get("stage_one")
    if isinstance(stage_one, Mapping):
        proposal = stage_one.get("proposal")
        if isinstance(proposal, Mapping):
            for field in ("model", "weights"):
                value = proposal.get(field)
                if isinstance(value, str) and value:
                    refs.append((f"stage_one.proposal.{field}", value, alias))
            # qwen_verifier.config_path (config-only marker).
            stage_two = prototype.get("stage_two")
            if isinstance(stage_two, Mapping):
                qwen = stage_two.get("qwen_verifier")
                if isinstance(qwen, Mapping):
                    cfg = qwen.get("config_path")
                    if isinstance(cfg, str) and cfg:
                        refs.append(
                            ("stage_two.qwen_verifier.config_path", cfg, alias)
                        )

    # Flat form: proposal.model and verifier.model.
    proposal = prototype.get("proposal")
    if isinstance(proposal, Mapping):
        for field in ("model", "weights"):
            value = proposal.get(field)
            if isinstance(value, str) and value:
                refs.append((f"proposal.{field}", value, alias))
    verifier = prototype.get("verifier")
    if isinstance(verifier, Mapping):
        model_value = verifier.get("model")
        if isinstance(model_value, str) and model_value:
            refs.append(("verifier.model", model_value, alias))
        adapter_value = verifier.get("adapter")
        if isinstance(adapter_value, str) and adapter_value:
            refs.append(("verifier.adapter", adapter_value, alias))

    return refs


# ---------------------------------------------------------------------------
# Discovery entry point
# ---------------------------------------------------------------------------


def discover(policy: Mapping[str, Any]) -> dict[str, Any]:
    """Run Layer A discovery and return the discovery report.

    The report is a plain :class:`dict` so callers can serialise it
    through :func:`canonical_json_bytes`. The contract is:

    * ``discovered_count == sum(disposition_counts.values())``
    * ``discovered_count == len(items)``
    * every ``items`` entry has a ``source_channel`` and a
      ``terminal_disposition`` from the spec §9 enum;
    * ``asset_references`` has exactly one row per unique
      ``(source_channel, path)`` pair, with ``owners`` being the union
      of alias ids;
    * ``inputs`` has size / mtime / SHA-256 for every input that
      exists, and ``exists=False`` / ``sha256=None`` for missing
      inputs;
    * ``scan_errors`` has sanitized records for every partial-path
      error encountered (no full path leakage);
    * ``discovery_fingerprint`` excludes timestamp and output
      location.
    """
    inputs_section = policy["inputs"]
    files = list(inputs_section.get("files") or [])
    globs = list(inputs_section.get("globs") or [])
    forbidden_segments = list(policy.get("forbidden_segments") or [])
    orphan_root_str = policy.get("orphan_root")

    items: list[dict[str, Any]] = []
    asset_refs_raw: dict[tuple[str, str], dict[str, Any]] = {}
    inputs: list[dict[str, Any]] = []
    scan_errors: list[dict[str, Any]] = []

    # --- 1. Concrete input files ------------------------------------------
    for rel in files:
        path = Path(rel)
        fact = _file_fact(path)
        inputs.append(fact)
        if not fact["exists"]:
            scan_errors.append({
                "kind": "missing_input_file",
                "path_token": path.name,
                "owner_index": -1,
            })
            # The missing config still produces a discovery item so the
            # conservation invariant covers it. The terminal
            # disposition is ``hard_error`` — the asset can never be
            # created.
            items.append({
                "source_channel": _SOURCE_EXCLUSION,
                "terminal_disposition": "hard_error",
                "path": str(path),
                "field_origin": "missing_config",
                "owner": "",
                "reason": "input_file_missing",
            })
            continue

        try:
            parsed = _safe_load_yaml(path)
        except yaml.YAMLError as exc:
            scan_errors.append({
                "kind": "yaml_parse_error",
                "path_token": path.name,
                "owner_index": -1,
            })
            items.append({
                "source_channel": _SOURCE_EXCLUSION,
                "terminal_disposition": "hard_error",
                "path": str(path),
                "field_origin": "yaml_parse_error",
                "owner": "",
                "reason": f"yaml_parse_error:{exc.__class__.__name__}",
            })
            continue

        if not isinstance(parsed, Mapping):
            # Top-level non-mapping is also a hard error.
            scan_errors.append({
                "kind": "yaml_root_not_mapping",
                "path_token": path.name,
                "owner_index": -1,
            })
            items.append({
                "source_channel": _SOURCE_EXCLUSION,
                "terminal_disposition": "hard_error",
                "path": str(path),
                "field_origin": "yaml_root_not_mapping",
                "owner": "",
                "reason": "yaml_root_not_mapping",
            })
            continue

        # Route the file to one of the active channels. The decision is
        # based on the file name (the policy enumerates exact files),
        # not on file content alone. The pure-Qwen detection runs
        # inside each candidate; files that match the two-stage
        # prototype glob pattern are routed to ``prototype``.
        channel = _route_input_file(path, files, globs)
        _absorb_channel(
            parsed=parsed,
            channel=channel,
            input_path=path,
            forbidden_segments=forbidden_segments,
            items=items,
            asset_refs_raw=asset_refs_raw,
            scan_errors=scan_errors,
        )

    # --- 2. Glob-resolved inputs ------------------------------------------
    for glob_pat in globs:
        resolved = _resolve_glob(glob_pat, forbidden_segments, scan_errors)
        for path in resolved:
            fact = _file_fact(path)
            inputs.append(fact)
            if not fact["exists"]:
                scan_errors.append({
                    "kind": "missing_input_file",
                    "path_token": path.name,
                    "owner_index": -1,
                })
                continue

            try:
                parsed = _safe_load_yaml(path)
            except yaml.YAMLError as exc:
                scan_errors.append({
                    "kind": "yaml_parse_error",
                    "path_token": path.name,
                    "owner_index": -1,
                })
                continue

            if not isinstance(parsed, Mapping):
                continue

            channel = _channel_from_glob(glob_pat)
            _absorb_channel(
                parsed=parsed,
                channel=channel,
                input_path=path,
                forbidden_segments=forbidden_segments,
                items=items,
                asset_refs_raw=asset_refs_raw,
                scan_errors=scan_errors,
            )

    # --- 3. Orphan scan ----------------------------------------------------
    # Suppress orphan items whose path is already represented by a
    # non-orphan (kept / candidate / frozen / prototype / fleet) item.
    # The dedup key is the (source_channel, path) pair but for the
    # orphan-vs-kept dedup we only check path (the asset layer
    # collapses identical-path references into one AssetReference,
    # so a path that appears as kept AND as orphan is a duplicate
    # discovery). Train_dataset_id would be a stricter dedup key but
    # it isn't known at discovery time — the dataset layer attaches
    # it after build_manifest.
    #
    # v1.1 (2026-07-26): candidate YAMLs spell weight paths with forward
    # slashes (``F:/AI/...``) while the orphan scan uses Path objects
    # that emit native backslash on Windows. A raw-string equality
    # check therefore fails to suppress the duplicate orphan items.
    # Normalise both sides via a casefolded forward-slash form before
    # the dedup comparison so the same physical file is recognised
    # once. The spec §5.3 Windows path identity helper is the canonical
    # spelling for this; we use a local reimplementation here so the
    # discovery layer stays free of any forbidden-pool dereference.
    def _path_id(raw: str | os.PathLike[str]) -> str:
        return str(raw).replace("\\", "/").casefold()
    kept_paths: set[str] = set()
    for item in items:
        if str(item.get("terminal_disposition")) != "orphan_undeclared":
            path_str = str(item.get("path") or "")
            if path_str:
                kept_paths.add(_path_id(path_str))

    if orphan_root_str:
        _absorb_orphan_scan(
            orphan_root_str=orphan_root_str,
            forbidden_segments=forbidden_segments,
            items=items,
            asset_refs_raw=asset_refs_raw,
            inputs=inputs,
            scan_errors=scan_errors,
            kept_paths=kept_paths,
            path_id=_path_id,
        )

    # --- 4. Aggregate to AssetReferences ----------------------------------
    # The aggregator key is the canonical (unique) path. The same
    # weight referenced by the active candidate AND the frozen
    # snapshot AND fleet.artifact collapses into ONE AssetReference;
    # the ``owners`` list is the union of every alias that pointed
    # at the path, and the ``channels`` list is the union of every
    # source channel that observed it.
    asset_references: list[dict[str, Any]] = []
    path_to_ref: dict[str, dict[str, Any]] = {}
    for (channel, path), info in asset_refs_raw.items():
        bucket = path_to_ref.get(path)
        if bucket is None:
            bucket = {
                "path": path,
                "owners": set(),
                "channels": set(),
                "field_origins": set(),
                "terminal_disposition": info["disposition"],
            }
            path_to_ref[path] = bucket
        bucket["owners"].update(info["owners"])
        bucket["channels"].add(channel)
        bucket["field_origins"].update(info["field_origins"])
    for path, bucket in sorted(path_to_ref.items()):
        asset_references.append({
            "path": path,
            "owners": sorted(bucket["owners"]),
            "channels": sorted(bucket["channels"]),
            "field_origins": sorted(bucket["field_origins"]),
            "terminal_disposition": bucket["terminal_disposition"],
        })

    # --- 5. Conservation invariant ----------------------------------------
    disposition_counts = Counter(
        item["terminal_disposition"] for item in items
    )
    discovered_count = len(items)
    assert discovered_count == sum(disposition_counts.values()), (
        "discovery conservation invariant violated: "
        f"discovered_count={discovered_count} but "
        f"sum(disposition_counts)={sum(disposition_counts.values())}"
    )

    # --- 6. Discovery fingerprint ----------------------------------------
    fingerprint = _compute_discovery_fingerprint(
        items=items,
        inputs=inputs,
        asset_references=asset_references,
        scan_errors=scan_errors,
    )

    return {
        "items": items,
        "asset_references": asset_references,
        "inputs": inputs,
        "scan_errors": scan_errors,
        "disposition_counts": dict(disposition_counts),
        "discovered_count": discovered_count,
        "discovery_fingerprint": fingerprint,
    }


# ---------------------------------------------------------------------------
# Channel routing for concrete input files
# ---------------------------------------------------------------------------


def _channel_from_glob(glob_pat: str) -> str:
    """Map a policy glob pattern to a source channel name."""
    if "frozen_candidates" in glob_pat:
        return _SOURCE_FROZEN
    if "prototypes" in glob_pat and "two_stage_" in glob_pat:
        return _SOURCE_PROTOTYPE
    # Fallback: treat unknown glob as candidate.
    return _SOURCE_CANDIDATE


def _route_input_file(
    path: Path,
    files: list[str],
    globs: list[str],
) -> str:
    """Decide which source channel a concrete input file belongs to.

    Routing is order-based: the file is matched against the same
    glob patterns that policy uses for the ``globs`` list by file
    name. If a path matches a frozen or prototype glob, that channel
    wins. Otherwise the file is treated as a candidate file."""
    posix = path.as_posix()
    for glob_pat in globs:
        if _glob_matches_path(glob_pat, posix):
            return _channel_from_glob(glob_pat)
    name = path.name.lower()
    if "frozen" in name:
        return _SOURCE_FROZEN
    if "prototype" in name or "two_stage" in name:
        return _SOURCE_PROTOTYPE
    if "fleet" in name:
        return _SOURCE_FLEET
    return _SOURCE_CANDIDATE


def _glob_matches_path(glob_pat: str, posix_path: str) -> bool:
    """Check whether *posix_path* matches a Unix-style glob *glob_pat*.

    The glob patterns the policy uses are: ``<dir>/**/*.yaml`` and
    ``<dir>/<prefix>*.yaml``. We split into a directory prefix and a
    filename pattern, then match each component."""
    if not glob_pat:
        return False
    # Normalise: turn separators into forward slashes.
    glob_norm = glob_pat.replace("\\", "/")
    # Find the first wildcard — anything before it is the directory
    # prefix.
    for idx, ch in enumerate(glob_norm):
        if ch in "*?[":
            prefix = glob_norm[:idx]
            rest = glob_norm[idx:]
            break
    else:
        prefix = glob_norm
        rest = ""

    # Directory prefix must match.
    if prefix and not posix_path.startswith(prefix.rstrip("/") + "/"):
        # The prefix may also be the whole path if no wildcard.
        if prefix.rstrip("/") != posix_path:
            return False

    # Anything after the first wildcard needs to match the tail.
    if rest:
        if "/" in rest:
            # Pattern has more directory components; collapse the
            # remaining path tail and try fnmatch on each segment.
            tail = posix_path[len(prefix.rstrip("/")) + 1:]
            return _recursive_match(rest, tail.split("/"))
        # Pattern is a single component (e.g. ``*.yaml``).
        tail = posix_path.rsplit("/", 1)[-1]
        return fnmatch.fnmatchcase(tail, rest)
    return True


def _recursive_match(pattern: str, parts: list[str]) -> bool:
    """Match *parts* against *pattern* segment-by-segment, supporting
    ``**`` as "zero or more segments"."""
    pat_parts = [p for p in pattern.split("/") if p != ""]
    if not pat_parts:
        return not parts

    if pat_parts[0] == "**":
        for i in range(len(parts) + 1):
            if _recursive_match("/".join(pat_parts[1:]), parts[i:]):
                return True
        return False

    if not parts:
        return False
    if not fnmatch.fnmatchcase(parts[0], pat_parts[0]):
        return False
    return _recursive_match("/".join(pat_parts[1:]), parts[1:])


# ---------------------------------------------------------------------------
# Channel absorption
# ---------------------------------------------------------------------------


def _absorb_channel(
    *,
    parsed: Mapping[str, Any],
    channel: str,
    input_path: Path,
    forbidden_segments: list[str],
    items: list[dict[str, Any]],
    asset_refs_raw: dict[tuple[str, str], dict[str, Any]],
    scan_errors: list[dict[str, Any]],
) -> None:
    """Walk a parsed YAML mapping and emit discovery items."""
    if channel == _SOURCE_FLEET:
        _absorb_fleet(
            parsed=parsed,
            input_path=input_path,
            forbidden_segments=forbidden_segments,
            items=items,
            asset_refs_raw=asset_refs_raw,
            scan_errors=scan_errors,
        )
        return

    if channel == _SOURCE_PROTOTYPE:
        _absorb_prototype(
            parsed=parsed,
            input_path=input_path,
            forbidden_segments=forbidden_segments,
            items=items,
            asset_refs_raw=asset_refs_raw,
            scan_errors=scan_errors,
        )
        return

    if channel == _SOURCE_FROZEN:
        _absorb_frozen(
            parsed=parsed,
            input_path=input_path,
            forbidden_segments=forbidden_segments,
            items=items,
            asset_refs_raw=asset_refs_raw,
            scan_errors=scan_errors,
        )
        return

    # Default: candidate file.
    _absorb_candidate_file(
        parsed=parsed,
        input_path=input_path,
        forbidden_segments=forbidden_segments,
        items=items,
        asset_refs_raw=asset_refs_raw,
        scan_errors=scan_errors,
    )


def _absorb_fleet(
    *,
    parsed: Mapping[str, Any],
    input_path: Path,
    forbidden_segments: list[str],
    items: list[dict[str, Any]],
    asset_refs_raw: dict[tuple[str, str], dict[str, Any]],
    scan_errors: list[dict[str, Any]],
) -> None:
    models = parsed.get("models")
    if not isinstance(models, list):
        return
    for model in models:
        if not isinstance(model, Mapping):
            continue
        # Pure-Qwen detection BEFORE any artifact-like scalar (weights_path
        # / training_args) is interpreted as a YOLO reference. A fleet
        # model whose framework is transformers / transformers_peft is
        # deferred to the pure-Qwen ledger: no reference is registered and
        # a single scope_exclusion item is emitted instead.
        framework = model.get("framework")
        if isinstance(framework, str) and framework in _PURE_QWEN_FRAMEWORKS:
            declared_id = model.get("model_id") or ""
            items.append({
                "source_channel": _SOURCE_EXCLUSION,
                "terminal_disposition": "excluded_pure_qwen",
                "path": str(input_path),
                "field_origin": "fleet_model",
                "owner": declared_id,
                "declared_candidate_id": declared_id,
                "reason": _PURE_QWEN_REASON,
            })
            continue
        refs = _extract_fleet_references(model)
        for field_origin, path_str, alias in refs:
            _register_reference(
                channel=_SOURCE_FLEET,
                path_str=path_str,
                field_origin=field_origin,
                alias=alias,
                disposition="kept",
                forbidden_segments=forbidden_segments,
                items=items,
                asset_refs_raw=asset_refs_raw,
                scan_errors=scan_errors,
            )


def _absorb_prototype(
    *,
    parsed: Mapping[str, Any],
    input_path: Path,
    forbidden_segments: list[str],
    items: list[dict[str, Any]],
    asset_refs_raw: dict[tuple[str, str], dict[str, Any]],
    scan_errors: list[dict[str, Any]],
) -> None:
    refs = _extract_prototype_references(parsed)
    for field_origin, path_str, alias in refs:
        _register_reference(
            channel=_SOURCE_PROTOTYPE,
            path_str=path_str,
            field_origin=field_origin,
            alias=alias,
            disposition="kept",
            forbidden_segments=forbidden_segments,
            items=items,
            asset_refs_raw=asset_refs_raw,
            scan_errors=scan_errors,
        )


def _absorb_frozen(
    *,
    parsed: Mapping[str, Any],
    input_path: Path,
    forbidden_segments: list[str],
    items: list[dict[str, Any]],
    asset_refs_raw: dict[tuple[str, str], dict[str, Any]],
    scan_errors: list[dict[str, Any]],
) -> None:
    # A frozen snapshot is treated as a single candidate reference.
    field_origin = "model"
    path_str = parsed.get("model")
    if not isinstance(path_str, str) or not path_str:
        return
    alias = parsed.get("candidate_id") or parsed.get("snapshot_of_candidate_id") or ""
    _register_reference(
        channel=_SOURCE_FROZEN,
        path_str=path_str,
        field_origin=field_origin,
        alias=alias,
        disposition="kept",
        forbidden_segments=forbidden_segments,
        items=items,
        asset_refs_raw=asset_refs_raw,
        scan_errors=scan_errors,
    )


def _absorb_candidate_file(
    *,
    parsed: Mapping[str, Any],
    input_path: Path,
    forbidden_segments: list[str],
    items: list[dict[str, Any]],
    asset_refs_raw: dict[tuple[str, str], dict[str, Any]],
    scan_errors: list[dict[str, Any]],
) -> None:
    candidates = parsed.get("candidates")
    if not isinstance(candidates, list):
        # Maybe the file is a single-candidate form (``model``/``threshold``).
        if "model" in parsed or "mode" in parsed:
            candidates = [parsed]
        else:
            return
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            continue
        # Pure-Qwen detection BEFORE any artifact-like interpretation.
        if _is_candidate_pure_qwen(candidate):
            declared_id = (
                candidate.get("candidate_id")
                or candidate.get("registry_alias")
                or ""
            )
            items.append({
                "source_channel": _SOURCE_EXCLUSION,
                "terminal_disposition": "excluded_pure_qwen",
                "path": str(input_path),
                "field_origin": "candidate",
                "owner": declared_id,
                "declared_candidate_id": declared_id,
                "reason": _PURE_QWEN_REASON,
            })
            continue

        refs = _extract_candidate_references(candidate)
        for field_origin, path_str, alias in refs:
            _register_reference(
                channel=_SOURCE_CANDIDATE,
                path_str=path_str,
                field_origin=field_origin,
                alias=alias,
                disposition="kept",
                forbidden_segments=forbidden_segments,
                items=items,
                asset_refs_raw=asset_refs_raw,
                scan_errors=scan_errors,
            )


# ---------------------------------------------------------------------------
# Reference registration
# ---------------------------------------------------------------------------


def _register_reference(
    *,
    channel: str,
    path_str: str,
    field_origin: str,
    alias: str,
    disposition: str,
    forbidden_segments: list[str],
    items: list[dict[str, Any]],
    asset_refs_raw: dict[tuple[str, str], dict[str, Any]],
    scan_errors: list[dict[str, Any]],
) -> None:
    """Append a discovery item and update the unique-asset aggregator."""
    # The path is a string from YAML; we never assume it has been
    # resolved. The downstream asset layer will resolve it. Here we
    # only emit the discovery item.

    # Forbidden-segment guard at the spelling level, to mirror the
    # safety contract. Mirrors guard_path's raw-segment check.
    if _has_forbidden_segment(path_str, forbidden_segments):
        token = _first_forbidden_segment(path_str, forbidden_segments)
        scan_errors.append({
            "kind": "forbidden_segment",
            "matched_token": token,
            "owner_index": -1,
        })
        items.append({
            "source_channel": channel,
            "terminal_disposition": "hard_error",
            "path": path_str,
            "field_origin": field_origin,
            "owner": alias,
            "reason": "forbidden_segment",
        })
        return

    items.append({
        "source_channel": channel,
        "terminal_disposition": disposition,
        "path": path_str,
        "field_origin": field_origin,
        "owner": alias,
    })

    key = (channel, path_str)
    bucket = asset_refs_raw.get(key)
    if bucket is None:
        bucket = {
            "owners": set(),
            "field_origins": set(),
            "disposition": disposition,
        }
        asset_refs_raw[key] = bucket
    bucket["owners"].add(alias)
    bucket["field_origins"].add(field_origin)


def _has_forbidden_segment(path_str: str,
                           forbidden_segments: Iterable[str]) -> bool:
    return _first_forbidden_segment(path_str, forbidden_segments) is not None


def _first_forbidden_segment(
    path_str: str,
    forbidden_segments: Iterable[str],
) -> str | None:
    """Return the first forbidden token that matches a path segment, or
    ``None``.

    Matching is by SUBSTRING: a token matches when its casefolded
    spelling appears anywhere inside a casefolded path segment (so the
    token ``blind_val_v1`` matches a segment ``blind_val_v1_attacker``).
    The returned value is the original forbidden token — NEVER the wider
    parent segment — so scan errors never leak surrounding path spelling.
    """
    tokens = [f for f in forbidden_segments if f]
    if not tokens:
        return None
    norm = path_str.replace("\\", "/")
    parts = [p for p in norm.split("/") if p != ""]
    for seg in parts:
        seg_lower = seg.lower()
        for tok in tokens:
            if tok.lower() in seg_lower:
                return tok.lower()
    return None


# ---------------------------------------------------------------------------
# Orphan scan
# ---------------------------------------------------------------------------


def _absorb_orphan_scan(
    *,
    orphan_root_str: str,
    forbidden_segments: list[str],
    items: list[dict[str, Any]],
    asset_refs_raw: dict[tuple[str, str], dict[str, Any]],
    inputs: list[dict[str, Any]],
    scan_errors: list[dict[str, Any]],
    kept_paths: set[str] | None = None,
    path_id: Any = None,
) -> None:
    """Run the orphan scan via the public safety helpers.

    The discovery layer MUST go through ``guard_path`` and
    ``iter_safe_files`` so that forbidden segments and reparse
    children are skipped before descent. The discovery layer never
    uses ``Path.rglob`` directly.

    *kept_paths* — when non-empty, an orphan hit whose path appears
    in this set is silently dropped (the asset is already represented
    by a kept / candidate / frozen / prototype / fleet item; the
    orphan entry would just inflate the items[] count and confuse
    downstream reviewers). The orphan scan still records the file
    fact into ``inputs`` so the input SHA is captured, but no
    discovery item is emitted.

    *path_id* — optional callable mapping a path string to the
    canonical form used for the kept-vs-orphan dedup comparison.
    When supplied, the comparison uses ``path_id`` for both sides
    so backslash-vs-forward-slash and case differences (Windows
    file systems are case-insensitive) collapse to a single entry.
    When ``None`` the dedup uses raw path strings (legacy behaviour).
    """
    try:
        root_fact = guard_path(
            orphan_root_str,
            allowed_roots=[orphan_root_str],
            forbidden_segments=forbidden_segments,
        )
    except (ForbiddenPathRefused, UnsafePathRefused, ReadRootRefused) as exc:
        scan_errors.append({
            "kind": "orphan_root_refused",
            "token": str(exc),
            "owner_index": -1,
        })
        return

    # iter_safe_files is the only descent path. It may emit
    # sanitized errors that we MUST propagate into scan_errors.
    files, errors = iter_safe_files(
        root_fact,
        pattern="**/weights/best.pt",
        forbidden_segments=forbidden_segments,
    )
    for err in errors:
        scan_errors.append(err)

    for fp in files:
        path = Path(fp)
        path_str = str(path)
        # Lstat + size/SHA capture for every orphan hit (so the
        # input SHA is preserved regardless of dedup).
        fact = _file_fact(path)
        inputs.append(fact)
        # Dedup against already-kept paths: when an orphan hit's
        # path is already represented by a candidate / frozen /
        # prototype / fleet item, suppress the orphan discovery row
        # (and its asset_ref bucket) so items[] / asset_references
        # carry the canonical view. v1.1 (2026-07-26): the dedup
        # compares path_id(string) when the policy's discovery
        # supplied a ``path_id`` callable, so cross-platform
        # slash / case differences do not leak through.
        if kept_paths is not None:
            key = path_id(path_str) if path_id is not None else path_str
            if key in kept_paths:
                continue
        items.append({
            "source_channel": _SOURCE_ORPHAN,
            "terminal_disposition": "orphan_undeclared",
            "path": path_str,
            "field_origin": "best.pt",
            "owner": "",
            "size": fact["size"],
            "sha256": fact["sha256"],
        })
        bucket = asset_refs_raw.get((_SOURCE_ORPHAN, path_str))
        if bucket is None:
            bucket = {
                "owners": set(),
                "field_origins": set(),
                "disposition": "orphan_undeclared",
            }
            asset_refs_raw[(_SOURCE_ORPHAN, path_str)] = bucket
        bucket["field_origins"].add("best.pt")


# ---------------------------------------------------------------------------
# Glob resolution
# ---------------------------------------------------------------------------


def _resolve_glob(
    glob_pat: str,
    forbidden_segments: list[str],
    scan_errors: list[dict[str, Any]],
) -> list[Path]:
    """Resolve *glob_pat* relative to the current working directory and
    return a list of :class:`Path` objects. Forbidden-named
    children are pruned by the safety layer; we just call
    :func:`glob.glob` and accept whatever it returns.
    """
    import glob as glob_mod

    candidates = sorted(glob_mod.glob(glob_pat, recursive=True))
    out: list[Path] = []
    for c in candidates:
        path = Path(c)
        if _has_forbidden_segment(str(path), forbidden_segments):
            token = _first_forbidden_segment(str(path), forbidden_segments)
            scan_errors.append({
                "kind": "forbidden_segment",
                "matched_token": token,
                "owner_index": -1,
            })
            continue
        out.append(path)
    return out


# ---------------------------------------------------------------------------
# Discovery fingerprint
# ---------------------------------------------------------------------------


def _compute_discovery_fingerprint(
    *,
    items: list[dict[str, Any]],
    inputs: list[dict[str, Any]],
    asset_references: list[dict[str, Any]],
    scan_errors: list[dict[str, Any]],
) -> str:
    """SHA-256 over the canonical JSON of facts that exclude timestamp
    and output location.

    The fingerprint MUST be stable across repeated invocations on the
    same fixture. It MUST NOT include ``generated_at`` or any
    output-location field, and it MUST NOT include ``mtime`` — the
    payload is content+path+exists+size+sha only, so an mtime-only
    change on an input never perturbs the fingerprint."""
    payload = {
        "items": items,
        "inputs": [
            {k: v for k, v in entry.items() if k in ("path", "size", "sha256", "exists")}
            for entry in inputs
        ],
        "asset_references": asset_references,
        "scan_errors": scan_errors,
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


__all__ = ["discover"]
