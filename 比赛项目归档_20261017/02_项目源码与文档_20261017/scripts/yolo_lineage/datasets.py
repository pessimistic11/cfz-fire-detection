"""Dataset lineage for the YOLO ledger — data.yaml resolution,
content-sensitive manifests, reference facts, and exact-SHA overlap.

The module is the read-only Layer B — Dataset. Its contract:

* :func:`resolve_data_yaml` reads ``data.yaml`` (relative ``path``
  → relative to the file's directory; absolute ``path`` accepted),
  and emits present / missing facts for ``data.yaml`` plus
  ``split_summary.json`` (the co-located fallback under
  ``data.yaml``'s directory is honoured).
* :func:`build_manifest` walks a directory tree, returns a sorted
  manifest of ``{relative_path, sha256, dhash}`` entries keyed by
  image extension; emits sanitised ``scan_errors`` for any
  unsupported-extension file or unreadable image. Determinism is
  achieved by sorting entries by forward-slash relative path
  before hashing.
* :func:`_hash_image_bytes` is a thin per-file wrapper exposed
  for tests to monkeypatch (so an OSError-on-read scenario is
  easy to simulate).
* :func:`build_reference_facts` returns three records:
  ``fixed_official_220`` (always measured, count = number of
  files under policy's ``fixed_official_dev_root``),
  ``indoor_holdout`` (always ``not_available``, count ``null``,
  reason ``indoor_holdout_not_built``), ``dfire_control``
  (only ``measured`` when policy configures it ``available`` and
  the root is real; otherwise ``not_available``). The unavailable
  branches MUST NOT call any filesystem API for the unavailable
  pool.
* :func:`compute_exact_overlap` returns the SHA-set intersection
  cardinality ``{status, count, reason, reference_id}``.

Pure stdlib + PyYAML. We DO reuse
``scripts.build_validation_exclusion_index.dhash64_file`` when
Pillow is available (imported lazily); when Pillow is missing, the
``dhash`` slot is ``None`` (the manifest remains sha256-only). No
``torch``, ``ultralytics``, ``transformers``, ``safetensors``.
"""
from __future__ import annotations

import builtins as builtins_mod
import hashlib
import os
import os.path
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence

import yaml


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


# Image extension allowlist — case-insensitive (checked via
# ``suffix.lower()``).
IMAGE_EXTENSIONS: frozenset[str] = frozenset({
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff",
})

# Bumped whenever the manifest schema or hashing rule changes. Used as
# part of the dataset cache key so a schema change invalidates the
# index automatically.
CACHE_SCHEMA_VERSION = "yolo_lineage.dataset.v1"

# Reason tokens used by ``build_reference_facts``.
_REASON_INDOOR_NOT_BUILT = "indoor_holdout_not_built"
_REASON_DFIRE_NOT_AVAILABLE = "dfire_control_not_available"
_REASON_DFIRE_ROOT_MISSING = "dfire_control_root_missing"

# Default pool id expected by callers (the design spec fixes these
# three labels).
_REF_FIXED = "fixed_official_220"
_REF_INDOOR = "indoor_holdout"
_REF_DFIRE = "dfire_control"


# Re-export of ``builtins.open`` so tests can monkeypatch the
# reference module's view of it. This is also used so the
# unavailable-refs test can verify ``open()`` is not called for an
# unavailable pool.
builtins_open = builtins_mod.open


# ---------------------------------------------------------------------------
# Pure-stdlib SHA-256 hash helper (always available; the module MUST
# remain Pillow-optional).
# ---------------------------------------------------------------------------


def _hash_image_bytes(path: Path) -> str:
    """Return the lowercase hex SHA-256 of the file bytes at *path*.

    This is the single per-file hashing rule. It is exposed at
    module scope so tests can monkeypatch it to simulate read
    failures (the ``test_unreadable_image_fails_closed`` contract).
    The implementation streams the file in 1 MiB chunks.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# Lazily import the Pillow-backed dhash helper from the existing
# ``scripts.build_validation_exclusion_index`` module. The import is
# wrapped in try / except so the lineage module can be loaded on a
# host without Pillow. When the import fails, the dhash slot is
# filled with ``None``.
def _dhash64_file(path: Path) -> str | None:
    try:
        from scripts.build_validation_exclusion_index import dhash64_file
    except Exception:
        return None
    try:
        return dhash64_file(path)
    except Exception:
        # The image may be decodeable by pillow but the file may have
        # been wiped in the meantime, or it may be an unsupported
        # colour mode. We never let a perceptual hash failure break
        # the manifest; we only emit a sha256-only entry.
        return None


# ---------------------------------------------------------------------------
# data.yaml resolution (relative ``path`` vs. absolute ``path``)
# ---------------------------------------------------------------------------


def _normalize_for_display(raw: str) -> str:
    """Forward-slash spelling, strip redundant separators.

    We never ``os.path.normpath`` because that would introduce a
    drive-letter case collapse on Windows; we want every distinct
    spelling to round-trip visually.
    """
    s = raw.replace("\\", "/")
    while "//" in s:
        s = s.replace("//", "/")
    if len(s) > 1 and s.endswith("/"):
        s = s[:-1]
    return s


def _resolve_yaml_path_field(
    data_yaml_path: Path,
    value: Any,
) -> str:
    """Resolve the ``path:`` field of a ``data.yaml`` mapping.

    * A missing / empty value returns the data.yaml's parent dir.
    * A relative value is resolved against ``data_yaml_path.parent``.
    * An absolute value is returned verbatim (forward-slash spelling).
    """
    base = data_yaml_path.parent
    if value is None:
        return _normalize_for_display(str(base.resolve()))
    text = str(value).strip()
    if not text:
        return _normalize_for_display(str(base.resolve()))
    if os.path.isabs(text) or (
            len(text) >= 2 and text[1] == ":"
            and text[0].isalpha()
    ):
        return _normalize_for_display(text)
    return _normalize_for_display(str((base / text).resolve()))


def _join_dir(root: str, leaf: Any) -> str:
    """Join *root* (display spelling) with *leaf* and normalise.

    If *leaf* is already absolute, the result is the leaf spelling
    (forward slashes).
    """
    if leaf is None or leaf == "":
        return root
    text = str(leaf)
    text = text.replace("\\", "/").lstrip("/")
    joined = root.rstrip("/") + "/" + text if text else root
    return _normalize_for_display(joined)


def _file_fact_for(path: Path) -> dict[str, Any]:
    """A ``present / missing / invalid`` fact for *path*.

    We never open *path* until we know it exists, so a missing file
    costs one ``os.lstat`` and a present file costs one ``open``.
    The result is the same shape as the asset-layer fact fields
    (``path``, ``sha256`` (or ``None``), ``parse_status``).
    """
    try:
        st = os.lstat(str(path))
    except OSError:
        return {
            "path": _normalize_for_display(str(path)),
            "sha256": None,
            "parse_status": "missing",
        }
    digest = hashlib.sha256()
    try:
        with builtins_open(str(path), "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
    except OSError:
        return {
            "path": _normalize_for_display(str(path)),
            "sha256": None,
            "parse_status": "invalid",
        }
    return {
        "path": _normalize_for_display(str(path)),
        "sha256": digest.hexdigest(),
        "parse_status": "present",
    }


def resolve_data_yaml(
        data_yaml_path: Path | str,
        split_summary_path: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve *data_yaml_path* into a tri-(root, train, val) triple.

    Returns a mapping with the following keys:

    * ``data_yaml_path`` — the requested file's display spelling.
    * ``data_yaml_sha256`` — sha256 of the file bytes (or ``None``).
    * ``data_yaml_parse_status`` — ``"present"`` / ``"missing"`` /
      ``"invalid"``.
    * ``dataset_root`` — the resolved ``path:`` field spelling (or
      ``None`` for an unparseable file).
    * ``train_dir`` — ``dataset_root + /train`` (or the literal
      ``train:`` value when absolute).
    * ``val_dir`` — ``dataset_root + /val``.
    * ``split_summary_path`` — ``data.yaml``'s dir / ``split_summary.json``.
    * ``split_summary_sha256`` and ``split_summary_parse_status``
      for that co-located file.
    """
    path = Path(data_yaml_path)
    yaml_fact = _file_fact_for(path)
    result: dict[str, Any] = {
        "data_yaml_path": yaml_fact["path"],
        "data_yaml_sha256": yaml_fact["sha256"],
        "data_yaml_parse_status": yaml_fact["parse_status"],
    }

    # Default to the data.yaml's parent dir for the root, in case the
    # file is missing or unparseable.
    fallback_root = _normalize_for_display(str(path.parent.resolve()))
    dataset_root: str | None = None
    train_dir: str | None = None
    val_dir: str | None = None

    if yaml_fact["parse_status"] == "present":
        try:
            with builtins_open(str(path), "r", encoding="utf-8") as handle:
                loaded = yaml.safe_load(handle)
        except (OSError, yaml.YAMLError):
            loaded = None
        if isinstance(loaded, Mapping):
            dataset_root = _resolve_yaml_path_field(path, loaded.get("path"))
            train_dir = _join_dir(dataset_root, loaded.get("train"))
            val_dir = _join_dir(dataset_root, loaded.get("val"))
        else:
            dataset_root = fallback_root
            train_dir = fallback_root + "/train"
            val_dir = fallback_root + "/val"
    else:
        dataset_root = fallback_root
        train_dir = fallback_root + "/train"
        val_dir = fallback_root + "/val"

    result["dataset_root"] = dataset_root
    result["train_dir"] = train_dir
    result["val_dir"] = val_dir

    # Co-located split_summary.json fallback (overridable via the
    # ``split_summary_path`` keyword arg, which lets a caller point at an
    # external split summary even when one is not co-located with
    # ``data.yaml``).
    if split_summary_path is None or str(split_summary_path) == "":
        split_path = path.parent / "split_summary.json"
    else:
        split_path = Path(str(split_summary_path))
    split_fact = _file_fact_for(split_path)
    result["split_summary_path"] = split_fact["path"]
    result["split_summary_sha256"] = split_fact["sha256"]
    result["split_summary_parse_status"] = split_fact["parse_status"]

    return result


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


def _iter_image_files(root: Path) -> Iterable[Path]:
    """Yield every regular file under *root* whose extension is in
    the allowlist (case-insensitive). Reparse / symlink / junction
    children are skipped defensively via ``os.lstat`` (same rule as
    the rest of the lineage).
    """
    import stat as stat_mod

    stack: list[Path] = [root]
    visited: set[str] = set()
    while stack:
        current = stack.pop()
        try:
            entries = list(os.scandir(str(current)))
        except OSError:
            continue
        for entry in entries:
            child = Path(entry.path)
            # Skip reparse children (defensive: this is a manifest, not
            # an audit; if we DID follow a junction we'd silently
            # include doubles of files living outside the dataset).
            try:
                st = os.lstat(entry.path)
            except OSError:
                continue
            mode = getattr(st, "st_mode", 0)
            if os.name == "nt":
                attrs = getattr(st, "st_file_attributes", 0)
                if attrs & 0x400:
                    continue
            if stat_mod.S_ISLNK(mode):
                continue
            if stat_mod.S_ISDIR(mode):
                norm = os.path.normcase(entry.path)
                if norm in visited:
                    continue
                visited.add(norm)
                stack.append(child)
                continue
            if stat_mod.S_ISREG(mode):
                yield child


def build_manifest(root: Path | str) -> dict[str, Any]:
    """Walk *root* and return a deterministic sha256 manifest.

    Returned structure::

        {
            "root": "<display spelling>",
            "cache_key": "<sha256-of-(canonical_root,count,size,mtime,schema)>",
            "train_manifest_sha256": "<sha256 of canonical manifest bytes>",
            "manifest_sha256": "<alias of train_manifest_sha256; deprecated>",
            "entries": [{"relative_path": ..., "sha256": ..., "dhash": ...}, ...],
            "scan_errors": [{"kind": ..., "matched_token": ..., "owner_index": -1}, ...],
        }

    * Entries are sorted by forward-slash relative path so the
      output is bit-for-bit reproducible.
    * Case-insensitive extension allowlist: ``.jpg``, ``.jpeg``,
      ``.png``, ``.bmp``, ``.webp``, ``.tif``, ``.tiff``.
    * Unsupported-extension files produce sanitised
      ``scan_errors`` entries; full paths are never echoed (only
      the literal lowercase token ``unsupported_extension`` or
      ``dotfile_unsupported`` is, and only as ``matched_token``).
    * Dotfiles (basenames whose first character is ``.``) are
      unconditionally rejected with ``matched_token =
      'dotfile_unsupported'`` so the raw filename never leaks.
    * Read failures on an allowlisted file produce a sanitised
      ``scan_error`` with ``kind='image_read_failed'`` and
      ``matched_token='image_read_failed'``; the file is omitted
      from the manifest but does not perturb the SHA of the
      surviving entries (which is exactly what the determinism
      test wants).
    """
    root_path = Path(root)
    try:
        canonical_root = str(root_path.resolve())
    except OSError:
        canonical_root = str(root_path)

    entries: list[dict[str, Any]] = []
    scan_errors: list[dict[str, Any]] = []
    total_size = 0
    newest_mtime_ns = 0
    file_count = 0

    # Walk all candidate files (no extension filter) so we can emit
    # sanitised errors for unsupported extensions; only allowlisted
    # files are HASHED.
    for child in _iter_image_files(root_path):
        suffix = child.suffix.lower()
        rel = _normalize_for_display(str(child.relative_to(root_path)))

        # Dotfile guard: a basename that starts with ``.`` is rejected
        # with a fixed token so the raw filename never leaks.
        if child.name.startswith("."):
            scan_errors.append({
                "kind": "unsupported_extension",
                "matched_token": "dotfile_unsupported",
                "owner_index": -1,
            })
            continue

        if suffix not in IMAGE_EXTENSIONS:
            scan_errors.append({
                "kind": "unsupported_extension",
                "matched_token": "unsupported_extension",
                "owner_index": -1,
            })
            continue

        try:
            sha = _hash_image_bytes(child)
        except OSError:
            scan_errors.append({
                "kind": "image_read_failed",
                "matched_token": "image_read_failed",
                "owner_index": -1,
            })
            continue

        dhash = _dhash64_file(child)

        try:
            st = os.lstat(str(child))
            total_size += int(getattr(st, "st_size", 0))
            mtime_ns = int(getattr(st, "st_mtime_ns", 0))
            if mtime_ns > newest_mtime_ns:
                newest_mtime_ns = mtime_ns
            file_count += 1
        except OSError:
            pass

        entries.append({
            "relative_path": rel,
            "sha256": sha,
            "dhash": dhash,
        })

    # Deterministic order.
    entries.sort(key=lambda e: e["relative_path"])

    # Build the canonical bytes for the manifest_sha256.
    canonical_entries = [
        {"relative_path": e["relative_path"], "sha256": e["sha256"]}
        for e in entries
    ]
    payload = {"schema": CACHE_SCHEMA_VERSION, "root": canonical_root,
               "entries": canonical_entries}
    body = yaml and __import__("json").dumps(  # noqa: F841
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    manifest_sha = hashlib.sha256(body.encode("utf-8") + b"\n").hexdigest()

    # Compute cache_key as a sha256 of the dataset invariants.
    cache_payload = {
        "schema": CACHE_SCHEMA_VERSION,
        "canonical_root": canonical_root,
        "file_count": file_count,
        "total_size": total_size,
        "newest_mtime_ns": newest_mtime_ns,
    }
    cache_body = __import__("json").dumps(
        cache_payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    cache_key = hashlib.sha256(cache_body.encode("utf-8") + b"\n").hexdigest()

    return {
        "root": _normalize_for_display(canonical_root),
        "cache_key": cache_key,
        "train_manifest_sha256": manifest_sha,
        # Backward-compatible alias so older callers/tests that look
        # for the historical key keep working. New code MUST use
        # ``train_manifest_sha256`` per spec §7.4.
        "manifest_sha256": manifest_sha,
        "entries": entries,
        "scan_errors": scan_errors,
    }


# ---------------------------------------------------------------------------
# Dataset registry (test-dedup helper)
# ---------------------------------------------------------------------------


def _registry_or_default() -> dict[str, dict[str, Any]]:
    """Return the lineage-wide registry of dataset records keyed by
    ``manifest_sha256``. The ledger uses a process-local registry by
    default; callers are free to pass their own dict.
    """
    global _REGISTRY
    return _REGISTRY


_REGISTRY: dict[str, dict[str, Any]] = {}


def register_dataset_for_run(
        registry: dict[Any, dict[str, Any]] | None,
        *,
        asset_id: str,
        train_path: str | None = None,
        train_dataset_id: str | None = None,
        dataset_sha: str | None = None,
) -> None:
    """Register *asset_id* as a reference to a dataset manifest.

    Three keying conventions are supported:

    * Legacy: ``dataset_sha`` alone. The key is the literal sha string
      so legacy callers that read the registry by ``registry[sha]``
      keep working. The record carries ``manifest_sha256`` and
      ``reference_asset_ids``.
    * Composite: ``train_path`` + ``train_dataset_id``. The key is the
      pair so two assets pointing at the same training path with the
      same dataset id collapse into a single record with both assets
      in ``reference_asset_ids``. The pair is the dedup contract so
      orphan and candidate rows that share a training path no longer
      collide.
    * Per-asset: when nothing else is supplied, fall back to a
      per-asset bucket so the call is never silently dropped.

    The function is additive: when both the composite and legacy keys
    are supplied the record carries both ``train_path`` /
    ``train_dataset_id`` AND ``manifest_sha256``; when only one is
    supplied the record carries just that key.
    """
    if registry is None:
        registry = _REGISTRY

    # Compute the registry key. Prefer the composite (path,
    # train_dataset_id) dedup key when supplied; fall back to the
    # legacy sha key; fall back to a per-asset key when nothing else
    # is supplied.
    if train_path is not None and train_dataset_id is not None:
        key: Any = ("composite", str(train_path), str(train_dataset_id))
    elif dataset_sha is not None:
        # Legacy key — the sha is the literal dict key so the
        # test_two_runs_share_one_dataset_manifest test's
        # ``registry[sha]`` lookup continues to work.
        key = str(dataset_sha)
    else:
        # Nothing to register: fall back to a per-asset bucket so we
        # never silently drop the call.
        key = ("asset", asset_id)

    bucket = registry.get(key)
    if bucket is None:
        bucket = {
            "train_path": str(train_path) if train_path else "",
            "train_dataset_id": str(train_dataset_id) if train_dataset_id else "",
            "manifest_sha256": str(dataset_sha) if dataset_sha else "",
            "reference_asset_ids": [],
            "shared_refcount": 0,
        }
        registry[key] = bucket
    # Backfill the train_path / train_dataset_id / manifest_sha256 on
    # the record when the caller supplies additional keys.
    if train_path and not bucket["train_path"]:
        bucket["train_path"] = str(train_path)
    if train_dataset_id and not bucket["train_dataset_id"]:
        bucket["train_dataset_id"] = str(train_dataset_id)
    if dataset_sha and not bucket["manifest_sha256"]:
        bucket["manifest_sha256"] = str(dataset_sha)
    if asset_id not in bucket["reference_asset_ids"]:
        bucket["reference_asset_ids"].append(asset_id)
        bucket["reference_asset_ids"] = sorted(bucket["reference_asset_ids"])
    bucket["shared_refcount"] = len(bucket["reference_asset_ids"])


# ---------------------------------------------------------------------------
# Reference facts
# ---------------------------------------------------------------------------


def _count_dev_images(dev_root: Path) -> int:
    """Count the number of image-extension files under *dev_root*.

    Allowed to touch the filesystem (this is the available pool).
    """
    if not dev_root.exists() or not dev_root.is_dir():
        return 0
    total = 0
    stack: list[Path] = [dev_root]
    while stack:
        current = stack.pop()
        try:
            entries = list(os.scandir(str(current)))
        except OSError:
            continue
        for entry in entries:
            child = Path(entry.path)
            try:
                st = os.lstat(entry.path)
            except OSError:
                continue
            mode = getattr(st, "st_mode", 0)
            import stat as stat_mod
            if os.name == "nt":
                attrs = getattr(st, "st_file_attributes", 0)
                if attrs & 0x400:
                    continue
            if stat_mod.S_ISLNK(mode):
                continue
            if stat_mod.S_ISDIR(mode):
                stack.append(child)
                continue
            if stat_mod.S_ISREG(mode):
                if child.suffix.lower() in IMAGE_EXTENSIONS:
                    total += 1
    return total


def build_reference_facts(
        policy: Mapping[str, Any],
        allowed_roots: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Build the three v1 reference records.

    Returns a list of three dicts (``fixed_official_220``,
    ``indoor_holdout``, ``dfire_control``), each with::

        {"reference_id": <str>, "status": ..., "count": ..., "reason": ...}

    ``indoor_holdout`` is ALWAYS ``not_available`` — the policy
    holds the reason but we never look at any path for it.
    ``dfire_control`` is ``measured`` ONLY when the policy
    declares ``status='available'`` AND ``root`` exists as a
    directory inside the allowed roots; otherwise it is
    ``not_available`` with a deterministic ``reason``. The
    unavailable branches MUST NOT call any filesystem API.
    Forbidden-segment spellings (e.g. ``blind_val_v1``) on either
    reference root cause the record to come back with
    ``status='outside_allowed_root'`` and ``reason='policy_root_forbidden'``
    without ever touching the filesystem.
    """
    # Default ``allowed_roots`` keeps the previous permissive
    # behaviour: any spelling is accepted unless a non-empty list is
    # passed. An empty tuple / list is treated as "no whitelist at
    # all" (the old default).
    if allowed_roots is None:
        allowed_roots_seq: Sequence[str] = ()
    else:
        allowed_roots_seq = list(allowed_roots)
    # Forbidden segment set (always includes the project's "blind"
    # family; this is the guard rule from the safety layer).
    forbidden_segments = (
        "blind_val_v1",
        "blind_val_v2",
        "blind_val_v2_lockbox",
        "stress_blind_v1",
        "lockbox",
        "openfire",
    )

    out: list[dict[str, Any]] = []

    # 1. fixed_official_220 — measured only when the policy's
    #    configured dev root passes the safety guard; otherwise the
    #    record's ``status`` is ``outside_allowed_root`` with a
    #    deterministic ``reason`` and ``count=None``.
    dev_root_str = str(policy.get("fixed_official_dev_root") or "")
    record_fixed: dict[str, Any]
    if not dev_root_str:
        record_fixed = {
            "reference_id": _REF_FIXED,
            "status": "not_available",
            "count": None,
            "reason": "fixed_official_root_missing",
        }
    else:
        try:
            dev_fact = _guard_root_for_reference(
                dev_root_str,
                allowed_roots=allowed_roots_seq,
                forbidden_segments=forbidden_segments,
            )
        except Exception:
            dev_fact = None

        if dev_fact is None or not dev_fact.get("permitted", False):
            # Forbidden segment or guard refusal — never touch the
            # filesystem.
            record_fixed = {
                "reference_id": _REF_FIXED,
                "status": "outside_allowed_root",
                "count": None,
                "reason": "policy_root_forbidden",
            }
        else:
            dev_root = Path(dev_root_str)
            try:
                dev_count = _count_dev_images(dev_root)
                record_fixed = {
                    "reference_id": _REF_FIXED,
                    "status": "measured",
                    "count": int(dev_count),
                    "reason": None,
                }
            except OSError:
                record_fixed = {
                    "reference_id": _REF_FIXED,
                    "status": "not_available",
                    "count": None,
                    "reason": "fixed_official_root_unreadable",
                }
    out.append(record_fixed)

    # 2. indoor_holdout — ALWAYS not_available.
    indoor_section = policy.get("indoor_holdout") or {}
    indoor_reason = (
        indoor_section.get("reason")
        if isinstance(indoor_section, Mapping)
        else None
    ) or _REASON_INDOOR_NOT_BUILT
    out.append({
        "reference_id": _REF_INDOOR,
        "status": "not_available",
        "count": None,
        "reason": indoor_reason,
    })

    # 3. dfire_control — measured only when policy declares
    #    ``status='available'`` AND the root passes the safety guard
    #    AND the root is real. Otherwise ``not_available`` (with a
    #    deterministic ``reason`` for missing roots) or
    #    ``outside_allowed_root`` for forbidden / not-in-whitelist
    #    roots. The ``status != 'available'`` short-circuit MUST NOT
    #    touch the filesystem.
    dfire_section = policy.get("dfire_control") or {}
    dfire_status = (
        dfire_section.get("status") if isinstance(dfire_section, Mapping) else None
    )
    dfire_root_str = (
        dfire_section.get("root") if isinstance(dfire_section, Mapping) else None
    )

    dfire_record: dict[str, Any]
    if dfire_status == "available" and dfire_root_str:
        try:
            root_fact = _guard_root_for_reference(
                str(dfire_root_str),
                allowed_roots=allowed_roots_seq,
                forbidden_segments=forbidden_segments,
            )
        except Exception:
            root_fact = None

        if root_fact is None or not root_fact.get("permitted", False):
            dfire_record = {
                "reference_id": _REF_DFIRE,
                "status": "not_available",
                "count": None,
                "reason": "policy_root_forbidden",
            }
        else:
            root = Path(str(dfire_root_str))
            if root.exists() and root.is_dir():
                dfire_record = {
                    "reference_id": _REF_DFIRE,
                    "status": "measured",
                    "count": _count_dev_images(root),
                    "reason": None,
                }
            else:
                dfire_record = {
                    "reference_id": _REF_DFIRE,
                    "status": "not_available",
                    "count": None,
                    "reason": _REASON_DFIRE_ROOT_MISSING,
                }
    else:
        # NOT AVAILABLE — short-circuit, do NOT touch the filesystem.
        dfire_record = {
            "reference_id": _REF_DFIRE,
            "status": "not_available",
            "count": None,
            "reason": _REASON_DFIRE_NOT_AVAILABLE,
        }
    out.append(dfire_record)

    # Coerce fixed_official_220 into the strict nullable_field shape
    # so contract assertions on ``status='measured'`` + integer count
    # hold up.
    if record_fixed["status"] == "measured":
        from scripts.yolo_lineage.core import nullable_field
        record_fixed.update(nullable_field("measured", record_fixed["count"], None))
    out[0] = record_fixed

    return out


def _guard_root_for_reference(
        raw_root: str,
        *,
        allowed_roots: Sequence[str],
        forbidden_segments: Sequence[str],
) -> dict[str, Any]:
    """Wrap :func:`scripts.yolo_lineage.safety.guard_path` for a
    reference-facts root.

    Returns a small dict with ``permitted`` (bool), ``forbidden_token``
    (the matched forbidden token, or ``None``), and ``exists`` /
    ``resolved_path`` so the caller can decide whether to descend.
    The function NEVER raises — any exception from the safety layer is
    coerced into ``{"permitted": False, ...}`` so the record can stay
    JSON-serialisable.
    """
    try:
        from scripts.yolo_lineage.safety import (
            ForbiddenPathRefused,
            ReadRootRefused,
            UnsafePathRefused,
            guard_path,
            lowercased_segments,
        )
    except Exception:
        return {"permitted": False, "forbidden_token": None, "exists": False,
                "resolved_path": None}

    # Forbidden-segment guard runs FIRST — same rule as the safety
    # layer (casefold substring match on each path segment).
    segs = lowercased_segments(raw_root)
    forbidden_token: str | None = None
    for tok in forbidden_segments:
        if not tok:
            continue
        tok_lc = tok.lower()
        for seg in segs:
            if tok_lc in seg:
                forbidden_token = tok_lc
                break
        if forbidden_token is not None:
            break
    if forbidden_token is not None:
        return {"permitted": False, "forbidden_token": forbidden_token,
                "exists": False, "resolved_path": None}

    # Pass to the safety guard with the supplied allowed roots (or no
    # whitelist when the caller did not configure one).
    try:
        fact = guard_path(
            raw_root,
            allowed_roots=allowed_roots or [],
            forbidden_segments=forbidden_segments,
        )
    except (ForbiddenPathRefused, ReadRootRefused, UnsafePathRefused):
        return {"permitted": False, "forbidden_token": None,
                "exists": False, "resolved_path": None}
    except Exception:
        return {"permitted": False, "forbidden_token": None,
                "exists": False, "resolved_path": None}

    return {
        "permitted": True,
        "forbidden_token": None,
        "exists": bool(fact.exists),
        "resolved_path": fact.resolved_path,
    }


# ---------------------------------------------------------------------------
# Exact SHA overlap
# ---------------------------------------------------------------------------


def _sha_set(manifest: Mapping[str, Any]) -> set[str]:
    return {
        e["sha256"]
        for e in manifest.get("entries", [])
        if isinstance(e, Mapping) and isinstance(e.get("sha256"), str)
    }


def compute_exact_overlap(
        train_manifest: Mapping[str, Any],
        reference_manifest: Mapping[str, Any],
        *,
        reference_id: str | None = None,
        reference_fact: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return ``{status, count, reason, reference_id}`` for the SHA
    intersection between *train_manifest* and *reference_manifest*.

    A purely-counted set intersection. ``count`` is always
    ``measured`` (zero is a real measurement).

    Two calling conventions are supported:

    * Legacy (positional)::

        compute_exact_overlap(train, ref, reference_id="ref_x")

    * Reference-fact-driven (used by the lineage audit)::

        compute_exact_overlap(
            train_manifest=train,
            reference_manifest=ref,
            reference_fact={"reference_id": "...", "status": "measured", ...},
        )

    When *reference_fact* is supplied:

    * If ``reference_fact["status"] != "measured"`` the function returns
      the *reference_fact* unchanged (so an unavailable / forbidden
      pool is never probed).
    * Otherwise the function attaches ``positive_observations``
      (``train_dev_overlap_count`` and ``sampled_members``) so the
      audit can record the positive observation even when a stricter
      blocker (``registered_sha_match='mismatch'``) is in effect.
    """
    if reference_fact is not None:
        # Reference-fact-driven call. Only measure when the pool is
        # explicitly ``measured``; otherwise return the reference fact
        # verbatim.
        fact_status = reference_fact.get("status")
        if fact_status != "measured":
            return dict(reference_fact)
        ref_id = reference_fact.get("reference_id") or reference_id or ""
        train_shas = _sha_set(train_manifest)
        ref_shas = _sha_set(reference_manifest)
        intersection = sorted(train_shas & ref_shas)
        count = len(intersection)
        sampled = intersection[: min(count, 32)]
        result = {
            "status": "measured",
            "count": int(count),
            "reason": "exact_sha_overlap",
            "reference_id": str(ref_id),
            "positive_observations": {
                "train_dev_overlap_count": int(count),
                "sampled_members": sampled,
                "deciding_rule": f"sha_intersection={count}",
            },
        }
        # Preserve any keys the caller passed (e.g.
        # ``registered_sha_match='mismatch'``) so downstream code can
        # still see them.
        for k, v in reference_fact.items():
            if k not in result:
                result[k] = v
        return result

    # Legacy positional call.
    train_shas = _sha_set(train_manifest)
    ref_shas = _sha_set(reference_manifest)
    count = len(train_shas & ref_shas)
    return {
        "status": "measured",
        "count": int(count),
        "reason": "exact_sha_overlap",
        "reference_id": reference_id or "",
    }


__all__ = [
    "IMAGE_EXTENSIONS",
    "CACHE_SCHEMA_VERSION",
    "resolve_data_yaml",
    "build_manifest",
    "register_dataset_for_run",
    "build_reference_facts",
    "compute_exact_overlap",
    "expand_candidate_relationships",
    "iter_frozen_candidates",
    "attach_overlap_results",
]


# ---------------------------------------------------------------------------
# Candidate relationship expansion (single / ensemble / triggered_slice /
# two_stage) — pure read-only helper that maps a candidate_config into a
# list of (role, asset_id) pairs.
# ---------------------------------------------------------------------------


def expand_candidate_relationships(
        candidate_config: Mapping[str, Any],
        member_assets: Mapping[str, str],
) -> list[Any]:
    """Return a list of relationship rows for *candidate_config*.

    Two row shapes are emitted:

    * Tuple ``(role, asset_id | None)`` for role-bearing fields that
      resolved to an asset (or the ``qwen_verifier_config`` config-
      only marker). This preserves the legacy contract that existing
      callers depend on.
    * Dict ``{"missing_role_warning": {"role": <str>, "missing": True}}``
      for role-bearing fields that are absent in the candidate
      config. The function NEVER silently drops a missing role —
      every optional role slot is signalled via this dict so the
      audit can route the gap. The existing member tuple rows are
      still emitted alongside the warning when at least one role is
      present.

    * ``single`` / ``ensemble`` → ``("member", asset_id)`` for every
      member id listed in ``candidate_config["members"]``.
    * ``triggered_slice`` → ``("trigger_model", asset_id)`` +
      ``("slice_model", asset_id)`` + member tuples. Missing
      ``trigger_model`` → ``missing_role_warning={'role':
      'trigger_model', 'missing': True}``.
    * ``two_stage`` → ``("proposal_model", asset_id)`` for
      ``stage_one.proposal.model`` plus a config-only
      ``("qwen_verifier_config", None)`` marker for
      ``stage_two.qwen_verifier``. Missing ``stage_one`` →
      ``missing_role_warning={'role':'proposal_model','missing':True}``.
      Missing ``qwen_verifier`` →
      ``missing_role_warning={'role':'qwen_verifier_config','missing':True}``.
    """
    out: list[Any] = []
    mode = candidate_config.get("mode") or ""

    # Members — applies to every mode that declares a ``members`` list.
    members = candidate_config.get("members") or []
    if isinstance(members, list):
        for mid in members:
            if not isinstance(mid, str) or not mid:
                continue
            asset_id = member_assets.get(mid)
            if asset_id is None:
                continue
            out.append(("member", str(asset_id)))

    if mode == "triggered_slice":
        trigger = candidate_config.get("trigger_model")
        if isinstance(trigger, str) and trigger:
            asset_id = member_assets.get(trigger)
            if asset_id is not None:
                out.append(("trigger_model", str(asset_id)))
        else:
            # Missing trigger_model — attach the warning. Member
            # tuples (and slice_model if present) are still emitted.
            out.append({
                "missing_role_warning": {
                    "role": "trigger_model",
                    "missing": True,
                },
            })
        slice_ = candidate_config.get("slice_model")
        if isinstance(slice_, str) and slice_:
            asset_id = member_assets.get(slice_)
            if asset_id is not None:
                out.append(("slice_model", str(asset_id)))

    if mode == "two_stage":
        stage_one = candidate_config.get("stage_one") or {}
        proposal_emitted = False
        if isinstance(stage_one, Mapping):
            proposal = stage_one.get("proposal") or {}
            if isinstance(proposal, Mapping):
                proposal_member = proposal.get("model")
                if isinstance(proposal_member, str) and proposal_member:
                    asset_id = member_assets.get(proposal_member)
                    if asset_id is not None:
                        out.append(("proposal_model", str(asset_id)))
                        proposal_emitted = True
        if not proposal_emitted:
            out.append({
                "missing_role_warning": {
                    "role": "proposal_model",
                    "missing": True,
                },
            })
        # Qwen verifier is config-only: emit a marker so the audit
        # knows the verifier was declared, but no asset_id is
        # attached. Missing qwen_verifier → warning instead.
        stage_two = candidate_config.get("stage_two") or {}
        has_qwen = False
        if isinstance(stage_two, Mapping):
            qwen = stage_two.get("qwen_verifier")
            if isinstance(qwen, Mapping):
                has_qwen = True
            elif isinstance(qwen, str) and qwen:
                has_qwen = True
        if has_qwen:
            out.append(("qwen_verifier_config", None))
        else:
            out.append({
                "missing_role_warning": {
                    "role": "qwen_verifier_config",
                    "missing": True,
                },
            })

    return out


# ---------------------------------------------------------------------------
# Frozen candidate iteration — one candidate row per ``*.yaml`` file
# under a configs/frozen_candidates directory.
# ---------------------------------------------------------------------------


def _frozen_candidate_row(path: Path) -> dict[str, Any]:
    """Build a single frozen-candidate row for *path*.

    The row carries:

    * ``candidate_id`` — parsed from the YAML (fallback: stem of the
      file name).
    * ``config_sha256`` — sha256 of the YAML bytes (file-level; this
      is independent of the candidate's own composite_key).
    * ``source_path`` — forward-slash display spelling.
    * ``composite_key`` — sha256 of the canonical-JSON of the
      ``candidate_id`` + ``mode`` + ``members`` + ``threshold`` +
      ``fusion_rule`` fields.
    * ``snapshot_of_candidate_id=None`` — the lineage convention:
      frozen snapshots do NOT link back to a specific active
      candidate; the active candidate's own row has
      ``snapshot_of_candidate_id=None`` too, but its members differ.
    """
    text = path.read_bytes()
    file_sha = hashlib.sha256(text).hexdigest()
    display = _normalize_for_display(str(path))
    candidate_id = path.stem
    mode = ""
    members: list[str] = []
    threshold: Any = None
    fusion_rule: Any = None
    weights: list[Any] = []
    try:
        loaded = yaml.safe_load(text)
    except (yaml.YAMLError, UnicodeError):
        loaded = None
    if isinstance(loaded, Mapping):
        cid = loaded.get("candidate_id")
        if isinstance(cid, str) and cid:
            candidate_id = cid
        m = loaded.get("mode")
        if isinstance(m, str):
            mode = m
        raw_members = loaded.get("members")
        if isinstance(raw_members, list):
            members = [str(x) for x in raw_members if isinstance(x, (str, int))]
        if "threshold" in loaded:
            threshold = loaded.get("threshold")
        if "fusion_rule" in loaded:
            fusion_rule = loaded.get("fusion_rule")
        raw_weights = loaded.get("weights")
        if isinstance(raw_weights, list):
            weights = list(raw_weights)

    # composite_key includes the file-level config_sha256 plus the
    # weights list and the fusion_rule text — so two frozen YAMLs that
    # differ only in weights or only in fusion_rule text produce two
    # distinct keys. Sorted + '|' joined so the order in the YAML does
    # not change the key. The active candidate's composite_key uses
    # the loaded-dict payload only, so an identical-content frozen
    # yaml and the matching active candidate still produce two
    # distinct keys.
    from scripts.yolo_lineage.core import canonical_json_bytes

    sorted_members = sorted(members)
    sorted_weights = sorted(weights)
    composite_parts = [
        f"weights={sorted_weights}",
        f"fusion_rule={fusion_rule}",
        f"members={sorted_members}",
        f"mode={mode}",
        f"threshold={threshold}",
        f"config_sha256={file_sha}",
    ]
    composite_input = "|".join(sorted(composite_parts))
    composite_key = hashlib.sha256(
        canonical_json_bytes({"composite_key": composite_input})
    ).hexdigest()

    return {
        "candidate_id": candidate_id,
        "config_sha256": file_sha,
        "source_path": display,
        "composite_key": composite_key,
        "snapshot_of_candidate_id": None,
        "mode": mode,
        "members": members,
        "weights": weights,
        "threshold": threshold,
        "fusion_rule": fusion_rule,
    }


def iter_frozen_candidates(
        frozen_dir: Path | str,
        active_candidates: Mapping[str, str] | None = None,
) -> Iterable[dict[str, Any]]:
    """Yield one candidate row per ``*.yaml`` file under *frozen_dir*.

    The directory is treated as opaque: each ``*.yaml`` file produces
    exactly one row with ``config_sha256`` set. Non-YAML files (e.g.
    a README) are skipped. The iteration order is the sorted file
    name order so the output is deterministic.

    *active_candidates* is an optional mapping of
    ``{active_id: known_content_hash}``. When supplied, a frozen row
    whose ``config_sha256`` matches one of the known hashes has its
    ``snapshot_of_candidate_id`` set to that active id (the
    idempotency contract: a frozen snapshot is still its own row but
    is annotated with the active id it duplicates). When the mapping
    is ``None`` or empty the aliasing is a no-op and every row keeps
    ``snapshot_of_candidate_id=None``.
    """
    root = Path(frozen_dir)
    if not root.is_dir():
        return
    yaml_paths = sorted(
        p for p in root.iterdir()
        if p.is_file() and p.suffix.lower() == ".yaml"
    )
    alias_map: dict[str, str] = dict(active_candidates or {})
    for path in yaml_paths:
        row = _frozen_candidate_row(path)
        if alias_map:
            for active_id, known_hash in alias_map.items():
                if known_hash and row["config_sha256"] == known_hash:
                    row["snapshot_of_candidate_id"] = active_id
                    break
        yield row


# ---------------------------------------------------------------------------
# attach_overlap_results — consume ``reference_facts`` and a ``model``
# mapping, attach ``overlap_results`` keyed by reference_id.
# ---------------------------------------------------------------------------


def attach_overlap_results(
        model: Mapping[str, Any],
        reference_facts: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Return a shallow copy of *model* with ``overlap_results`` attached.

    For every record in *reference_facts* whose ``status`` is anything
    other than ``measured`` the audit records ``count=None`` and a
    sanitised status; the function never opens the underlying dev
    root. This is the consumer-side helper that the audit calls after
    :func:`build_reference_facts` so a model's overlap ledger is
    always derived from the same fact records the audit decided to
    build.
    """
    out: dict[str, Any] = dict(model)
    overlap: list[dict[str, Any]] = []
    for ref in reference_facts:
        if not isinstance(ref, Mapping):
            continue
        status = ref.get("status")
        count = ref.get("count")
        reason = ref.get("reason")
        ref_id = ref.get("reference_id") or ""
        record = {
            "reference_id": str(ref_id),
            "status": status,
            "count": count,
            "reason": reason,
        }
        overlap.append(record)
    out["overlap_results"] = overlap
    return out
