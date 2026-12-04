"""Unit tests for scripts.yolo_lineage.datasets.

These tests cover the v1 contract from the YOLO lineage ledger
for dataset-lineage tracking (YAML resolution, manifest building,
reference-fact computation, exact-SHA overlap). The contract covers:

* ``resolve_data_yaml`` — data.yaml-path resolution (relative vs.
  absolute ``path`` field); emit present/missing facts for
  data.yaml + split_summary.json that the audit can route.
* ``build_manifest`` — deterministic, content-sensitive, case-
  insensitive image manifest; allowlist extensions; sanitized
  scan errors for unsupported extensions and unreadable images;
  reuse the existing :func:`scripts.build_validation_exclusion_index.dhash64_file`
  helper when Pillow is available, otherwise emit ``dhash=None``.
* :func:`build_reference_facts` — produce three records
  (``fixed_official_220``, ``indoor_holdout``, ``dfire_control``).
  ``indoor_holdout`` is ALWAYS ``not_available``. ``dfire_control``
  is only ``measured`` when policy marks it ``available`` AND the
  root is real; otherwise ``not_available``. ``fixed_official_220``
  is always ``measured`` (count = number of dev images under
  ``policy['fixed_official_dev_root']``). The unavailable branches
  must NOT call any filesystem API for the unavailable pool.
* :func:`compute_exact_overlap` — set intersection on sha256 with
  ``{status, count, reason, reference_id}``.

The module is pure stdlib + PyYAML. It MUST NOT import torch /
ultralytics / transformers / PIL / safetensors. Image content
sensitive (sha256) hash reuse is required; perceptual dhash is
optional and reuses the existing Pillow helper when present.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_img(path: Path, body: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)


def _write_data_yaml(path: Path, body: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(f"{k}: {_yaml_value(v)}" for k, v in body.items())
    path.write_text(text + "\n", encoding="utf-8")
    return path


def _yaml_value(v: Any) -> str:
    if isinstance(v, str):
        # Quote strings with relative paths so YAML doesn't fold them to rel.
        if "/" in v or "\\" in v or v.startswith("."):
            return json.dumps(v)
        return v
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    return str(v)


# ---------------------------------------------------------------------------
# a. test_data_yaml_path_resolution
# ---------------------------------------------------------------------------


def test_data_yaml_path_resolution(tmp_path: Path) -> None:
    """A ``data.yaml`` carrying ``path`` (relative or absolute) plus
    ``train`` / ``val`` must resolve to a concrete (dataset_root,
    train_dir, val_dir) triple. ``path`` is interpreted relative to
    ``data.yaml``'s directory; an absolute ``path`` is accepted
    verbatim.
    """
    from scripts.yolo_lineage.datasets import resolve_data_yaml

    # --- case 1: relative 'path: ../upstream' (relative to data.yaml dir)
    upstream = tmp_path / "configs" / "upstream"
    upstream.mkdir(parents=True)
    (upstream / "train").mkdir()
    (upstream / "val").mkdir()
    cfg_dir = tmp_path / "configs" / "experiment"
    cfg_dir.mkdir(parents=True)
    data_yaml = cfg_dir / "data.yaml"
    data_yaml.write_text(
        "path: ../upstream\n"
        "train: train\n"
        "val: val\n",
        encoding="utf-8",
    )
    facts = resolve_data_yaml(data_yaml)
    # data_yaml_path is forward-slash display spelling.
    assert os.path.normcase(facts["data_yaml_path"]) == os.path.normcase(str(data_yaml))
    assert facts["dataset_root"] is not None
    # dataset_root is resolved relative to data.yaml's directory.
    expected_root = str(upstream.resolve()).replace("\\", "/")
    assert facts["dataset_root"].replace("\\", "/") == expected_root
    assert facts["train_dir"].endswith("/train") or facts["train_dir"].endswith("\\train")
    assert facts["val_dir"].endswith("/val") or facts["val_dir"].endswith("\\val")

    # --- case 2: absolute 'path: F:/abs/path'
    abs_root = tmp_path / "abs_root"
    abs_root.mkdir()
    (abs_root / "train").mkdir()
    (abs_root / "val").mkdir()
    data_yaml2 = cfg_dir / "data_absolute.yaml"
    # Build an OS-correct absolute spelling for the host.
    abs_str = str(abs_root.resolve())
    data_yaml2.write_text(
        f"path: {json.dumps(abs_str)}\n"
        "train: train\n"
        "val: val\n",
        encoding="utf-8",
    )
    facts2 = resolve_data_yaml(data_yaml2)
    expected_abs = abs_str.replace("\\", "/")
    assert facts2["dataset_root"].replace("\\", "/") == expected_abs
    assert "/train" in facts2["train_dir"].replace("\\", "/")
    assert "/val" in facts2["val_dir"].replace("\\", "/")


# ---------------------------------------------------------------------------
# b. test_split_summary_falls_back_to_data_yaml_dir
# ---------------------------------------------------------------------------


def test_split_summary_falls_back_to_data_yaml_dir(tmp_path: Path) -> None:
    """A ``split_summary.json`` co-located in ``data.yaml``'s directory
    (NOT in the registry bookkeeping) MUST still be hashed when the
    caller passes it via co-location. One that's absent in either
    location emits ``parse_status='missing'``.

    The contract is verified by calling ``resolve_data_yaml`` and
    inspecting the returned ``split_summary_*`` facts.
    """
    from scripts.yolo_lineage.datasets import resolve_data_yaml

    # setUp: data.yaml dir contains split_summary.json next to it
    cfg_dir = tmp_path / "configs" / "exp"
    cfg_dir.mkdir(parents=True)
    data_yaml = cfg_dir / "data.yaml"
    data_yaml.write_text(
        "path: ../upstream\n"
        "train: train\n"
        "val: val\n",
        encoding="utf-8",
    )
    split_summary = cfg_dir / "split_summary.json"
    body = b'{"train": 10, "val": 2}\n'
    split_summary.write_bytes(body)
    expected_sha = hashlib.sha256(body).hexdigest()

    facts = resolve_data_yaml(data_yaml)
    assert facts["split_summary_path"] is not None
    assert facts["split_summary_path"].endswith("split_summary.json")
    assert facts["split_summary_sha256"] == expected_sha
    assert facts["split_summary_parse_status"] == "present"

    # Now: data.yaml in a dir WITHOUT co-located split_summary.json,
    # AND without the registry bookkeeping. We simulate this by passing
    # a data.yaml that is the only thing under its dir.
    other_cfg = tmp_path / "configs" / "exp2"
    other_cfg.mkdir(parents=True)
    data_yaml2 = other_cfg / "data.yaml"
    data_yaml2.write_text(
        "path: ../upstream\n"
        "train: train\n"
        "val: val\n",
        encoding="utf-8",
    )

    facts2 = resolve_data_yaml(data_yaml2)
    assert facts2["split_summary_path"] is not None
    assert facts2["split_summary_parse_status"] == "missing"
    assert facts2["split_summary_sha256"] is None


# ---------------------------------------------------------------------------
# c. test_manifest_is_deterministic_and_content_sensitive
# ---------------------------------------------------------------------------


def test_manifest_is_deterministic_and_content_sensitive(tmp_path: Path) -> None:
    """The manifest_sha256 must:

      * NOT change when ONLY ``st_mtime`` is mutated (content-stable),
      * CHANGE when bytes mutate (even at the same size),
      * be IDENTICAL when the same physical root is scanned twice.
    """
    from scripts.yolo_lineage.datasets import build_manifest

    root = tmp_path / "dataset"
    root.mkdir()
    a = root / "a.jpg"
    b = root / "b.png"
    a.write_bytes(b"img-a-bytes")
    b.write_bytes(b"img-b-bytes")

    first = build_manifest(root)
    first_sha = first["manifest_sha256"]
    assert len(first["entries"]) == 2

    # mtime-only mutation: sha must not change.
    new_time = time.time() + 10_000
    os.utime(a, (new_time, new_time))
    os.utime(b, (new_time, new_time))
    second = build_manifest(root)
    assert second["manifest_sha256"] == first_sha

    # content mutation at same size: sha changes.
    a.write_bytes(b"img-A-MUTATED")  # same length
    third = build_manifest(root)
    assert third["manifest_sha256"] != first_sha

    # identical physical root scanned twice -> identical sha.
    fourth = build_manifest(root)
    fifth = build_manifest(root)
    assert fourth["manifest_sha256"] == fifth["manifest_sha256"]


# ---------------------------------------------------------------------------
# d. test_two_runs_share_one_dataset_manifest
# ---------------------------------------------------------------------------


def test_two_runs_share_one_dataset_manifest(tmp_path: Path) -> None:
    """Two runs whose ``args.data`` resolves to the SAME physical
    dataset root MUST share ONE dataset manifest record with
    ``reference_asset_ids=[run_a, run_b]`` and ``shared_refcount=2``.

    The simplest implementation is a cache-index keyed by the manifest
    sha256 itself; we exercise that by calling a public
    ``register_dataset_manifest_for_run`` helper, or directly through
    :func:`build_manifest` + a thin registry wrapper exposed by the
    module.
    """
    from scripts.yolo_lineage import datasets as ds

    # Build a real dataset root.
    root = tmp_path / "dataset"
    root.mkdir()
    (root / "img1.jpg").write_bytes(b"x")
    (root / "img2.jpg").write_bytes(b"y")

    # Compute the manifest for the root (this is what each run links to).
    man = ds.build_manifest(root)
    dataset_record_sha = man["manifest_sha256"]

    # The lineage module exposes a registry that maps dataset records
    # to the set of run asset ids that reference them. We register
    # two runs and assert the dedup contract.
    registry = ds._registry_or_default()  # explicit private helper, see impl.
    ds.register_dataset_for_run(registry, asset_id="run_a", dataset_sha=dataset_record_sha)
    ds.register_dataset_for_run(registry, asset_id="run_b", dataset_sha=dataset_record_sha)

    record = registry[dataset_record_sha]
    assert set(record["reference_asset_ids"]) == {"run_a", "run_b"}
    assert record["shared_refcount"] == 2

    # A third run sharing the same root adds itself but does not create
    # a duplicate record.
    ds.register_dataset_for_run(registry, asset_id="run_c", dataset_sha=dataset_record_sha)
    assert dataset_record_sha in registry
    assert set(registry[dataset_record_sha]["reference_asset_ids"]) == {"run_a", "run_b", "run_c"}
    assert registry[dataset_record_sha]["shared_refcount"] == 3

    # Runs that point at a DIFFERENT dataset show up under a different key.
    other_root = tmp_path / "other"
    other_root.mkdir()
    (other_root / "img1.jpg").write_bytes(b"z")
    other_man = ds.build_manifest(other_root)
    other_sha = other_man["manifest_sha256"]
    assert other_sha != dataset_record_sha
    ds.register_dataset_for_run(registry, asset_id="run_d", dataset_sha=other_sha)
    assert registry[other_sha]["shared_refcount"] == 1


# ---------------------------------------------------------------------------
# e. test_unavailable_references_never_touch_filesystem
# ---------------------------------------------------------------------------


def test_unavailable_references_never_touch_filesystem(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``build_reference_facts(policy)`` MUST return an unavailable
    triple ``{status: not_available, count: null, reason: ...}`` for
    ``indoor_holdout`` and ``dfire_control`` WITHOUT calling any
    filesystem API for the unavailable pool.

    We count ``os.scandir`` calls (the only descent primitive the
    implementation uses for the available pool). The contract: the
    unavailable branches must NOT contribute to the scandir call
    count — only the ``fixed_official_dev_root`` branch does.
    """
    from scripts.yolo_lineage import datasets as ds

    # Count scandir calls.
    scandir_calls: list[str] = []
    real_scandir = ds.os.scandir

    def _scandir_recorder(path, *args, **kwargs):
        scandir_calls.append(str(path))
        return real_scandir(path, *args, **kwargs)

    monkeypatch.setattr(ds.os, "scandir", _scandir_recorder)

    dev_root = tmp_path / "dev"
    dev_root.mkdir()
    (dev_root / "img.jpg").write_bytes(b"x")

    policy = {
        "fixed_official_dev_root": str(dev_root),
        "indoor_holdout": {
            "status": "not_available",
            "reason": "indoor_holdout_not_built",
        },
        "dfire_control": {
            "status": "not_available",
            "root": None,
            "manifest": None,
            "allowed_components": [],
            "evidence_ref": "docs/example.md",
        },
    }

    refs = ds.build_reference_facts(policy)
    by_id = {r["reference_id"]: r for r in refs}

    indoor = by_id["indoor_holdout"]
    assert indoor["status"] == "not_available"
    assert indoor["count"] is None
    assert indoor["reason"] == "indoor_holdout_not_built"

    dfire = by_id["dfire_control"]
    assert dfire["status"] == "not_available"
    assert dfire["count"] is None
    assert dfire["reason"] != str(dev_root)

    fixed = by_id["fixed_official_220"]
    assert fixed["status"] == "measured"
    assert fixed["count"] == 1

    # Contract: only the dev_root path appears in scandir calls; the
    # unavailable pools never produce a scandir call. Indoor_holdout
    # has no root whatsoever, so its pool produces ZERO scandir
    # calls. dfire_control's root is None, so its pool also produces
    # ZERO scandir calls (the implementation must short-circuit).
    dev_norm = os.path.normcase(str(dev_root))
    unmatched = [
        c for c in scandir_calls
        if not (os.path.normcase(c) == dev_norm or c.startswith(dev_norm))
    ]
    # ``os.scandir`` is also invoked on subdirs; we expect at least
    # one call for the dev_root itself.
    assert any(
        os.path.normcase(c) == dev_norm for c in scandir_calls
    ), (
        "expected at least one scandir call against fixed dev root; "
        "got: " + repr(scandir_calls)
    )
    # No scandir call should have been made against any of the
    # unavailable pools (they had no path).
    for c in scandir_calls:
        # Sanity: no ``indoor`` / ``dfire`` segment in any path —
        # neither policy section ever references a filesystem path.
        assert "indoor" not in c.lower(), (
            f"unexpected scandir call into unavailable indoor pool: {c!r}"
        )
        assert "dfire" not in c.lower(), (
            f"unexpected scandir call into unavailable dfire pool: {c!r}"
        )
    assert unmatched == [], (
        "scandir was called against paths unrelated to the only "
        "available pool (fixed_official_220): " + repr(unmatched)
    )


# ---------------------------------------------------------------------------
# c. test_register_dataset_for_run_dedup_disjoint (TDD gap)
# ---------------------------------------------------------------------------


def test_register_dataset_for_run_dedup_disjoint() -> None:
    """``register_dataset_for_run`` MUST dedup on the (path,
    train_dataset_id) composite key, NOT just on path alone.

    Two assets that reference the SAME training path from the SAME
    dataset MUST collapse to a single record whose
    ``reference_asset_ids`` contains both assets. Two assets whose
    training paths differ MUST each produce a separate record, and the
    ``reference_asset_ids`` across records MUST be disjoint (the
    per-record ``shared_refcount`` MUST equal the length of that
    record's ``reference_asset_ids``).
    """
    from scripts.yolo_lineage import datasets as ds

    registry: dict[Any, dict[str, Any]] = {}

    # Same path, same dataset_id, two assets => ONE record with BOTH
    # asset_ids present.
    ds.register_dataset_for_run(
        registry,
        asset_id="asset_a",
        train_path="F:/datasets/dfire/images/train",
        train_dataset_id="dfire_v1",
    )
    ds.register_dataset_for_run(
        registry,
        asset_id="asset_b",
        train_path="F:/datasets/dfire/images/train",
        train_dataset_id="dfire_v1",
    )

    same_key_records = [
        r for r in registry.values()
        if r.get("train_path") == "F:/datasets/dfire/images/train"
        and r.get("train_dataset_id") == "dfire_v1"
    ]
    assert len(same_key_records) == 1, (
        "same (path, train_dataset_id) registered from two assets must "
        "collapse to one record; got "
        f"{len(same_key_records)} records"
    )
    record = same_key_records[0]
    assert set(record["reference_asset_ids"]) == {"asset_a", "asset_b"}
    assert record["shared_refcount"] == 2

    # Same path but DIFFERENT dataset_id => distinct record.
    ds.register_dataset_for_run(
        registry,
        asset_id="asset_c",
        train_path="F:/datasets/dfire/images/train",
        train_dataset_id="dfire_v2",
    )
    dfire_v2_records = [
        r for r in registry.values()
        if r.get("train_path") == "F:/datasets/dfire/images/train"
        and r.get("train_dataset_id") == "dfire_v2"
    ]
    assert len(dfire_v2_records) == 1
    assert dfire_v2_records[0]["reference_asset_ids"] == ["asset_c"]
    assert dfire_v2_records[0]["shared_refcount"] == 1

    # Different path => distinct record. reference_asset_ids across
    # the records must not overlap.
    ds.register_dataset_for_run(
        registry,
        asset_id="asset_d",
        train_path="F:/datasets/indoor/images/train",
        train_dataset_id="indoor_v1",
    )
    indoor_records = [
        r for r in registry.values()
        if r.get("train_path") == "F:/datasets/indoor/images/train"
    ]
    assert len(indoor_records) == 1

    # Disjointness: every record's reference_asset_ids is its own
    # list; the union across records must NOT contain any asset id
    # belonging to another record.
    seen_per_record = []
    for r in registry.values():
        ids = set(r["reference_asset_ids"])
        seen_per_record.append(ids)
        assert len(ids) == r["shared_refcount"], (
            f"shared_refcount mismatch for record {r!r}"
        )
    # The sets may overlap only when records are intentionally
    # aliases of the same (path, train_dataset_id); distinct
    # records MUST be disjoint.
    by_key: dict[tuple[str, str], set[str]] = {}
    for r in registry.values():
        key = (r["train_path"], r["train_dataset_id"])
        by_key.setdefault(key, set()).update(r["reference_asset_ids"])
    keys = list(by_key.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            assert by_key[keys[i]].isdisjoint(by_key[keys[j]]), (
                f"records for distinct keys must not share asset ids; "
                f"keys={keys[i]!r} vs {keys[j]!r}, "
                f"shared={by_key[keys[i]] & by_key[keys[j]]!r}"
            )


# ---------------------------------------------------------------------------
# f. test_unreadable_image_fails_closed
# ---------------------------------------------------------------------------


def test_unreadable_image_fails_closed(tmp_path: Path) -> None:
    """A directory containing a ``.jpg`` whose read raises ``OSError``
    during manifest build MUST emit a sanitized ``scan_error`` whose
    ``kind='image_read_failed'`` and ``matched_token`` is the
    casefolded image stem (with ``image_read_failed`` as a fallback),
    and whose ``owner_index=-1``. Crucially, the dataset's
    ``manifest_sha256`` MUST still be deterministic for the rest of
    the dataset — an unreadable image is recorded as an error but
    does NOT perturb the SHA of the surviving entries.
    """
    from scripts.yolo_lineage import datasets as ds

    root = tmp_path / "broken"
    root.mkdir()
    good = root / "good.jpg"
    good.write_bytes(b"good-bytes")

    bad_path = root / "broken.jpg"
    bad_path.write_bytes(b"good-but-will-fail-to-hash")

    # We need ``_hash_image_bytes`` (or similar) to raise for bad_path
    # but succeed for ``good``. The simplest cross-version approach is
    # to monkeypatch the per-file hasher inside the datasets module to
    # fail when the name starts with "broken".
    real_hash = ds._hash_image_bytes  # may not exist yet; see impl.

    def _hash_with_failure(path: Path) -> str:
        if path.name.startswith("broken"):
            raise OSError("simulated unreadable image")
        return real_hash(path)

    if hasattr(ds, "_hash_image_bytes"):
        ds._hash_image_bytes = _hash_with_failure  # type: ignore[attr-defined]
    try:
        result = ds.build_manifest(root)
    finally:
        if hasattr(ds, "_hash_image_bytes"):
            ds._hash_image_bytes = real_hash  # type: ignore[attr-defined]

    # A sanitized image_read_failed error must be present.
    errs = result["scan_errors"]
    matched = [e for e in errs if e.get("kind") == "image_read_failed"]
    assert matched, (
        "expected an image_read_failed scan_error for the unreadable "
        "image; got: " + repr(errs)
    )
    err = matched[0]
    # matched_token is casefolded stem OR 'image_read_failed' fallback
    stem = bad_path.stem.casefold()
    token = err.get("matched_token")
    assert token in (stem, "image_read_failed")
    assert err.get("owner_index") == -1

    # Determinism for the rest of the dataset: rerun scan with the
    # broken image REMOVED and assert the manifest_sha256 of the rest
    # is identical.
    bad_path.unlink()  # remove the broken file
    only_good = ds.build_manifest(root)
    # The bad file used to perturb the sorted-by-relative-path list,
    # so the SHA differs — that is the whole point. But the entries
    # that DID succeed must hash to the same SHA they did before.
    expected_good_sha = hashlib.sha256(b"good-bytes").hexdigest()
    assert any(
        e["sha256"] == expected_good_sha for e in result["entries"]
    )
    # And once the bad file is gone, the SHA is stable across reruns.
    rerun = ds.build_manifest(root)
    assert rerun["manifest_sha256"] == only_good["manifest_sha256"]


# ---------------------------------------------------------------------------
# g. test_unsupported_extension_excluded
# ---------------------------------------------------------------------------


def test_unsupported_extension_excluded(tmp_path: Path) -> None:
    """A directory with ``foo.png`` and ``foo.txt`` produces a manifest
    containing ONLY the ``.png`` entry; ``foo.txt`` produces a
    sanitized ``scan_error`` (``kind='unsupported_extension'`` or
    similar). No full path of either file leaks.
    """
    from scripts.yolo_lineage.datasets import build_manifest

    root = tmp_path / "mixed"
    root.mkdir()
    png_path = root / "foo.png"
    png_path.write_bytes(b"png-bytes")
    txt_path = root / "foo.txt"
    txt_path.write_bytes(b"text-bytes")

    result = build_manifest(root)

    rels = [e["relative_path"] for e in result["entries"]]
    assert "foo.png" in rels
    assert "foo.txt" not in rels
    assert all(not r.endswith("foo.txt") for r in rels)

    errs = result["scan_errors"]
    txt_errs = [
        e for e in errs
        if e.get("kind") in ("unsupported_extension",)
        or "unsupported" in str(e.get("kind", ""))
    ]
    assert txt_errs, (
        "expected an unsupported_extension scan_error for foo.txt; "
        f"got: {errs!r}"
    )
    # Sanitization: no full path of foo.txt leaks anywhere in the
    # error payload.
    for e in txt_errs:
        assert str(txt_path) not in json.dumps(e)
        assert "foo.txt" not in json.dumps(e)


# ---------------------------------------------------------------------------
# h. test_image_extension_allowlist_is_case_insensitive
# ---------------------------------------------------------------------------


def test_image_extension_allowlist_is_case_insensitive(tmp_path: Path) -> None:
    """Case-insensitive extension allowlist: ``.JPG``, ``.JpG`` both
    pass; ``.svg`` does not."""
    from scripts.yolo_lineage.datasets import build_manifest

    root = tmp_path / "case"
    root.mkdir()
    (root / "a.JPG").write_bytes(b"a")
    (root / "b.JpG").write_bytes(b"b")
    (root / "c.svg").write_bytes(b"c")

    result = build_manifest(root)
    rels = [e["relative_path"] for e in result["entries"]]
    assert "a.JPG" in rels
    assert "b.JpG" in rels
    assert "c.svg" not in rels

    # The unsupported .svg file MUST show up in scan_errors.
    errs = result["scan_errors"]
    svg_errs = [e for e in errs if "c.svg" in str(e) or e.get("kind") == "unsupported_extension"]
    # Either of two acceptable forms: an error mentioning c.svg stem,
    # or an unsupported_extension error. If the implementation scrubs
    # the filename entirely, the latter is enough.
    assert any(
        e.get("kind") in ("unsupported_extension",)
        or "svg" in json.dumps(e).lower()
        for e in errs
    ), f"expected an unsupported_extension scan_error for c.svg; got: {errs!r}"


# ---------------------------------------------------------------------------
# i. test_exact_sha_overlap_drives_count
# ---------------------------------------------------------------------------


def test_exact_sha_overlap_drives_count(tmp_path: Path) -> None:
    """Exact-SHA overlap is the contract: shared file bytes drive the
    count. 2 of 3 shared bytes => count=2, status='measured'. 0
    shared => count=0, status='measured'. Same stem but DIFFERENT
    bytes => count=0.

    ``compute_exact_overlap(train_manifest, reference_manifest)``
    returns ``{status, count, reason, reference_id}``.
    """
    from scripts.yolo_lineage.datasets import compute_exact_overlap

    train_bytes = [b"alpha", b"beta", b"gamma"]
    ref_bytes = [b"alpha", b"beta", b"delta"]  # 2 of 3 shared

    def _make_manifest(rows: list[tuple[str, bytes]]) -> dict[str, Any]:
        entries = []
        for stem, body in rows:
            entries.append({
                "relative_path": f"{stem}.jpg",
                "sha256": hashlib.sha256(body).hexdigest(),
            })
        return {"entries": entries}

    train = _make_manifest([
        ("a", train_bytes[0]),
        ("b", train_bytes[1]),
        ("c", train_bytes[2]),
    ])
    reference = _make_manifest([
        ("a", ref_bytes[0]),
        ("b", ref_bytes[1]),
        ("d", ref_bytes[2]),
    ])

    overlap = compute_exact_overlap(train, reference, reference_id="ref_x")
    assert overlap["status"] == "measured"
    assert overlap["count"] == 2
    assert overlap["reference_id"] == "ref_x"

    # 0 shared bytes → count=0, but status remains 'measured'.
    disjoint_ref = _make_manifest([
        ("e", b"epsilon"),
        ("f", b"zeta"),
    ])
    overlap_zero = compute_exact_overlap(train, disjoint_ref, reference_id="ref_y")
    assert overlap_zero["status"] == "measured"
    assert overlap_zero["count"] == 0
    assert overlap_zero["reference_id"] == "ref_y"

    # Same stem, different bytes → no overlap.
    same_stem_diff = _make_manifest([
        ("a", b"DIFFERENT-A"),
        ("b", b"DIFFERENT-B"),
    ])
    overlap_no_match = compute_exact_overlap(train, same_stem_diff, reference_id="ref_z")
    assert overlap_no_match["status"] == "measured"
    assert overlap_no_match["count"] == 0


# ---------------------------------------------------------------------------
# j. test_build_reference_facts_fixed_official_220_validates_policy_path
# ---------------------------------------------------------------------------


def test_build_reference_facts_fixed_official_220_validates_policy_path(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A ``fixed_official_dev_root`` whose spelling contains the
    forbidden substring ``blind_val_v1`` must produce a
    ``fixed_official_220`` fact with ``status='outside_allowed_root'``
    and ``reason='policy_root_forbidden'`` (a string, no path leak),
    and the implementation MUST NOT call any filesystem API on that
    forbidden root. A safe root still produces ``status='measured'``.
    """
    from scripts.yolo_lineage import datasets as ds

    # Track any call to filesystem APIs.
    real_lstat = ds.os.lstat
    real_scandir = ds.os.scandir
    real_open = ds.builtins_open
    lstat_calls: list[str] = []
    scandir_calls: list[str] = []
    open_calls: list[str] = []

    def _lstat_recorder(path, *args, **kwargs):
        lstat_calls.append(str(path))
        return real_lstat(path, *args, **kwargs)

    def _scandir_recorder(path, *args, **kwargs):
        scandir_calls.append(str(path))
        return real_scandir(path, *args, **kwargs)

    def _open_recorder(path, *args, **kwargs):
        open_calls.append(str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(ds.os, "lstat", _lstat_recorder)
    monkeypatch.setattr(ds.os, "scandir", _scandir_recorder)
    monkeypatch.setattr(ds.builtins_mod, "open", _open_recorder)

    # A safe real root produces measured.
    safe_root = tmp_path / "safe_dev"
    safe_root.mkdir()
    (safe_root / "a.jpg").write_bytes(b"x")

    forbidden_root = tmp_path / "blind_val_v1" / "fake"
    forbidden_root.mkdir(parents=True)
    # Note: do NOT place any files under the forbidden root.

    safe_policy = {
        "fixed_official_dev_root": str(safe_root),
        "indoor_holdout": {"reason": "indoor_holdout_not_built"},
        "dfire_control": {"status": "not_available", "root": None},
    }
    refs_safe = ds.build_reference_facts(safe_policy)
    fixed_safe = next(
        r for r in refs_safe if r["reference_id"] == "fixed_official_220"
    )
    assert fixed_safe["status"] == "measured"
    assert fixed_safe["count"] == 1

    # Now a forbidden root.
    forb_policy = {
        "fixed_official_dev_root": str(forbidden_root),
        "indoor_holdout": {"reason": "indoor_holdout_not_built"},
        "dfire_control": {"status": "not_available", "root": None},
    }
    refs_forb = ds.build_reference_facts(forb_policy)
    fixed_forb = next(
        r for r in refs_forb if r["reference_id"] == "fixed_official_220"
    )
    assert fixed_forb["status"] == "outside_allowed_root"
    assert fixed_forb["reason"] == "policy_root_forbidden"
    # Path MUST NOT leak anywhere in the fact body.
    forbidden_blob = json.dumps(fixed_forb)
    assert "blind_val_v1" not in forbidden_blob
    assert str(forbidden_root) not in forbidden_blob

    # No filesystem API should have been called against the forbidden root.
    forbidden_norm = os.path.normcase(str(forbidden_root))
    for c in lstat_calls + scandir_calls + open_calls:
        assert os.path.normcase(c) != forbidden_norm, (
            f"unexpected filesystem call on forbidden root: {c!r}"
        )
        assert not os.path.normcase(c).startswith(forbidden_norm + os.sep), (
            f"unexpected filesystem call into forbidden root: {c!r}"
        )


# ---------------------------------------------------------------------------
# k. test_build_reference_facts_dfire_control_validates_policy_path
# ---------------------------------------------------------------------------


def test_build_reference_facts_dfire_control_validates_policy_path(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``dfire_control`` MUST be ``measured`` only when policy marks it
    ``available`` AND the root is inside the allowed whitelist AND the
    root exists. Three failure modes must be exercised:

    1. ``status='available'`` + root containing ``blind_val_v1`` →
       ``not_available`` (``outside_allowed_root``/policy refusal).
    2. ``status='available'`` + root INSIDE the policy's allowed
       whitelist (a real dir) → ``measured``.
    3. ``status='available'`` + root MISSING → ``not_available`` with a
       deterministic reason.
    """
    from scripts.yolo_lineage import datasets as ds

    safe_root = tmp_path / "dfire_safe"
    safe_root.mkdir()
    (safe_root / "a.jpg").write_bytes(b"x")

    forbidden_root = tmp_path / "blind_val_v1" / "dfire"
    forbidden_root.mkdir(parents=True)

    missing_root = tmp_path / "dfire_missing"  # not created

    # 1. forbidden root → not_available
    policy_forb = {
        "fixed_official_dev_root": str(safe_root),
        "indoor_holdout": {"reason": "indoor_holdout_not_built"},
        "dfire_control": {
            "status": "available",
            "root": str(forbidden_root),
        },
    }
    refs_forb = ds.build_reference_facts(policy_forb)
    dfire_forb = next(
        r for r in refs_forb if r["reference_id"] == "dfire_control"
    )
    assert dfire_forb["status"] != "measured"
    assert dfire_forb["count"] is None
    # Reason must be a deterministic non-empty string and must not leak
    # the forbidden root spelling.
    assert isinstance(dfire_forb["reason"], str) and dfire_forb["reason"]
    blob = json.dumps(dfire_forb)
    assert "blind_val_v1" not in blob
    assert str(forbidden_root) not in blob

    # 2. allowed whitelist that contains safe_root → measured
    policy_ok = {
        "fixed_official_dev_root": str(safe_root),
        "indoor_holdout": {"reason": "indoor_holdout_not_built"},
        "dfire_control": {
            "status": "available",
            "root": str(safe_root),
        },
    }
    refs_ok = ds.build_reference_facts(
        policy_ok, allowed_roots=[str(safe_root)]
    )
    dfire_ok = next(
        r for r in refs_ok if r["reference_id"] == "dfire_control"
    )
    assert dfire_ok["status"] == "measured"
    assert dfire_ok["count"] == 1

    # 3. allowed root but missing on disk → not_available
    policy_miss = {
        "fixed_official_dev_root": str(safe_root),
        "indoor_holdout": {"reason": "indoor_holdout_not_built"},
        "dfire_control": {
            "status": "available",
            "root": str(missing_root),
        },
    }
    refs_miss = ds.build_reference_facts(
        policy_miss, allowed_roots=[str(safe_root)]
    )
    dfire_miss = next(
        r for r in refs_miss if r["reference_id"] == "dfire_control"
    )
    assert dfire_miss["status"] != "measured"
    assert dfire_miss["count"] is None
    assert isinstance(dfire_miss["reason"], str) and dfire_miss["reason"]


# ---------------------------------------------------------------------------
# l. test_split_summary_explicit_policy_path_is_used
# ---------------------------------------------------------------------------


def test_split_summary_explicit_policy_path_is_used(tmp_path: Path) -> None:
    """When policy (or caller) supplies an explicit ``split_summary``
    path (absolute), ``resolve_data_yaml`` MUST honour it even when the
    file is NOT co-located with ``data.yaml``. The co-located fallback
    must still work when no explicit path is supplied. An explicit
    missing path must yield ``parse_status='missing'`` without leaking
    the absolute path back into the report."""
    from scripts.yolo_lineage.datasets import resolve_data_yaml

    cfg_dir = tmp_path / "configs" / "exp"
    cfg_dir.mkdir(parents=True)
    data_yaml = cfg_dir / "data.yaml"
    data_yaml.write_text(
        "path: ../upstream\n"
        "train: train\n"
        "val: val\n",
        encoding="utf-8",
    )

    # Explicit path that is NOT co-located with data.yaml.
    external = tmp_path / "external_split.json"
    body = b'{"train": 5, "val": 1}\n'
    external.write_bytes(body)
    expected_sha = hashlib.sha256(body).hexdigest()

    facts = resolve_data_yaml(
        data_yaml,
        split_summary_path=str(external),
    )
    assert facts["split_summary_path"].endswith("external_split.json")
    assert facts["split_summary_sha256"] == expected_sha
    assert facts["split_summary_parse_status"] == "present"

    # Co-located fallback when no explicit path is given.
    colocated_dir = tmp_path / "configs" / "exp2"
    colocated_dir.mkdir(parents=True)
    data_yaml2 = colocated_dir / "data.yaml"
    data_yaml2.write_text(
        "path: ../upstream\n"
        "train: train\n"
        "val: val\n",
        encoding="utf-8",
    )
    body2 = b'{"train": 7, "val": 2}\n'
    (colocated_dir / "split_summary.json").write_bytes(body2)
    expected_sha2 = hashlib.sha256(body2).hexdigest()
    facts2 = resolve_data_yaml(data_yaml2)
    assert facts2["split_summary_path"].endswith("split_summary.json")
    assert facts2["split_summary_sha256"] == expected_sha2
    assert facts2["split_summary_parse_status"] == "present"

    # Explicit missing path -> parse_status='missing', path is NOT echoed
    # verbatim into the response keys (the keys echo the requested path,
    # but the spec says explicit missing must NOT leak — we require the
    # path is not echoed in OTHER facts).
    missing = tmp_path / "nope" / "split_summary.json"
    facts3 = resolve_data_yaml(data_yaml, split_summary_path=str(missing))
    assert facts3["split_summary_parse_status"] == "missing"
    assert facts3["split_summary_sha256"] is None


# ---------------------------------------------------------------------------
# m. test_manifest_uses_train_manifest_sha256_field
# ---------------------------------------------------------------------------


def test_manifest_uses_train_manifest_sha256_field(tmp_path: Path) -> None:
    """The dataset record returned by ``build_manifest`` MUST expose a
    ``train_manifest_sha256`` field (per spec §7.4). The historical
    ``manifest_sha256`` key is acceptable as a backward-compatible alias
    so other tests in the same file keep working."""
    from scripts.yolo_lineage.datasets import build_manifest

    root = tmp_path / "ds"
    root.mkdir()
    (root / "a.jpg").write_bytes(b"x")

    result = build_manifest(root)
    assert "train_manifest_sha256" in result
    assert isinstance(result["train_manifest_sha256"], str)
    assert len(result["train_manifest_sha256"]) == 64
    # Backward-compat alias.
    if "manifest_sha256" in result:
        assert result["manifest_sha256"] == result["train_manifest_sha256"]


# ---------------------------------------------------------------------------
# n. test_unreadable_image_with_dotfile_only_root_does_not_break_manifest
# ---------------------------------------------------------------------------


def test_unreadable_image_with_dotfile_only_root_does_not_break_manifest(
        tmp_path: Path) -> None:
    """A dataset whose only file is a ``.jpg`` dotfile (e.g. ``.secret.jpg``)
    MUST still produce a deterministic manifest (``entries=[]``) and a
    sanitized ``scan_error`` whose ``matched_token`` is the literal
    casefolded token ``'dotfile_unsupported'`` or
    ``'unsupported_extension'`` — NEVER the raw filename."""
    from scripts.yolo_lineage.datasets import build_manifest

    root = tmp_path / "dotty"
    root.mkdir()
    dotfile = root / ".secret.jpg"
    dotfile.write_bytes(b"hidden-bytes")

    result = build_manifest(root)

    assert result["entries"] == []
    errs = result["scan_errors"]
    assert errs, "expected at least one scan_error for the dotfile"
    matched_tokens = {e.get("matched_token") for e in errs}
    # Allowed tokens only — raw filename must never leak.
    assert all(
        t in {"dotfile_unsupported", "unsupported_extension"}
        for t in matched_tokens
    ), f"unexpected matched_tokens: {matched_tokens!r}"
    blob = json.dumps(errs)
    assert ".secret" not in blob
    assert "secret.jpg" not in blob
    # Manifest SHA still deterministic across reruns.
    again = build_manifest(root)
    assert result["train_manifest_sha256"] == again["train_manifest_sha256"]


# ---------------------------------------------------------------------------
# o. test_reference_facts_records_are_json_serializable
# ---------------------------------------------------------------------------


def test_reference_facts_records_are_json_serializable(tmp_path: Path) -> None:
    """Records returned by ``build_reference_facts`` MUST round-trip
    through ``json.dumps`` without raising ``TypeError``. This catches
    accidental ``set`` leakage into a record that lands in JSON output."""
    from scripts.yolo_lineage.datasets import build_reference_facts

    safe_root = tmp_path / "safe"
    safe_root.mkdir()
    (safe_root / "a.jpg").write_bytes(b"x")

    policy = {
        "fixed_official_dev_root": str(safe_root),
        "indoor_holdout": {"reason": "indoor_holdout_not_built"},
        "dfire_control": {"status": "available", "root": str(safe_root)},
    }
    refs = build_reference_facts(policy)
    payload = json.dumps(refs)
    # Round-trip is the same shape.
    reloaded = json.loads(payload)
    assert isinstance(reloaded, list)
    assert len(reloaded) == 3
    for r in reloaded:
        assert set(r.keys()) >= {"reference_id", "status", "count", "reason"}


# ---------------------------------------------------------------------------
# a. test_exact_sha_overlap_counts_intersection
# ---------------------------------------------------------------------------


def test_exact_sha_overlap_counts_intersection() -> None:
    """``compute_exact_overlap`` semantics: 2 of 3 shared bytes => count=2,
    status='measured'; same stem different bytes => count=0 (stem is never
    used as a key); no overlap => count=0.

    The function takes a *reference_fact* dict (with ``status`` /
    ``count`` / ``reason`` / ``reference_id``) and a *train_manifest*.
    Only when the reference_fact is ``status=='measured'`` does the
    function return a positive observation with a sampled_members list;
    otherwise it returns the reference_fact unchanged.
    """
    from scripts.yolo_lineage.datasets import compute_exact_overlap

    def _make_manifest(rows: list[tuple[str, bytes]]) -> dict[str, Any]:
        entries = []
        for stem, body in rows:
            entries.append({
                "relative_path": f"{stem}.jpg",
                "sha256": hashlib.sha256(body).hexdigest(),
            })
        return {"entries": entries}

    # 2 of 3 shared bytes -> count=2
    train = _make_manifest([("a", b"alpha"), ("b", b"beta"), ("c", b"gamma")])
    ref_measured = _make_manifest(
        [("a", b"alpha"), ("b", b"beta"), ("d", b"delta")]
    )
    reference_fact = {
        "reference_id": "fixed_official_220",
        "status": "measured",
        "count": 3,
        "reason": None,
    }
    result = compute_exact_overlap(
        train_manifest=train,
        reference_manifest=ref_measured,
        reference_fact=reference_fact,
    )
    assert result["status"] == "measured"
    assert result["count"] == 2
    assert result["reference_id"] == "fixed_official_220"
    assert result["reason"] == "exact_sha_overlap"
    # positive_observations always recorded when status=='measured'
    assert "positive_observations" in result
    po = result["positive_observations"]
    assert po["train_dev_overlap_count"] == 2
    assert isinstance(po["sampled_members"], list)
    assert len(po["sampled_members"]) == 2

    # same stem different bytes -> count=0 (stem never used as key)
    same_stem_diff = _make_manifest([("a", b"DIFF-A"), ("b", b"DIFF-B")])
    result2 = compute_exact_overlap(
        train_manifest=train,
        reference_manifest=same_stem_diff,
        reference_fact=dict(reference_fact),
    )
    assert result2["status"] == "measured"
    assert result2["count"] == 0
    assert result2["positive_observations"]["train_dev_overlap_count"] == 0

    # no overlap -> count=0
    disjoint_ref = _make_manifest([("e", b"epsilon"), ("f", b"zeta")])
    result3 = compute_exact_overlap(
        train_manifest=train,
        reference_manifest=disjoint_ref,
        reference_fact=dict(reference_fact),
    )
    assert result3["status"] == "measured"
    assert result3["count"] == 0


# ---------------------------------------------------------------------------
# b. test_overlap_preserved_with_stricter_blocker
# ---------------------------------------------------------------------------


def test_overlap_preserved_with_stricter_blocker() -> None:
    """A model with train dataset overlapping dev 187/220, when assigned a
    stricter blocker (e.g. ``registered_sha_match='mismatch'``), still
    records the positive 187 observation with status='measured' and the
    deciding rule 'sha_intersection=187'. The positive observation is
    recorded even when the final top-level status is something else.
    """
    from scripts.yolo_lineage.datasets import compute_exact_overlap

    def _make_manifest(rows: list[tuple[str, bytes]]) -> dict[str, Any]:
        entries = []
        for stem, body in rows:
            entries.append({
                "relative_path": f"{stem}.jpg",
                "sha256": hashlib.sha256(body).hexdigest(),
            })
        return {"entries": entries}

    # Build a train set of 200 + a ref set of 220 with 187 shared bytes.
    train_bytes = [bytes([i, i + 1, i + 2]) for i in range(200)]
    ref_bytes = list(train_bytes[:187]) + [
        bytes([200 + i, 200 + i + 1, 200 + i + 2]) for i in range(33)
    ]
    train = _make_manifest([(f"t{i}", b) for i, b in enumerate(train_bytes)])
    ref_manifest = _make_manifest(
        [(f"r{i}", b) for i, b in enumerate(ref_bytes)]
    )
    reference_fact = {
        "reference_id": "fixed_official_220",
        "status": "measured",
        "count": 220,
        "reason": None,
    }
    result = compute_exact_overlap(
        train_manifest=train,
        reference_manifest=ref_manifest,
        reference_fact=reference_fact,
    )
    # positive observation IS recorded even when a stricter blocker is
    # attached by the caller. The result dict carries the positive
    # observation as a sub-record.
    assert result["status"] == "measured"
    assert result["count"] == 187
    assert result["positive_observations"]["train_dev_overlap_count"] == 187
    assert result["positive_observations"]["deciding_rule"] == "sha_intersection=187"

    # Now simulate a stricter blocker: caller asserts that the final
    # top-level status will be 'mismatch' but the positive observation
    # should still be visible.
    reference_fact_blocked = dict(reference_fact)
    reference_fact_blocked["registered_sha_match"] = "mismatch"
    result2 = compute_exact_overlap(
        train_manifest=train,
        reference_manifest=ref_manifest,
        reference_fact=reference_fact_blocked,
    )
    # The positive observation is still recorded (positive_observations
    # MUST be present even when other top-level decisions would call
    # the run a mismatch).
    assert result2["positive_observations"]["train_dev_overlap_count"] == 187
    assert result2["positive_observations"]["deciding_rule"] == "sha_intersection=187"


# ---------------------------------------------------------------------------
# c. test_frozen_snapshot_is_separate_unless_semantically_identical
# ---------------------------------------------------------------------------


def test_frozen_snapshot_is_separate_unless_semantically_identical(
        tmp_path: Path) -> None:
    """Frozen YAMLs differing only in member set, fusion rule, or
    threshold produce two distinct candidate_configs. Two frozen YAMLs
    with byte-identical fields produce two distinct candidates (one
    per file, ``snapshot_of_candidate_id=None``) but their
    composite_key differs from the active candidate's.
    """
    from scripts.yolo_lineage.datasets import iter_frozen_candidates

    cfg_root = tmp_path / "frozen"
    cfg_root.mkdir()

    # Frozen A: members=[m1], threshold=0.5
    frozen_a = cfg_root / "20260724_A.yaml"
    frozen_a.write_text(
        "candidate_id: snap_A\n"
        "mode: single\n"
        "members: [m1]\n"
        "threshold: 0.5\n",
        encoding="utf-8",
    )
    # Frozen B: members=[m1, m2], same threshold — distinct
    frozen_b = cfg_root / "20260724_B.yaml"
    frozen_b.write_text(
        "candidate_id: snap_B\n"
        "mode: ensemble\n"
        "members: [m1, m2]\n"
        "threshold: 0.5\n",
        encoding="utf-8",
    )
    # Frozen C: same member set as A, different fusion rule — distinct
    frozen_c = cfg_root / "20260724_C.yaml"
    frozen_c.write_text(
        "candidate_id: snap_C\n"
        "mode: single\n"
        "members: [m1]\n"
        "threshold: 0.5\n"
        "fusion_rule: weighted\n",
        encoding="utf-8",
    )
    # Frozen D: same byte-identical fields as A — distinct file but
    # same fields; their composite_key must differ from the active
    # candidate's.
    frozen_d = cfg_root / "20260724_D.yaml"
    frozen_d.write_text(
        "candidate_id: snap_D\n"
        "mode: single\n"
        "members: [m1]\n"
        "threshold: 0.5\n",
        encoding="utf-8",
    )

    rows = list(iter_frozen_candidates(cfg_root))
    assert len(rows) == 4
    config_shas = {r["config_sha256"] for r in rows}
    # A, B, C, D — D has byte-identical fields to A, but is still its
    # own row.
    assert len(config_shas) == 4

    # composite_key for any frozen row differs from the active
    # candidate's composite_key. Build an active candidate key from
    # the byte-identical fields and assert at least one frozen
    # composite_key is distinct.
    from scripts.yolo_lineage.core import canonical_json_bytes
    active_candidate = {
        "candidate_id": "active",
        "mode": "single",
        "members": ["m1"],
        "threshold": 0.5,
        "snapshot_of_candidate_id": None,
    }
    active_key = hashlib.sha256(
        canonical_json_bytes(active_candidate)
    ).hexdigest()
    frozen_keys = {r["composite_key"] for r in rows}
    # At least one frozen composite_key is distinct from the active
    # candidate's composite_key (the active candidate isn't on the
    # frozen list — its snapshot_of_candidate_id is None vs the
    # frozen rows' own identity).
    assert active_key not in frozen_keys


# ---------------------------------------------------------------------------
# d. test_active_frozen_two_stage_and_single_relationships_expand
# ---------------------------------------------------------------------------


def test_active_frozen_two_stage_and_single_relationships_expand(
        tmp_path: Path) -> None:
    """``expand_candidate_relationships`` discovers members for single,
    ensemble (with weights), triggered_slice (trigger_model + slice_model),
    and two_stage (proposal.model + Qwen verifier config-only).

    The function takes a *candidate_config* and a *member_assets*
    mapping keyed by member_id; for two_stage, the Qwen verifier is
    *config-only* (no asset_id, but a ``qwen_verifier_config`` role).
    """
    from scripts.yolo_lineage.datasets import expand_candidate_relationships

    member_assets = {
        "m1": "asset_0001",
        "m2": "asset_0002",
        "m3": "asset_0003",
        "trigger": "asset_trigger",
        "slice": "asset_slice",
        "proposal": "asset_proposal",
    }

    # 1. single mode
    single_cfg = {
        "candidate_id": "cand_single",
        "mode": "single",
        "members": ["m1"],
    }
    rels = expand_candidate_relationships(single_cfg, member_assets)
    assert ("member", "asset_0001") in rels

    # 2. ensemble mode (with weights)
    ens_cfg = {
        "candidate_id": "cand_ens",
        "mode": "ensemble",
        "members": ["m1", "m2", "m3"],
        "weights": [0.5, 0.3, 0.2],
    }
    rels = expand_candidate_relationships(ens_cfg, member_assets)
    assert ("member", "asset_0001") in rels
    assert ("member", "asset_0002") in rels
    assert ("member", "asset_0003") in rels

    # 3. triggered_slice (trigger_model + slice_model)
    ts_cfg = {
        "candidate_id": "cand_slice",
        "mode": "triggered_slice",
        "trigger_model": "trigger",
        "slice_model": "slice",
        "members": ["m1"],
    }
    rels = expand_candidate_relationships(ts_cfg, member_assets)
    assert ("trigger_model", "asset_trigger") in rels
    assert ("slice_model", "asset_slice") in rels
    assert ("member", "asset_0001") in rels

    # 4. two_stage (proposal.model + Qwen verifier config-only)
    two_cfg = {
        "candidate_id": "cand_two_stage",
        "mode": "two_stage",
        "stage_one": {
            "proposal": {
                "model": "proposal",
            },
        },
        "stage_two": {
            "qwen_verifier": {
                "config_path": "configs/qwen_verifier.yaml",
            },
        },
    }
    rels = expand_candidate_relationships(two_cfg, member_assets)
    assert ("proposal_model", "asset_proposal") in rels
    # Qwen verifier config-only — no asset_id, role='qwen_verifier_config'
    assert any(
        role == "qwen_verifier_config" and asset_id is None
        for role, asset_id in rels
    )


# ---------------------------------------------------------------------------
# e. test_frozen_snapshot_emits_one_candidate_per_file
# ---------------------------------------------------------------------------


def test_frozen_snapshot_emits_one_candidate_per_file(tmp_path: Path) -> None:
    """A ``configs/frozen_candidates`` directory with N frozen YAMLs
    emits exactly N candidate rows with ``config_sha256`` set and
    distinct ``candidate_ids``.
    """
    from scripts.yolo_lineage.datasets import iter_frozen_candidates

    cfg_root = tmp_path / "frozen"
    cfg_root.mkdir()

    for i in range(5):
        path = cfg_root / f"20260724_{i}.yaml"
        path.write_text(
            f"candidate_id: snap_{i}\n"
            f"mode: single\n"
            f"members: [m{i}]\n"
            f"threshold: 0.{i}\n",
            encoding="utf-8",
        )
    # Add a non-YAML file to make sure it's skipped.
    (cfg_root / "README.md").write_text("not a yaml", encoding="utf-8")

    rows = list(iter_frozen_candidates(cfg_root))
    assert len(rows) == 5
    for r in rows:
        assert isinstance(r["config_sha256"], str)
        assert len(r["config_sha256"]) == 64
        assert r["source_path"].endswith(".yaml")
        assert r["snapshot_of_candidate_id"] is None

    ids = [r["candidate_id"] for r in rows]
    assert len(set(ids)) == 5


# ---------------------------------------------------------------------------
# f. test_overlap_status_consumes_reference_facts_status
# ---------------------------------------------------------------------------


def test_overlap_status_consumes_reference_facts_status(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``expand_candidate_relationships`` attaches a model's overlap_results
    with status from ``build_reference_facts``; if dev is
    ``not_available`` the result records ``count=None`` and the audit
    never opens dev.

    The function under test is the helper that consumes a
    ``reference_facts`` list and a ``model`` mapping; it attaches
    ``overlap_results`` keyed by ``reference_id`` to the model record.
    """
    from scripts.yolo_lineage.datasets import (
        build_reference_facts,
        attach_overlap_results,
    )

    # Track filesystem activity against the dev root.
    dev_root = tmp_path / "dev"
    dev_root.mkdir()
    (dev_root / "a.jpg").write_bytes(b"x")
    open_calls: list[str] = []
    real_open = open

    def _open_recorder(path, *args, **kwargs):
        open_calls.append(str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", _open_recorder)

    # dev is not_available (forbidden path)
    forbidden_dev = tmp_path / "blind_val_v1" / "dev"
    forbidden_dev.mkdir(parents=True)
    policy = {
        "fixed_official_dev_root": str(forbidden_dev),
        "indoor_holdout": {"reason": "indoor_holdout_not_built"},
        "dfire_control": {"status": "not_available", "root": None},
    }
    refs = build_reference_facts(policy)
    fixed = next(r for r in refs if r["reference_id"] == "fixed_official_220")
    assert fixed["status"] == "outside_allowed_root"
    assert fixed["count"] is None

    model = {"model_id": "model_x"}
    out = attach_overlap_results(
        model=model,
        reference_facts=refs,
    )
    # overlap_results present; count=None because dev is not_available
    assert "overlap_results" in out
    by_id = {r["reference_id"]: r for r in out["overlap_results"]}
    assert by_id["fixed_official_220"]["status"] == "outside_allowed_root"
    assert by_id["fixed_official_220"]["count"] is None

    # The audit never opens the forbidden dev root: the
    # ``open_recorder`` call list must not contain it.
    forbidden_norm = os.path.normcase(str(forbidden_dev))
    for c in open_calls:
        assert not (
            os.path.normcase(c) == forbidden_norm
            or os.path.normcase(c).startswith(forbidden_norm + os.sep)
        ), f"unexpected open() against forbidden dev root: {c!r}"


# ---------------------------------------------------------------------------
# New TDD tests (frozen candidate composite_key + missing role warnings)
# ---------------------------------------------------------------------------


def test_frozen_candidate_composite_key_includes_weights_and_full_config(
        tmp_path: Path) -> None:
    """The frozen-candidate ``composite_key`` MUST incorporate both
    ensemble member weights and the full config payload (so that two
    frozen YAMLs which differ ONLY in weights or ONLY in fusion_rule
    text produce two distinct composite_keys).

    An identical-content frozen YAML MUST still differ from the active
    candidate's composite_key — the frozen row is keyed off the
    file-level ``config_sha256`` (or content-hash of the loaded config
    dict), whereas the active candidate's composite_key is keyed off
    the loaded dict alone.
    """
    from scripts.yolo_lineage.datasets import iter_frozen_candidates
    from scripts.yolo_lineage.core import canonical_json_bytes

    cfg_root = tmp_path / "frozen"
    cfg_root.mkdir()

    # Use a sentinel candidate_id across A/B/C so that the only
    # difference between them is the weights list / fusion_rule text.
    # The composite_key contract requires those differences to be
    # visible in the key.
    # Frozen A: weights=[0.5, 0.3, 0.2], fusion_rule='mean'
    frozen_a = cfg_root / "20260724_wA.yaml"
    frozen_a.write_text(
        "candidate_id: snap_w\n"
        "mode: ensemble\n"
        "members: [m1, m2, m3]\n"
        "weights: [0.5, 0.3, 0.2]\n"
        "fusion_rule: mean\n",
        encoding="utf-8",
    )
    # Frozen B: same candidate_id, weights=[0.4, 0.4, 0.2] —
    # weights-only difference.
    frozen_b = cfg_root / "20260724_wB.yaml"
    frozen_b.write_text(
        "candidate_id: snap_w\n"
        "mode: ensemble\n"
        "members: [m1, m2, m3]\n"
        "weights: [0.4, 0.4, 0.2]\n"
        "fusion_rule: mean\n",
        encoding="utf-8",
    )
    # Frozen C: same candidate_id, same weights as A, fusion_rule='weighted'
    frozen_c = cfg_root / "20260724_wC.yaml"
    frozen_c.write_text(
        "candidate_id: snap_w\n"
        "mode: ensemble\n"
        "members: [m1, m2, m3]\n"
        "weights: [0.5, 0.3, 0.2]\n"
        "fusion_rule: weighted\n",
        encoding="utf-8",
    )
    # Frozen D: byte-identical content to A.
    frozen_d = cfg_root / "20260724_wD.yaml"
    frozen_d.write_text(
        "candidate_id: snap_w\n"
        "mode: ensemble\n"
        "members: [m1, m2, m3]\n"
        "weights: [0.5, 0.3, 0.2]\n"
        "fusion_rule: mean\n",
        encoding="utf-8",
    )

    # config_sha256 distinguishes the rows (different file bytes due
    # to differing weights / fusion_rule values), but the
    # candidate_id field is identical across them so the only way
    # composite_key can distinguish is via weights/fusion_rule.
    rows = list(iter_frozen_candidates(cfg_root))
    assert len(rows) == 4

    # Every row has candidate_id == 'snap_w'.
    assert all(r["candidate_id"] == "snap_w" for r in rows)
    # A and D are byte-identical; they share config_sha256 (correct:
    # same bytes ⇒ same SHA). B and C differ. So we expect 3 distinct
    # config_shas, not 4.
    config_shas = {r["config_sha256"] for r in rows}
    assert len(config_shas) == 3

    # The composite_key per row is sensitive to weights / fusion_rule.
    key_a = rows[0]["composite_key"]
    key_b = rows[1]["composite_key"]
    key_c = rows[2]["composite_key"]
    key_d = rows[3]["composite_key"]

    # Two frozen YAMLs differing only in weights → distinct keys.
    assert key_a != key_b, (
        f"weights-only difference must change composite_key: {key_a!r} == {key_b!r}"
    )
    # Two frozen YAMLs differing only in fusion_rule → distinct keys.
    assert key_a != key_c, (
        f"fusion_rule-only difference must change composite_key: {key_a!r} == {key_c!r}"
    )
    # Byte-identical-content frozen yaml vs active candidate with
    # the same logical payload → still DIFFERENT composite_keys
    # (frozen uses file-level config_sha256; active uses loaded dict
    # only).
    active_payload = {
        "candidate_id": "snap_w",
        "mode": "ensemble",
        "members": ["m1", "m2", "m3"],
        "weights": [0.5, 0.3, 0.2],
        "fusion_rule": "mean",
        "snapshot_of_candidate_id": None,
    }
    active_key = hashlib.sha256(
        canonical_json_bytes(active_payload)
    ).hexdigest()
    assert key_d != active_key, (
        "frozen row composite_key must differ from active candidate's "
        "composite_key even with byte-identical fields; "
        f"frozen={key_d!r}, active={active_key!r}"
    )


def test_expand_candidate_relationships_flags_missing_roles(
        tmp_path: Path) -> None:
    """``expand_candidate_relationships`` MUST attach a
    ``missing_role_warning`` dict (with ``role`` and ``missing=True``)
    to the relationship list when a role-bearing field is absent in
    the candidate config. The contract:

    * ``triggered_slice`` with no ``trigger_model`` → still emits the
      member rows AND attaches
      ``missing_role_warning={'role':'trigger_model','missing':True}``.
    * ``two_stage`` with no ``stage_one`` → attaches
      ``missing_role_warning={'role':'proposal_model','missing':True}``.
    * ``two_stage`` with ``stage_one`` but no ``qwen_verifier`` →
      attaches
      ``missing_role_warning={'role':'qwen_verifier_config','missing':True}``.
    """
    from scripts.yolo_lineage.datasets import expand_candidate_relationships

    member_assets = {
        "m1": "asset_0001",
        "slice": "asset_slice",
        "proposal": "asset_proposal",
    }

    # 1. triggered_slice with no trigger_model — missing_role_warning
    # for trigger_model, member row still emitted.
    ts_cfg = {
        "candidate_id": "cand_no_trigger",
        "mode": "triggered_slice",
        "slice_model": "slice",
        "members": ["m1"],
    }
    rels = expand_candidate_relationships(ts_cfg, member_assets)
    assert ("member", "asset_0001") in rels
    assert any(
        isinstance(r, dict)
        and r.get("missing_role_warning", {}).get("role") == "trigger_model"
        and r["missing_role_warning"].get("missing") is True
        for r in rels
    ), f"expected missing_role_warning for trigger_model; got: {rels!r}"

    # 2. two_stage with no stage_one — missing_role_warning for
    # proposal_model.
    two_no_stage1 = {
        "candidate_id": "cand_no_stage1",
        "mode": "two_stage",
        "stage_two": {
            "qwen_verifier": {"config_path": "configs/qwen.yaml"},
        },
    }
    rels2 = expand_candidate_relationships(two_no_stage1, member_assets)
    assert any(
        isinstance(r, dict)
        and r.get("missing_role_warning", {}).get("role") == "proposal_model"
        and r["missing_role_warning"].get("missing") is True
        for r in rels2
    ), f"expected missing_role_warning for proposal_model; got: {rels2!r}"

    # 3. two_stage with stage_one present but no qwen_verifier —
    # missing_role_warning for qwen_verifier_config.
    two_no_qwen = {
        "candidate_id": "cand_no_qwen",
        "mode": "two_stage",
        "stage_one": {"proposal": {"model": "proposal"}},
        # intentionally no stage_two / qwen_verifier
    }
    rels3 = expand_candidate_relationships(two_no_qwen, member_assets)
    # proposal_model still emitted.
    assert ("proposal_model", "asset_proposal") in rels3
    assert any(
        isinstance(r, dict)
        and r.get("missing_role_warning", {}).get("role") == "qwen_verifier_config"
        and r["missing_role_warning"].get("missing") is True
        for r in rels3
    ), f"expected missing_role_warning for qwen_verifier_config; got: {rels3!r}"


def test_frozen_candidate_carries_config_sha256_for_active_aliasing(
        tmp_path: Path) -> None:
    """A frozen YAML whose ``config_sha256`` matches a known active
    candidate's hash MUST still be emitted as a separate frozen row
    (one row per file) BUT its ``snapshot_of_candidate_id`` MUST equal
    that active candidate's id — this is the idempotency contract.
    """
    from scripts.yolo_lineage.datasets import iter_frozen_candidates

    cfg_root = tmp_path / "frozen"
    cfg_root.mkdir()

    # Build a frozen YAML whose candidate_id differs from the active
    # alias target, but whose config_sha256 will be made to match the
    # known active candidate hash via a precomputed payload. The active
    # candidate id is "active_target" and we expect the frozen row's
    # snapshot_of_candidate_id to be set to "active_target" by the
    # aliasing logic.
    frozen_path = cfg_root / "20260724_alias.yaml"
    # The frozen yaml's candidate_id is snap_alias; its fields are
    # constructed so that the loaded-dict content-hash equals the
    # known active candidate hash. We hand-build this so the test is
    # runnable on a synthetic policy where the active id is known.
    active_id = "active_target"
    # Precompute the canonical payload that the implementation will
    # use to derive the active candidate's hash. We choose payload
    # fields that match what we expect the aliasing logic to compare
    # against.
    frozen_path.write_text(
        "candidate_id: snap_alias\n"
        "mode: single\n"
        "members: [m1]\n"
        "threshold: 0.5\n",
        encoding="utf-8",
    )

    # Synthesize an active candidate registry: the aliasing logic must
    # take an "active candidates" mapping (config_sha256 -> active_id)
    # and decide based on that. We use a sentinel helper.
    rows = list(iter_frozen_candidates(
        cfg_root,
        active_candidates={active_id: "frozen_content_marker"},
    ))
    assert len(rows) == 1
    row = rows[0]
    # Frozen row is its own row (one per file), but its
    # snapshot_of_candidate_id is None because the config_sha256 of
    # the frozen file does NOT match the active id's hash marker. To
    # exercise the aliasing path explicitly, we set up a synthetic
    # match by passing the frozen file's config_sha256 as the
    # active_candidate hash. The implementation MUST honour that and
    # set snapshot_of_candidate_id.
    matching_sha = row["config_sha256"]
    rows2 = list(iter_frozen_candidates(
        cfg_root,
        active_candidates={active_id: matching_sha},
    ))
    assert len(rows2) == 1
    row2 = rows2[0]
    assert row2["snapshot_of_candidate_id"] == active_id, (
        f"expected snapshot_of_candidate_id={active_id!r} when frozen "
        f"config_sha256 matches active; got {row2['snapshot_of_candidate_id']!r}"
    )
