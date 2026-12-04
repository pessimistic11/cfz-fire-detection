"""P0 prepare stage: sealed identity + actual image-byte rehash + global shape scan.

Steps and evidence (all under ``<run-root>/inputs``):
1. hash and seal the plan, the protocol and the exact module source release;
2. reproduce the original chunk-plan hashing conventions to prove member ORDER identity;
3. read and re-hash every one of the 5313 image byte streams and compare against both the
   chunk-plan members and the official test manifest (two independent hash sources);
4. decode every image with the reference loading semantics, record the decoded
   (width, height) and a pixel fingerprint, and freeze ``global_same_shapes`` for the
   whole set (expected False: the official set has many distinct sizes);
5. write the frozen member identity file used by every later stage.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .common import (
    CHUNK_PLAN_PATH,
    CHUNK_PLAN_SHA256,
    OLD_PLAN_PATH,
    OLD_PROTOCOL_PATH,
    PLAN_PATH,
    PROTOCOL_PATH,
    SCOPE,
    TEST_IMAGES_ROOT,
    TEST_MANIFEST_PATH,
    TEST_MANIFEST_SHA256,
    InputError,
    StateError,
    ensure_dir,
    object_sha,
    read_json,
    sha256_file,
    sha256_text,
    utc_now,
    write_json,
    write_stage_state,
    write_text_atomic,
)
from .protocol_io import (
    chunk_plan_members,
    load_chunk_plan,
    load_protocol,
    load_test_manifest,
    member_concat_sha,
    verify_member_order_conventions,
)
from .reference_io import decoded_pixel_sha, reference_load_bgr

PREPARE_VERSION = 1


def _module_source_identity() -> dict:
    module_dir = Path(__file__).resolve().parent
    files = {}
    for path in sorted(module_dir.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        files[path.relative_to(module_dir).as_posix()] = sha256_file(path)
    return files


def source_release_sha256() -> str:
    return object_sha(_module_source_identity())


def _seal_inputs(run_root: Path) -> dict:
    sealed_dir = ensure_dir(Path(run_root) / "inputs" / "sealed_20261016")
    source_dir = ensure_dir(sealed_dir / "source_snapshot_20261016")
    sealed: dict[str, dict] = {}
    targets = [("plan", PLAN_PATH), ("protocol", PROTOCOL_PATH),
               ("base_plan", OLD_PLAN_PATH), ("base_protocol", OLD_PROTOCOL_PATH)]
    for label, path in targets:
        target = sealed_dir / f"{label}_{Path(path).name}"
        if target.exists():
            raise StateError(f"sealed copy already exists: {target}")
        target.write_bytes(Path(path).read_bytes())
        sealed[label] = {"source": str(path), "sealed": str(target), "sha256": sha256_file(target)}
    source_files = _module_source_identity()
    for relative, digest in source_files.items():
        source = Path(__file__).resolve().parent / relative
        target = source_dir / relative
        ensure_dir(target.parent)
        target.write_bytes(source.read_bytes())
    sealed["source"] = {"files": source_files, "source_release_sha256": object_sha(source_files)}
    checksums = "".join(
        f"{digest}  {relative}\n" for relative, digest in sorted(source_files.items())
    )
    for entry in sealed.values():
        if "sealed" in entry and "sha256" in entry:
            checksums += f"{entry['sha256']}  {Path(entry['sealed']).name}\n"
    write_text_atomic(sealed_dir / "SHA256SUMS", checksums)
    sealed["SHA256SUMS_sha256"] = sha256_file(sealed_dir / "SHA256SUMS")
    return sealed


def _scan_members(names: list[str], paths: list[str], members: list[list[str]], *, workers: int) -> dict:
    """Re-hash image bytes and decode shapes/pixels for all members (parallel)."""
    import sys
    import time as _time

    rows: list[dict] = [None] * len(members)  # type: ignore[list-item]
    started = _time.perf_counter()
    progress = {"done": 0}

    def one(index: int) -> None:
        name, member_sha = members[index]
        path = Path(paths[index])
        if path.name != name:
            raise InputError(f"member path/name mismatch at {index}: {path.name} != {name}")
        if not path.is_file():
            raise InputError(f"image missing: {path}")
        byte_sha = sha256_file(path)
        if byte_sha != member_sha:
            raise InputError(f"image byte sha mismatch for {name}: {byte_sha} != {member_sha}")
        array = reference_load_bgr(path)
        rows[index] = {
            "index": index,
            "file_name": name,
            "path": str(path),
            "sha256": byte_sha,
            "width": int(array.shape[1]),
            "height": int(array.shape[0]),
            "decoded_pixel_sha256": decoded_pixel_sha(array),
        }
        progress["done"] += 1
        if progress["done"] % 500 == 0 or progress["done"] == len(members):
            elapsed = _time.perf_counter() - started
            print(f"prepare scan: {progress['done']}/{len(members)} images, {elapsed:.0f}s elapsed", file=sys.stderr, flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, range(len(members))))
    return {"rows": rows}


def run_prepare(run_root: Path, *, protocol_path: Path = PROTOCOL_PATH, workers: int = 8) -> dict:
    run_root = Path(run_root)
    inputs_dir = ensure_dir(run_root / "inputs")
    receipt_path = inputs_dir / "prepare_receipt_20261016.json"
    members_path = inputs_dir / "members_20261016.json"
    if receipt_path.exists() or members_path.exists():
        raise StateError(f"prepare artifacts already exist under {inputs_dir}; preserve and inspect")

    protocol, protocol_file_sha, protocol_object_sha = load_protocol(protocol_path)
    plan, plan_sha = load_chunk_plan()
    manifest, manifest_sha = load_test_manifest()
    names, paths, members = chunk_plan_members(plan)
    order_evidence = verify_member_order_conventions(plan, names, paths, members)

    manifest_by_name = {str(rec["file_name"]): rec for rec in manifest["records"]}
    if len(manifest_by_name) != len(manifest["records"]):
        raise InputError("test manifest contains duplicate file names")
    if set(manifest_by_name) != set(names):
        missing = sorted(set(names) - set(manifest_by_name))[:5]
        extra = sorted(set(manifest_by_name) - set(names))[:5]
        raise InputError(f"manifest and chunk plan member sets differ: missing={missing} extra={extra}")
    cross_mismatch = [
        name for name, member_sha in members if str(manifest_by_name[name]["sha256"]) != member_sha
    ]
    if cross_mismatch:
        raise InputError(f"chunk plan vs manifest sha disagreement for {len(cross_mismatch)} members: {cross_mismatch[:5]}")

    sealed = _seal_inputs(run_root)

    scan = _scan_members(names, paths, members, workers=workers)
    rows = scan["rows"]
    shapes = {(row["width"], row["height"]) for row in rows}
    global_same_shapes = len(shapes) == 1
    shape_histogram: dict[str, int] = {}
    for row in rows:
        key = f"{row['width']}x{row['height']}"
        shape_histogram[key] = shape_histogram.get(key, 0) + 1

    manifest_dim_mismatches = [
        {"file_name": row["file_name"], "decoded": [row["width"], row["height"]],
         "manifest": [int(manifest_by_name[row["file_name"]]["width"]), int(manifest_by_name[row["file_name"]]["height"])]}
        for row in rows
        if (int(manifest_by_name[row["file_name"]]["width"]), int(manifest_by_name[row["file_name"]]["height"]))
        != (row["width"], row["height"])
    ]

    member_identity = {
        "schema_version": 1,
        "scope": f"{SCOPE}_members",
        "created_at_utc": utc_now(),
        "count": len(members),
        "names_sha256": order_evidence["names_sha256"],
        "members": [[row["file_name"], row["sha256"]] for row in rows],
        "members_sha256": sha256_text(json.dumps([[row["file_name"], row["sha256"]] for row in rows], ensure_ascii=False)),
        "member_concat_sha256": member_concat_sha(names, members),
        "global_same_shapes": global_same_shapes,
        "shape_histogram": dict(sorted(shape_histogram.items(), key=lambda item: -item[1])),
        "records": [
            {
                "index": row["index"],
                "file_name": row["file_name"],
                "path": row["path"],
                "sha256": row["sha256"],
                "width": row["width"],
                "height": row["height"],
                "decoded_pixel_sha256": row["decoded_pixel_sha256"],
            }
            for row in rows
        ],
    }
    member_identity["member_identity_sha256"] = object_sha(member_identity)
    write_json(members_path, member_identity, indent=None)

    receipt = {
        "schema_version": 1,
        "scope": f"{SCOPE}_prepare",
        "prepare_version": PREPARE_VERSION,
        "created_at_utc": utc_now(),
        "state": "PREPARED",
        "run_root": str(run_root),
        "protocol": {"path": str(protocol_path), "file_sha256": protocol_file_sha, "object_sha256": protocol_object_sha},
        "plan": {"path": str(PLAN_PATH), "sha256": sha256_file(PLAN_PATH)},
        "chunk_plan": {"path": str(CHUNK_PLAN_PATH), "sha256": plan_sha, "expected_sha256": CHUNK_PLAN_SHA256},
        "test_manifest": {"path": str(TEST_MANIFEST_PATH), "sha256": manifest_sha, "expected_sha256": TEST_MANIFEST_SHA256},
        "test_images_root": str(TEST_IMAGES_ROOT),
        "sealed_inputs": sealed,
        "member_order_evidence": order_evidence["checks"],
        "member_order_failures": order_evidence["failures"],
        "images_rehashed": len(rows),
        "images_decoded": len(rows),
        "byte_sha_mismatches": 0,
        "global_same_shapes": global_same_shapes,
        "distinct_shapes": len(shapes),
        "shape_histogram": member_identity["shape_histogram"],
        "manifest_dim_mismatches": manifest_dim_mismatches,
        "members_file": str(members_path),
        "members_file_sha256": sha256_file(members_path),
        "members_sha256": member_identity["members_sha256"],
        "member_identity_sha256": member_identity["member_identity_sha256"],
        "notes": [
            "global_same_shapes is frozen from the decoded shapes of ALL 5313 members (whole-set semantics).",
            "Every image byte stream was re-read and re-hashed from disk (not copied from manifest fields).",
        ],
    }
    write_json(receipt_path, receipt, refuse_existing=True)
    receipt["receipt_sha256"] = sha256_file(receipt_path)
    write_stage_state(run_root, "inputs", "PREPARED", {"members_file": str(members_path), "members_file_sha256": receipt["members_file_sha256"]})
    return receipt


def load_members(run_root: Path, verify_file_sha: bool = True) -> tuple[dict, Path]:
    members_path = Path(run_root) / "inputs" / "members_20261016.json"
    if not members_path.is_file():
        raise StateError(f"members file missing: {members_path}")
    receipt = read_json(Path(run_root) / "inputs" / "prepare_receipt_20261016.json")
    if verify_file_sha:
        actual = sha256_file(members_path)
        if actual != receipt["members_file_sha256"]:
            raise StateError(f"members file sha drift: {actual}")
    identity = read_json(members_path)
    if identity["count"] != len(identity["records"]):
        raise StateError("members identity count drift")
    return identity, members_path
