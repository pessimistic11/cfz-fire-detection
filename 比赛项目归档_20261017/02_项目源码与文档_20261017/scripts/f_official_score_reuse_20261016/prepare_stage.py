"""P0 prepare stage: sealed inputs, members identity, visual bridge, anchor lists, env.

Steps (all under ``<run-root>/inputs`` except where noted):
1. protocol pin + pack verification through the original ``load_pack`` (isolated process);
2. explicit visual-probability reuse bridge (V_official recompute must equal the accepted
   JSON exactly) -- reuse is never implied by a matching column name;
3. formal member table: read+rehash every one of the 5313 image byte streams, reproduce the
   original member-hashing conventions, and assert the frozen ``members_sha256``;
4. A31 list from the recorded plan; B17 deterministic selection from the official-1100 folds;
5. sealed copies of every external input + module source snapshot + SHA256SUMS;
6. environment probe under the task interpreter; CPU battery + pytest receipts.
No GPU work happens in prepare.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import anchors as anchors_mod
from .common import (
    A31_PLAN_PATH,
    A31_VISUAL_CSV,
    ANCHOR_LABEL_DIFFERENCES,
    ANCHOR_TOLERANCE,
    CHUNK_PLAN_PATH,
    FOLDS_CSV_PATH,
    MEMBERS_SHA_EXPECTED,
    MODULE_DIR,
    PACK_CONFIG_FILE_SHA256,
    PACK_DIR,
    PACK_MANIFEST_SHA256,
    PROTOCOL_PATH,
    PYTHON_EXE,
    SCOPE,
    TEST_IMAGES_ROOT,
    TEST_MANIFEST_PATH,
    THRESHOLD_DECIMAL,
    VISUAL_CSV,
    InputError,
    StateError,
    canonical_path_eq,
    ensure_dir,
    object_sha,
    read_json,
    run_logged,
    sha256_file,
    sha256_text,
    utc_now,
    write_json,
    write_stage_state,
    write_text_atomic,
)
from .pack_io import verify_pack
from .protocol_io import (
    chunk_plan_members,
    load_chunk_plan,
    load_folds,
    load_protocol,
    load_test_manifest,
    verify_member_order_conventions,
)
from .visual_bridge import load_visual_scores

PREPARE_VERSION = 1
PROJECT_ROOT_FOR_CHILD = MODULE_DIR.parents[1]


def _module_source_identity() -> dict:
    files = {}
    for path in sorted(MODULE_DIR.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        files[path.relative_to(MODULE_DIR).as_posix()] = sha256_file(path)
    return files


def source_release_sha256() -> str:
    return object_sha(_module_source_identity())


def _seal_inputs(run_root: Path) -> dict:
    sealed_dir = ensure_dir(Path(run_root) / "inputs" / "sealed_20261016")
    source_dir = ensure_dir(sealed_dir / "source_snapshot_20261016")
    sealed: dict[str, dict] = {}
    targets = [
        ("protocol", PROTOCOL_PATH),
        ("pack_manifest", PACK_DIR / "pack_manifest_20261007.json"),
        ("pack_config", PACK_DIR / "pack_config.json"),
        ("chunk_plan", CHUNK_PLAN_PATH),
        ("test_manifest", TEST_MANIFEST_PATH),
        ("visual_csv", VISUAL_CSV),
        ("a31_plan", A31_PLAN_PATH),
        ("a31_visual_csv", A31_VISUAL_CSV),
        ("folds_csv", FOLDS_CSV_PATH),
    ]
    for label, path in targets:
        target = sealed_dir / f"{label}_{Path(path).name}"
        if target.exists():
            raise StateError(f"sealed copy already exists: {target}")
        target.write_bytes(Path(path).read_bytes())
        sealed[label] = {"source": str(path), "sealed": str(target), "sha256": sha256_file(target)}
    if sealed["pack_manifest"]["sha256"] != PACK_MANIFEST_SHA256:
        raise InputError("sealed pack manifest sha drift")
    if sealed["pack_config"]["sha256"] != PACK_CONFIG_FILE_SHA256:
        raise InputError("sealed pack config sha drift")

    source_files = _module_source_identity()
    for relative, _digest in source_files.items():
        source = MODULE_DIR / relative
        target = source_dir / relative
        ensure_dir(target.parent)
        target.write_bytes(source.read_bytes())
    sealed["source"] = {"files": source_files, "source_release_sha256": object_sha(source_files)}

    checksums = "".join(f"{digest}  {relative}\n" for relative, digest in sorted(source_files.items()))
    for entry in sealed.values():
        if "sealed" in entry and "sha256" in entry:
            checksums += f"{entry['sha256']}  {Path(entry['sealed']).name}\n"
    write_text_atomic(sealed_dir / "SHA256SUMS", checksums)
    sealed["SHA256SUMS_sha256"] = sha256_file(sealed_dir / "SHA256SUMS")
    return sealed


def _scan_members(names: list[str], paths: list[str], members: list[list[str]], *, workers: int) -> list[dict]:
    import sys
    import time as _time

    from PIL import Image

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
        with Image.open(path) as image:
            width, height = image.size
            mode = image.mode
            orientation = image.getexif().get(274, 1)
        rows[index] = {
            "index": index,
            "file_name": name,
            "path": str(path),
            "sha256": byte_sha,
            "width": int(width),
            "height": int(height),
            "mode": str(mode),
            "exif_orientation": int(orientation) if orientation else 1,
        }
        progress["done"] += 1
        if progress["done"] % 1000 == 0 or progress["done"] == len(members):
            elapsed = _time.perf_counter() - started
            print(f"prepare scan: {progress['done']}/{len(members)} images, {elapsed:.0f}s elapsed",
                  file=sys.stderr, flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, range(len(members))))
    return rows


def _environment(run_root: Path) -> dict:
    inputs_dir = ensure_dir(Path(run_root) / "inputs")
    out_path = inputs_dir / "environment_20261016.json"
    if out_path.exists():
        raise StateError(f"environment artifact already exists: {out_path}")
    run = run_logged(
        [str(PYTHON_EXE), str(MODULE_DIR / "env_probe.py"), str(out_path)],
        cwd=Path(run_root) / "logs",
        log_path=Path(run_root) / "logs" / "env_probe.log",
        pythonpath=str(MODULE_DIR.parents[1]),
    )
    if run["exit_code"] != 0 or not out_path.is_file():
        raise StateError(f"environment probe failed: {run}")
    document = read_json(out_path)
    document["probe_log"] = {"path": run["log"], "sha256": run["log_sha256"], "seconds": run["seconds"]}
    write_json(out_path, document)
    return document


def _run_cpu_battery(run_root: Path) -> dict:
    inputs_dir = ensure_dir(Path(run_root) / "inputs")
    battery_path = inputs_dir / "cpu_battery_receipt_20261016.json"
    if battery_path.exists():
        raise StateError(f"battery receipt already exists: {battery_path}")
    logs_dir = ensure_dir(Path(run_root) / "logs")
    batt = run_logged(
        [str(PYTHON_EXE), "-m", "scripts.f_official_score_reuse_20261016.battery",
         "--run-root", str(run_root), "--out", str(battery_path)],
        cwd=PROJECT_ROOT_FOR_CHILD,
        log_path=logs_dir / "battery.log",
        pythonpath=str(PROJECT_ROOT_FOR_CHILD),
    )
    if batt["exit_code"] != 0 or not battery_path.is_file():
        raise StateError(f"CPU battery failed: exit={batt['exit_code']} log={batt['log']}")
    receipt = read_json(battery_path)
    if receipt.get("pass") is not True:
        raise StateError("CPU battery receipt did not pass")
    pytest = run_logged(
        [str(PYTHON_EXE), "-m", "pytest", "scripts/f_official_score_reuse_20261016/tests", "-q"],
        cwd=PROJECT_ROOT_FOR_CHILD,
        log_path=logs_dir / "pytest_prepare.log",
        pythonpath=str(PROJECT_ROOT_FOR_CHILD),
        env_extra={"F_BATTERY_RUN_ROOT": str(run_root)},
    )
    receipt["pytest"] = {"exit_code": pytest["exit_code"], "log": pytest["log"],
                         "log_sha256": pytest["log_sha256"], "seconds": pytest["seconds"]}
    if pytest["exit_code"] != 0:
        raise StateError(f"pytest failed: log={pytest['log']}")
    write_json(battery_path, receipt)
    return receipt


def run_prepare(run_root: Path, *, protocol_path: Path = PROTOCOL_PATH, workers: int = 8) -> dict:
    run_root = Path(run_root)
    inputs_dir = ensure_dir(run_root / "inputs")
    receipt_path = inputs_dir / "prepare_receipt_20261016.json"
    members_path = inputs_dir / "members_20261016.json"
    if receipt_path.exists() or members_path.exists():
        raise StateError(f"prepare artifacts already exist under {inputs_dir}; preserve and inspect")

    protocol, protocol_file_sha, protocol_object_sha = load_protocol(protocol_path)
    if canonical_path_eq(protocol_path, PROTOCOL_PATH):
        pack_verify = verify_pack(run_root)
    else:
        pack_verify = None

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
    cross_mismatch = [name for name, member_sha in members if str(manifest_by_name[name]["sha256"]) != member_sha]
    if cross_mismatch:
        raise InputError(f"chunk plan vs manifest sha disagreement for {len(cross_mismatch)} members")

    visual_scores, bridge_evidence = load_visual_scores(names)

    a31 = anchors_mod.a31_images()
    folds = load_folds()
    b17 = anchors_mod.b17_selection(folds, a31["names"])

    sealed = _seal_inputs(run_root)

    rows = _scan_members(names, paths, members, workers=workers)
    scan_members_identity = [[row["file_name"], row["sha256"]] for row in rows]
    members_sha256 = sha256_text(json.dumps(scan_members_identity, ensure_ascii=False))
    if members_sha256 != MEMBERS_SHA_EXPECTED:
        raise InputError(f"members identity drift: {members_sha256} != {MEMBERS_SHA_EXPECTED} (frozen)")
    if order_evidence["names_sha256"] != plan["names_sha256"]:
        raise InputError("names identity drift")

    dim_mismatches = []
    orientations = {}
    for row in rows:
        record = manifest_by_name[row["file_name"]]
        if (int(record["width"]), int(record["height"])) != (row["width"], row["height"]):
            dim_mismatches.append({"file_name": row["file_name"],
                                   "pil": [row["width"], row["height"]],
                                   "manifest": [int(record["width"]), int(record["height"])]})
        orientations[row["exif_orientation"]] = orientations.get(row["exif_orientation"], 0) + 1

    member_identity = {
        "schema_version": 1,
        "scope": f"{SCOPE}_members",
        "created_at_utc": utc_now(),
        "count": len(members),
        "names_sha256": order_evidence["names_sha256"],
        "members": scan_members_identity,
        "members_sha256": members_sha256,
        "member_concat_sha256": object_sha({"names_sha256": order_evidence["names_sha256"], "members": scan_members_identity}),
        "exif_orientation_histogram": orientations,
        "records": rows,
        "note": "byte rehash + PIL metadata for all 5313 members; decoded-pixel fingerprints are computed for the 48 anchor images only (see anchor stage)",
    }
    member_identity["member_identity_sha256"] = object_sha(member_identity)
    write_json(members_path, member_identity, indent=None)

    bridge_path = inputs_dir / "visual_reuse_bridge_20261016.json"
    bridge_document = {
        "schema_version": 1,
        "scope": f"{SCOPE}_visual_reuse_bridge",
        "created_at_utc": utc_now(),
        "purpose": "explicit reuse of the accepted 5313 old_visual_score probabilities; no visual GPU recompute",
        "evidence": bridge_evidence,
        "reuse_statement": (
            "The selected old_visual_score column of the frozen formal visual CSV reproduces the "
            "accepted V_official integer JSON exactly at its frozen threshold (0 differing labels, "
            "1530 positive). The probability values are reused as-is; the old V_official receipt did "
            "not record runtime TF32 state and no observation of it is claimed."),
    }
    bridge_document["bridge_sha256"] = object_sha(bridge_document)
    write_json(bridge_path, bridge_document, refuse_existing=True)

    a31_path = inputs_dir / "a31_images_20261016.json"
    b17_path = inputs_dir / "b17_images_20261016.json"
    a31_document = {"schema_version": 1, "scope": f"{SCOPE}_a31", "created_at_utc": utc_now(), **a31}
    a31_document["document_sha256"] = object_sha(a31_document)
    write_json(a31_path, a31_document, refuse_existing=True)
    b17_document = {"schema_version": 1, "scope": f"{SCOPE}_b17", "created_at_utc": utc_now(), **b17}
    b17_document["document_sha256"] = object_sha(b17_document)
    write_json(b17_path, b17_document, refuse_existing=True)

    environment = _environment(run_root)
    battery = _run_cpu_battery(run_root)

    source_binding = {
        "schema_version": 1,
        "scope": f"{SCOPE}_source_binding",
        "created_at_utc": utc_now(),
        "module_source": sealed["source"],
        "module_source_release_sha256": sealed["source"]["source_release_sha256"],
        "pack_code_dir": str(PACK_DIR / "code"),
        "pack_code_members": (pack_verify or {}).get("member_shas"),
        "pack_logical_sha256": (pack_verify or {}).get("pack_sha256"),
        "import_rule": "pack-only PYTHONPATH for every child that imports original code; module_files recorded per receipt",
        "python_exe": str(PYTHON_EXE),
    }
    write_json(inputs_dir / "source_binding_20261016.json", source_binding, refuse_existing=True)

    inputs_manifest = {
        "schema_version": 1,
        "scope": f"{SCOPE}_inputs",
        "created_at_utc": utc_now(),
        "prepare_version": PREPARE_VERSION,
        "run_root": str(run_root),
        "protocol": {"path": str(protocol_path), "file_sha256": protocol_file_sha,
                     "object_sha256": protocol_object_sha, "threshold_decimal": THRESHOLD_DECIMAL},
        "pack_dir": str(PACK_DIR),
        "pack_verify": {k: (pack_verify or {}).get(k) for k in ("pass", "pack_sha256", "candidate", "final_yn_seeds", "threshold_repr", "member_count", "module_files")},
        "plan": {"path": str(CHUNK_PLAN_PATH), "sha256": plan_sha},
        "test_manifest": {"path": str(TEST_MANIFEST_PATH), "sha256": manifest_sha},
        "test_images_root": str(TEST_IMAGES_ROOT),
        "member_order_checks": order_evidence["checks"],
        "members_file": str(members_path),
        "members_file_sha256": sha256_file(members_path),
        "members_sha256": members_sha256,
        "member_identity_sha256": member_identity["member_identity_sha256"],
        "names_sha256": order_evidence["names_sha256"],
        "visual_bridge": {"path": str(bridge_path), "sha256": sha256_file(bridge_path),
                          "v_official_recomputed_positive": bridge_evidence["v_official_recomputed_positive"]},
        "a31": {"path": str(a31_path), "sha256": sha256_file(a31_path), "count": a31["count"],
                "names_sha256": a31["names_sha256"]},
        "b17": {"path": str(b17_path), "sha256": sha256_file(b17_path), "count": b17["count"],
                "names_sha256": b17["names_sha256"], "classes": b17["classes_distribution"]},
        "environment": {"path": str(inputs_dir / "environment_20261016.json"),
                        "python": environment.get("python_executable"), "torch": environment.get("torch"),
                        "cuda_device_name": environment.get("cuda_device_name")},
        "cpu_battery": {"path": str(inputs_dir / "cpu_battery_receipt_20261016.json"),
                        "sha256": sha256_file(inputs_dir / "cpu_battery_receipt_20261016.json"),
                        "pass": battery.get("pass"), "pytest_exit": battery["pytest"]["exit_code"]},
        "anchor_gates": {"tolerance": ANCHOR_TOLERANCE, "label_differences": ANCHOR_LABEL_DIFFERENCES},
        "sealed_inputs": sealed,
        "dim_mismatches": dim_mismatches,
        "notes": [
            "No GPU work was performed in prepare (protocol forbids formal scoring before a signed G0).",
            "Members table re-hashed every image byte stream; the frozen members identity reproduced exactly.",
            "The visual column is reused exactly; the old V_official receipt did not record runtime TF32 state.",
        ],
    }
    write_json(inputs_dir / "inputs_manifest_20261016.json", inputs_manifest, refuse_existing=True)
    receipt = {
        "schema_version": 1,
        "scope": f"{SCOPE}_prepare",
        "prepare_version": PREPARE_VERSION,
        "created_at_utc": utc_now(),
        "state": "PREPARED",
        "run_root": str(run_root),
        "images_rehashed": len(rows),
        "byte_sha_mismatches": 0,
        "members_sha256": members_sha256,
        "member_identity_sha256": member_identity["member_identity_sha256"],
        "v_official_recomputed_positive": bridge_evidence["v_official_recomputed_positive"],
        "a31_count": a31["count"],
        "b17_count": b17["count"],
        "gnu_battery_pass": battery.get("pass"),
        "dim_mismatches": dim_mismatches,
        "notes": inputs_manifest["notes"],
    }
    write_json(receipt_path, receipt, refuse_existing=True)
    receipt["receipt_sha256"] = sha256_file(receipt_path)
    write_stage_state(run_root, "inputs", "PREPARED",
                      {"members_file": str(members_path), "members_file_sha256": inputs_manifest["members_file_sha256"]})
    return receipt


def load_members(run_root: Path, verify_file_sha: bool = True) -> tuple[dict, Path]:
    members_path = Path(run_root) / "inputs" / "members_20261016.json"
    if not members_path.is_file():
        raise StateError(f"members file missing: {members_path}")
    manifest = read_json(Path(run_root) / "inputs" / "inputs_manifest_20261016.json")
    if verify_file_sha:
        actual = sha256_file(members_path)
        if actual != manifest["members_file_sha256"]:
            raise StateError(f"members file sha drift: {actual}")
    identity = read_json(members_path)
    if identity["count"] != len(identity["records"]):
        raise StateError("members identity count drift")
    return identity, members_path
