"""Verify stages: independent recomputation of everything prepare/anchor recorded.

``verify --stage inputs`` recomputes the pack hash (through the original load_pack), the
visual bridge, the member conventions (with a fresh 96-image byte rehash sample), the
anchor-list determinism, the sealed checksums and the module-source drift check.

``verify --stage engineering`` recomputes the anchor comparisons from the raw worker CSVs,
re-runs the pixel fingerprint table, re-parses batch evidence, and re-asserts that every
recorded import lived in the pack copy.  Only then is the stage marked ENGINEERING_VERIFIED.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from . import pack_io
from .common import (
    ANCHOR_TOLERANCE,
    MEMBERS_SHA_EXPECTED,
    MODULE_DIR,
    NUMERIC_PATH_FILES,
    PACK_CODE_DIR,
    PACK_DIR,
    PRIOR_ANCHOR_PINS,
    SCOPE,
    SEEDS,
    THRESHOLD_DECIMAL,
    YN_MODELS,
    InputError,
    StateError,
    ensure_dir,
    object_sha,
    read_json,
    sealed_path,
    sha256_file,
    sha256_text,
    utc_now,
    write_json,
    write_stage_state,
)
from .protocol_io import (
    chunk_plan_members,
    load_a31_plan,
    load_chunk_plan,
    load_folds,
    load_protocol,
)
from .visual_bridge import load_a31_visual_scores, load_visual_scores


def _verify_sealed(run_root: Path, inputs_manifest: dict) -> dict:
    sealed_dir = Path(run_root) / "inputs" / "sealed_20261016"
    snapshot = sealed_dir / "source_snapshot_20261016"
    sums_path = sealed_dir / "SHA256SUMS"
    if not sums_path.is_file():
        raise StateError("sealed SHA256SUMS missing")
    if sha256_file(sums_path) != inputs_manifest["sealed_inputs"]["SHA256SUMS_sha256"]:
        raise StateError("sealed SHA256SUMS sha drift")
    failures = []
    checked = 0
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, _, relative = line.partition("  ")
        # Module sources are the only .py entries (under the snapshot); sealed external
        # inputs are non-.py copies written as '<label>_<source name>' under sealed_dir.
        candidate = (snapshot / relative) if relative.endswith(".py") else (sealed_dir / relative)
        if not candidate.is_file():
            failures.append(f"missing: {relative}")
            continue
        if sha256_file(candidate) != digest:
            failures.append(f"sha: {relative}")
        checked += 1
    if failures:
        raise StateError(f"sealed checksum failures: {failures[:5]}")
    # source drift: the live module must equal the sealed snapshot (single-revision rule)
    drift = []
    live_files = {p.relative_to(MODULE_DIR).as_posix(): p for p in sorted(MODULE_DIR.rglob("*.py"))
                  if "__pycache__" not in p.parts}
    for relative, path in live_files.items():
        target = snapshot / relative
        if not target.is_file() or sha256_file(target) != sha256_file(path):
            drift.append(relative)
    sealed_files = {p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*.py")}
    if sealed_files != set(live_files):
        drift.append("member set differs")
    if drift:
        raise StateError(f"module source drift after prepare (G0 chain broken): {drift[:5]}")
    return {"checked": checked, "failures": failures, "module_drift": drift}


def verify_inputs(run_root: Path) -> dict:
    run_root = Path(run_root)
    stage = read_json(run_root / "state" / "state_inputs_20261016.json")
    if stage.get("state") != "PREPARED":
        raise StateError(f"inputs stage is {stage.get('state')}, expected PREPARED")
    inputs_manifest = read_json(run_root / "inputs" / "inputs_manifest_20261016.json")
    checks: dict = {}

    protocol, protocol_sha, protocol_obj = load_protocol()
    checks["protocol"] = protocol_sha == inputs_manifest["protocol"]["file_sha256"]

    pack_result = pack_io.verify_pack_again(run_root)
    checks["pack_logical_sha"] = pack_result["pack_sha256"] == inputs_manifest["pack_verify"]["pack_sha256"]
    sealed_manifest = read_json(sealed_path(run_root, inputs_manifest, "pack_manifest"))
    member_shas = {rel: info["sha256"] for rel, info in sealed_manifest["members"].items()}
    checks["pack_member_shas"] = pack_result["member_shas"] == member_shas

    members_identity = read_json(run_root / "inputs" / "members_20261016.json")
    names = [rec["file_name"] for rec in members_identity["records"]]
    if sha256_file(run_root / "inputs" / "members_20261016.json") != inputs_manifest["members_file_sha256"]:
        raise StateError("members file sha drift")
    recomputed_members_sha = sha256_text(json.dumps(members_identity["members"], ensure_ascii=False))
    checks["members_sha256"] = recomputed_members_sha == MEMBERS_SHA_EXPECTED
    plan, _ = load_chunk_plan()
    plan_names, _, _ = chunk_plan_members(plan)
    checks["member_order"] = names == plan_names
    sample = [members_identity["records"][i] for i in range(0, len(names), 55)][:96]
    sample_failures = [rec["file_name"] for rec in sample if sha256_file(rec["path"]) != rec["sha256"]]
    checks["member_sample_rehash"] = not sample_failures

    visual_scores, visual_evidence = load_visual_scores(names)
    bridge = read_json(run_root / "inputs" / "visual_reuse_bridge_20261016.json")
    checks["visual_bridge"] = (
        visual_evidence["v_official_recomputed_positive"] == 1530
        and visual_evidence["v_official_label_differences_vs_accepted"] == 0
        and visual_evidence["visual_csv_sha256"] == bridge["evidence"]["visual_csv_sha256"])

    a31_doc = read_json(run_root / "inputs" / "a31_images_20261016.json")
    _, _, a31_names, _ = load_a31_plan()
    checks["a31_list"] = a31_doc["names"] == a31_names
    b17_doc = read_json(run_root / "inputs" / "b17_images_20261016.json")
    from . import anchors as anchors_mod
    b17_recomputed = anchors_mod.b17_selection(load_folds(), a31_names)
    checks["b17_deterministic"] = (
        b17_recomputed["names"] == b17_doc["names"]
        and b17_recomputed["names_sha256"] == b17_doc["names_sha256"]
        and b17_recomputed["classes_distribution"] == b17_doc["classes_distribution"])

    environment = read_json(run_root / "inputs" / "environment_20261016.json")
    checks["environment_recorded"] = bool(environment.get("python_executable"))
    battery = read_json(run_root / "inputs" / "cpu_battery_receipt_20261016.json")
    checks["battery_pass"] = battery.get("pass") is True and battery.get("pytest", {}).get("exit_code") == 0

    sealed_evidence = _verify_sealed(run_root, inputs_manifest)
    checks["sealed"] = (sealed_evidence["failures"] == [] and sealed_evidence["module_drift"] == [])

    failed = [k for k, v in checks.items() if v is not True]
    receipt = {
        "schema_version": 1,
        "scope": f"{SCOPE}_verify_inputs",
        "created_at_utc": utc_now(),
        "pass": not failed,
        "checks": checks,
        "sealed_evidence": sealed_evidence,
        "failed": failed,
        "pack_reverify": {"receipt": pack_result["receipt"], "seconds": pack_result["seconds"]},
        "member_sample": len(sample),
    }
    write_json(run_root / "inputs" / "verify_inputs_receipt_20261016.json", receipt)
    if failed:
        raise StateError(f"inputs verification failed: {failed}")
    write_stage_state(run_root, "inputs", "INPUTS_VERIFIED", {"receipt": str(run_root / "inputs" / "verify_inputs_receipt_20261016.json")})
    return receipt


def verify_engineering(run_root: Path) -> dict:
    run_root = Path(run_root)
    eng_stage = read_json(run_root / "state" / "state_engineering_20261016.json")
    if eng_stage.get("state") != "ANCHOR_DONE":
        raise StateError(f"engineering stage is {eng_stage.get('state')}, expected ANCHOR_DONE")
    comparison = read_json(run_root / "engineering" / "anchor_comparison_20261016.json")
    checks: dict = {}
    details: dict = {}

    threshold = float(THRESHOLD_DECIMAL)
    for tag, visual_provider in (("a31", "recorded"), ("b17", "reference")):
        receipt_path = run_root / "engineering" / f"{tag}_anchor_receipt_20261016.json"
        receipt = read_json(receipt_path)
        ref_out = Path(receipt["reference"]["output"])
        ynowner_root = Path(receipt["ynowner"]["root"])
        names = list(read_json(run_root / "inputs" / f"{tag}_images_20261016.json")["names"])

        def read_scores(path: Path) -> dict[str, float]:
            with path.open(encoding="utf-8", newline="") as handle:
                reader = csv.reader(handle)
                next(reader, None)
                return {row[0]: float(row[1]) for row in reader}

        per_seed_diffs = {}
        for seed in SEEDS:
            ref_seed = read_scores(ref_out / f"yn_seed{seed}" / "scores_raw.csv")
            new_seed = read_scores(ynowner_root / f"seed{seed}" / "attempt1_20261016" / "scores_raw.csv")
            worst = max(abs(ref_seed[n] - new_seed[n]) for n in names)
            per_seed_diffs[str(seed)] = worst
        yn_mean_ref = {n: sum([read_scores(ref_out / f"yn_seed{s}" / "scores_raw.csv")[n] for s in SEEDS]) / 3.0
                       for n in names}
        yn_mean_new = {n: sum([read_scores(ynowner_root / f"seed{s}" / "attempt1_20261016" / "scores_raw.csv")[n]
                               for s in SEEDS]) / 3.0 for n in names}
        mean_worst = max(abs(yn_mean_ref[n] - yn_mean_new[n]) for n in names)

        with (ref_out / "detailed_scores.csv").open(encoding="utf-8", newline="") as handle:
            ref_detailed = {row["file_name"]: row for row in csv.DictReader(handle)}
        ref_visual = {n: float(ref_detailed[n]["visual_score"]) for n in names}
        if visual_provider == "recorded":
            reuse_visual, _ = load_a31_visual_scores(names)
        else:
            reuse_visual = ref_visual
        visual_worst = max(abs(reuse_visual[n] - ref_visual[n]) for n in names)
        ref_f = {n: (yn_mean_ref[n] + ref_visual[n]) / 2.0 for n in names}
        new_f = {n: (yn_mean_new[n] + reuse_visual[n]) / 2.0 for n in names}
        f_worst = max(abs(ref_f[n] - new_f[n]) for n in names)
        label_diffs = sum(1 for n in names if int(ref_f[n] >= threshold) != int(new_f[n] >= threshold))

        recorded = receipt["per_seed_max_abs_diff"]
        recorded_consistent = all(abs(recorded[k]["max_abs_diff"] - per_seed_diffs[k]) <= 1e-12 for k in recorded)
        checks[f"{tag}_recompute"] = (
            per_seed_diffs and all(v <= ANCHOR_TOLERANCE for v in per_seed_diffs.values())
            and mean_worst <= ANCHOR_TOLERANCE and visual_worst <= ANCHOR_TOLERANCE
            and f_worst <= ANCHOR_TOLERANCE and label_diffs == 0 and recorded_consistent)
        details[tag] = {"per_seed": per_seed_diffs, "yn_mean": mean_worst, "visual": visual_worst,
                        "fused": f_worst, "labels": label_diffs}

        # pixel table recompute
        pixels = pack_io.pixel_fingerprints(run_root, [read_json(run_root / "inputs" / f"{tag}_images_20261016.json")["paths"][i] for i in range(len(names))], label=f"{tag}_reverify")
        recorded_table = read_json(Path(receipt["pixel_fingerprints"]["receipt"]))["table"]
        recomputed_table = pixels["receipt"]["table"]
        pixel_equal = (len(recorded_table) == len(recomputed_table) == len(names)
                       and all(a["decoded_pixel_sha256"] == b["decoded_pixel_sha256"]
                               and a["image_byte_sha256"] == b["image_byte_sha256"]
                               for a, b in zip(recorded_table, recomputed_table)))
        checks[f"{tag}_pixels"] = pixel_equal

        # import-path evidence re-asserted from the recorded receipts on disk
        from .pack_io import _assert_pack_paths  # noqa: PLC0415
        import_paths_ok = True
        for seed_key, worker_receipt in receipt["ynowner"]["worker_receipts"].items():
            _assert_pack_paths(worker_receipt, f"recheck {tag} seed {seed_key}")
        checks[f"{tag}_import_paths"] = import_paths_ok

        ref_receipt = receipt["reference"]["run_receipt"]
        checks[f"{tag}_reference_pack"] = ref_receipt.get("pack_sha256") == read_json(
            run_root / "inputs" / "inputs_manifest_20261016.json")["pack_verify"]["pack_sha256"]

    checks["comparison_binding"] = (
        comparison["a31"]["receipt_sha256"] == read_json(run_root / "engineering" / "a31_anchor_receipt_20261016.json")["receipt_sha256"]
        and comparison["b17"]["receipt_sha256"] == read_json(run_root / "engineering" / "b17_anchor_receipt_20261016.json")["receipt_sha256"])

    if comparison.get("mode") == "reuse_prior_anchor_evidence":
        # CPU evidence-reuse bridge: independent re-check of the pin/byte-identity claims
        bridge = comparison.get("reuse_bridge") or {}
        numeric_ok = bool(bridge.get("numeric_path_files"))
        for relative, entry in (bridge.get("numeric_path_files") or {}).items():
            live = sha256_file(MODULE_DIR / relative)
            if live != entry.get("live_sha256") or live != entry.get("prior_sealed_sha256"):
                numeric_ok = False
        prior_ok = bool(bridge.get("prior_evidence"))
        for label, entry in (bridge.get("prior_evidence") or {}).items():
            pinned = str(PRIOR_ANCHOR_PINS.get(f"{label}_file_sha256"))
            if sha256_file(Path(str(entry["path"]))) != entry["file_sha256"] or pinned != entry["file_sha256"]:
                prior_ok = False
        model_ok = all(sha256_file(PACK_DIR / model["rel"]) == model["sha256"] for model in YN_MODELS)
        copies_ok = bool(bridge.get("copies"))
        for _label, entry in (bridge.get("copies") or {}).items():
            if (sha256_file(Path(str(entry["copy"]))) != entry["copy_sha256"]
                    or entry["source_sha256"] != entry["copy_sha256"]):
                copies_ok = False
        checks["reuse_bridge"] = numeric_ok and prior_ok and model_ok and copies_ok

    failed = [k for k, v in checks.items() if v is not True]
    receipt_doc = {
        "schema_version": 1,
        "scope": f"{SCOPE}_verify_engineering",
        "created_at_utc": utc_now(),
        "pass": not failed,
        "checks": checks,
        "failed": failed,
        "details": details,
    }
    write_json(run_root / "engineering" / "verify_engineering_receipt_20261016.json", receipt_doc)
    if failed:
        raise StateError(f"engineering verification failed: {failed}")
    write_stage_state(run_root, "engineering", "ENGINEERING_VERIFIED",
                      {"receipt": str(run_root / "engineering" / "verify_engineering_receipt_20261016.json")})
    return receipt_doc
