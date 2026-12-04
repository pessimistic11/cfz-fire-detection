"""Verify stage (rev2): integrity receipts for produced artifacts (never grants G0/G1 itself).

verify inputs: rev2 source vs its seal, the pinned rev2 protocol file, the frozen base
plan/protocol lineage, member-order conventions and a fresh 32-image byte sample.
verify engineering: environment, pip check, pytest receipt, the evidence-reuse bridge
(recomputed and copy/origin re-hashed), the source diff (recomputed, numeric byte
identity), the anchor rev2 comparison (recomputed from frozen raw), the replay
re-evaluation, and the reused pixel-battery / OOF-diagnostics evidence.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from .common import (
    BASE_PROTOCOL_FILE_SHA256,
    OLD_PLAN_PATH,
    REV2_PROTOCOL_FILE_SHA256,
    SCOPE,
    StateError,
    ensure_dir,
    object_sha,
    read_json,
    sha256_file,
    sha256_text,
    utc_now,
    write_json,
)
from .prepare_stage import load_members, source_release_sha256
from .protocol_io import load_protocol


def _stable_body(doc: dict) -> dict:
    return {
        key: value
        for key, value in doc.items()
        if key != "created_at_utc" and not key.endswith("_sha256")
    }


def _sample_rehash(members: list[dict], sample: int = 32) -> dict:
    rng = random.Random(20261016)
    picked = rng.sample(members, min(sample, len(members)))
    failures = []
    for member in picked:
        actual = sha256_file(member["path"])
        if actual != member["sha256"]:
            failures.append(member["file_name"])
    return {"sampled": len(picked), "failures": failures, "pass": not failures}


def verify_inputs(run_root: Path) -> dict:
    run_root = Path(run_root)
    receipt = read_json(run_root / "inputs" / "prepare_receipt_20261016.json")
    members_identity, members_path = load_members(run_root)
    sealed_dir = run_root / "inputs" / "sealed_20261016"
    source_dir = sealed_dir / "source_snapshot_20261016"
    checks: dict[str, dict] = {}

    checks["members_file_sha"] = {
        "expected": receipt["members_file_sha256"], "actual": sha256_file(members_path),
    }

    sums_lines = (sealed_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    sealed_failures = []
    sealed_names = {
        Path(entry["sealed"]).name
        for entry in receipt["sealed_inputs"].values()
        if isinstance(entry, dict) and "sealed" in entry
    }
    for line in sums_lines:
        digest, name = line.split("  ", 1)
        target = sealed_dir / name if name in sealed_names else source_dir / name
        actual = sha256_file(target)
        if actual != digest:
            sealed_failures.append(name)
    expected_lines = len(sealed_names) + len(receipt["sealed_inputs"]["source"]["files"])
    checks["sealed_sha256sums"] = {
        "entries": len(sums_lines), "expected_entries": expected_lines, "failures": sealed_failures,
    }

    checks["source_release_sha256"] = {
        "expected": receipt["sealed_inputs"]["source"]["source_release_sha256"],
        "actual": source_release_sha256(),
    }
    checks["protocol_pin"] = {
        "expected": REV2_PROTOCOL_FILE_SHA256,
        "sealed_file_actual": sha256_file(Path(receipt["sealed_inputs"]["protocol"]["sealed"])),
        "load_protocol_ok": False,
    }
    try:
        load_protocol()  # enforces the file-sha pin, scope, acceptance 2e-6/1e-6 and revision lineage
        checks["protocol_pin"]["load_protocol_ok"] = True
    except Exception as exc:  # noqa: BLE001 - recorded as evidence
        checks["protocol_pin"]["load_protocol_error"] = str(exc)
    checks["base_protocol_lineage"] = {
        "expected": BASE_PROTOCOL_FILE_SHA256,
        "sealed_file_actual": sha256_file(Path(receipt["sealed_inputs"]["base_protocol"]["sealed"])),
    }
    checks["base_plan_current_file"] = {
        "sealed_actual": sha256_file(Path(receipt["sealed_inputs"]["base_plan"]["sealed"])),
        "current_file_actual": sha256_file(OLD_PLAN_PATH),
    }

    checks["member_order_names_sha256"] = {
        "expected": members_identity["names_sha256"],
        "actual": sha256_text(json.dumps([rec["file_name"] for rec in members_identity["records"]], ensure_ascii=False)),
    }
    sample = _sample_rehash(members_identity["records"])

    ok = (
        checks["members_file_sha"]["expected"] == checks["members_file_sha"]["actual"]
        and not sealed_failures
        and checks["sealed_sha256sums"]["entries"] == expected_lines
        and checks["source_release_sha256"]["expected"] == checks["source_release_sha256"]["actual"]
        and checks["protocol_pin"]["sealed_file_actual"] == REV2_PROTOCOL_FILE_SHA256
        and checks["protocol_pin"]["load_protocol_ok"]
        and checks["base_protocol_lineage"]["sealed_file_actual"] == BASE_PROTOCOL_FILE_SHA256
        and checks["base_plan_current_file"]["sealed_actual"] == checks["base_plan_current_file"]["current_file_actual"]
        and checks["member_order_names_sha256"]["expected"] == checks["member_order_names_sha256"]["actual"]
        and sample["pass"]
    )
    result = {
        "schema_version": 1, "scope": f"{SCOPE}_verify_inputs", "created_at_utc": utc_now(),
        "checks": checks, "image_byte_sample": sample, "pass": ok,
        "notes": ["verify only writes receipts; it never grants G0 engineering release authority"],
    }
    result["receipt_sha256"] = object_sha(result)
    write_json(run_root / "engineering" / "verify_receipt_inputs_20261016.json", result)
    return result


def verify_engineering(run_root: Path) -> dict:
    run_root = Path(run_root)
    engineering = run_root / "engineering"
    checks: dict[str, dict] = {}

    env = read_json(engineering / "environment_20261016.json")
    env_copy = {key: value for key, value in env.items() if key != "environment_sha256"}
    checks["environment_sha"] = {
        "recorded": env["environment_sha256"], "recomputed": object_sha(env_copy),
    }
    checks["pip_check_pass"] = {"value": env["pip_check"]["exit_code"], "pass": env["pip_check"]["exit_code"] == 0}

    pytest_receipt = read_json(engineering / "pytest_receipt_20261016.json")
    checks["pytest_pass"] = {"exit_code": pytest_receipt["exit_code"], "pass": pytest_receipt["pass"]}

    # ---- evidence reuse bridge: recompute and re-hash copies/origins
    from .bridge_stage import build_bridge

    bridge_recorded = read_json(engineering / "evidence_reuse_bridge_20261016.json")
    bridge_recomputed = build_bridge(run_root, write=False)
    bridge_body_match = _stable_body(bridge_recorded) == _stable_body(bridge_recomputed)
    copy_mismatches = []
    for name, entry in bridge_recorded["artifact_copies"].items():
        origin_sha = sha256_file(Path(entry["origin"]))
        copy_sha = sha256_file(Path(entry["copy"]))
        if origin_sha != entry["origin_sha256"] or copy_sha != origin_sha:
            copy_mismatches.append(name)
    for name, entry in bridge_recorded["raw_anchor_files"].items():
        origin_sha = sha256_file(Path(entry["origin"]))
        copy_path = Path(entry["copy"])
        copy_sha = sha256_file(copy_path) if copy_path.is_file() else None
        if origin_sha != entry["origin_sha256"] or copy_sha != origin_sha:
            copy_mismatches.append(f"anchor_raw/{name}")
    checks["evidence_reuse_bridge"] = {
        "pass": bridge_body_match and bridge_recorded["pass"] and not copy_mismatches,
        "body_match": bridge_body_match,
        "recorded_pass": bridge_recorded["pass"],
        "env_reuse_valid": bridge_recorded["environment_comparison"]["env_reuse_valid"],
        "copy_mismatches": copy_mismatches,
    }

    # ---- source diff: recompute, numeric byte identity
    from .source_diff_stage import build_source_diff

    diff_recorded = read_json(engineering / "source_diff_rev2_20261016.json")
    diff_recomputed = build_source_diff()
    checks["source_diff"] = {
        "pass": diff_recomputed["pass"]
        and _stable_body(diff_recorded) == _stable_body(diff_recomputed),
        "body_match": _stable_body(diff_recorded) == _stable_body(diff_recomputed),
        "numeric_files_byte_identical": diff_recomputed["numeric_files_byte_identical"],
        "changed_files": diff_recomputed["counts"]["changed"],
        "added_files": diff_recomputed["counts"]["added"],
        "unclassified": diff_recomputed["unclassified_changes"],
    }

    # ---- anchor rev2 comparison: recompute from frozen raw + coordinator cross-check
    from .anchor_stage import run_anchor_eval

    comparison_recorded = read_json(engineering / "anchor_rev2_comparison_20261016.json")
    comparison_recomputed = run_anchor_eval(run_root, write=False)
    checks["anchor_rev2_comparison"] = {
        "pass": comparison_recomputed["pass"]
        and _stable_body(comparison_recorded) == _stable_body(comparison_recomputed),
        "body_match": _stable_body(comparison_recorded) == _stable_body(comparison_recomputed),
        "recorded_pass": comparison_recorded["pass"],
        "recomputed_pass": comparison_recomputed["pass"],
        "max_single_seed_error_overall": comparison_recomputed["max_single_seed_error_overall"],
        "max_ensemble_error_overall": comparison_recomputed["max_ensemble_error_overall"],
        "old_release_still_stop": comparison_recomputed["old_release"]["unchanged_and_still_stop"],
    }

    # ---- replay re-evaluation: recompute from the signed attempt1 receipt
    from .oof_stage import run_replay_reeval

    replay_recorded = read_json(engineering / "replay_reeval_rev2_20261016.json")
    replay_recomputed = run_replay_reeval(run_root, write=False)
    checks["replay_reeval"] = {
        "pass": replay_recomputed["pass"]
        and _stable_body(replay_recorded) == _stable_body(replay_recomputed),
        "body_match": _stable_body(replay_recorded) == _stable_body(replay_recomputed),
        "bounded_vs_reference": replay_recomputed["bounded_vs_reference_on_this_platform"]["max_abs_diff"],
        "within_tolerance": replay_recomputed["within_tolerance"],
        "label_diffs_zero": replay_recomputed["label_diffs_zero"],
    }

    # ---- reused pixel battery / OOF diagnostics (byte-identical copies)
    battery = read_json(engineering / "reused_from_attempt1_20261016" / "preprocess_battery_20261016.json")
    checks["reused_preprocess_battery"] = {
        "pass": bool(battery["pass"]),
        "cases": len(battery["cases"]),
    }
    oof = read_json(engineering / "reused_from_attempt1_20261016" / "oof_diagnostics_20261016.json")
    checks["reused_oof_table"] = {
        "pass": all(entry["matches_plan_table"] for entry in oof["table"].values()),
        "fsum_exact": oof["fsum_recompute_equals_registered"],
    }

    ok = all((item.get("pass") if "pass" in item else True) for item in checks.values())
    result = {
        "schema_version": 1, "scope": f"{SCOPE}_verify_engineering", "created_at_utc": utc_now(),
        "checks": checks, "pass": bool(ok),
    }
    result["receipt_sha256"] = object_sha(result)
    write_json(engineering / "verify_receipt_engineering_20261016.json", result)
    return result


def verify_generic(run_root: Path, stage: str) -> dict:
    run_root = Path(run_root)
    checks: dict[str, dict] = {}
    if stage == "scores":
        for seed_dir in sorted((run_root / "scores").glob("seed*")):
            for shard_dir in sorted(seed_dir.glob("shard_*")):
                receipt = read_json(shard_dir / "shard_receipt_20261016.json")
                actual = sha256_file(shard_dir / "scores_20261016.jsonl")
                checks[f"{seed_dir.name}/{shard_dir.name}"] = {
                    "state": receipt["state"], "sha_match": actual == receipt["scores_sha256"], "pass": receipt["state"] == "VERIFIED" and actual == receipt["scores_sha256"],
                }
    elif stage == "merged":
        receipt = read_json(run_root / "merged" / "merged_receipt_20261016.json")
        actual = sha256_file(run_root / "merged" / "n3_scores_20261016.csv")
        checks["merged_csv"] = {"sha_match": actual == receipt["csv_sha256"], "rows": receipt["rows"], "pass": actual == receipt["csv_sha256"]}
    elif stage == "acceptance":
        for candidate in ("N3_BASE", "N3_LOW", "N3_HIGH"):
            receipt = read_json(run_root / "acceptance" / f"acceptance_{candidate}_20261016.json")
            actual = sha256_file(run_root / "candidates" / candidate / f"{candidate}_20261016.json")
            checks[candidate] = {"sha_match": actual == receipt["json_sha256"], "decision": receipt["decision"], "pass": actual == receipt["json_sha256"]}
    elif stage == "delivery":
        receipt = read_json(run_root / "delivery" / "delivery_receipt_20261016.json")
        checks["delivery"] = {"state": receipt["state"], "pass": receipt["offline_recheck"]["pass"]}
    else:
        raise StateError(f"unknown verify stage: {stage}")
    ok = all(item.get("pass", False) for item in checks.values()) and bool(checks)
    result = {
        "schema_version": 1, "scope": f"{SCOPE}_verify_{stage}", "created_at_utc": utc_now(),
        "checks": checks, "pass": ok,
    }
    result["receipt_sha256"] = object_sha(result)
    write_json(run_root / "engineering" / f"verify_receipt_{stage}_20261016.json", result)
    return result


def run_verify(run_root: Path, stage: str) -> dict:
    if stage == "inputs":
        return verify_inputs(run_root)
    if stage == "engineering":
        return verify_engineering(run_root)
    return verify_generic(run_root, stage)
