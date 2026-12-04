"""Verify stage: integrity receipts for produced artifacts (never grants G0/G1 itself)."""
from __future__ import annotations

import json
import random
from pathlib import Path

from .common import (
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
    checks: dict[str, dict] = {}

    checks["members_file_sha"] = {
        "expected": receipt["members_file_sha256"], "actual": sha256_file(members_path),
    }
    sums_lines = (sealed_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    sealed_failures = []
    for line in sums_lines:
        digest, name = line.split("  ", 1)
        target = sealed_dir / name
        if name == Path(receipt["sealed_inputs"]["plan"]["sealed"]).name:
            actual = sha256_file(target)
        elif name == Path(receipt["sealed_inputs"]["protocol"]["sealed"]).name:
            actual = sha256_file(target)
        else:
            actual = sha256_file(sealed_dir / "source_snapshot_20261016" / name)
        if actual != digest:
            sealed_failures.append(name)
    checks["sealed_sha256sums"] = {"entries": len(sums_lines), "failures": sealed_failures}
    checks["source_release_sha256"] = {
        "expected": receipt["sealed_inputs"]["source"]["source_release_sha256"],
        "actual": source_release_sha256(),
    }
    checks["member_order_names_sha256"] = {
        "expected": members_identity["names_sha256"],
        "actual": sha256_text(json.dumps([rec["file_name"] for rec in members_identity["records"]], ensure_ascii=False)),
    }
    sample = _sample_rehash(members_identity["records"])

    ok = (
        checks["members_file_sha"]["expected"] == checks["members_file_sha"]["actual"]
        and not sealed_failures
        and checks["source_release_sha256"]["expected"] == checks["source_release_sha256"]["actual"]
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

    battery = read_json(engineering / "preprocess_battery_20261016.json")
    from .battery_stage import _run_case

    battery_root = engineering / "battery_images_20261016"
    recomputed_cases = {}
    for case in battery["cases"]:
        paths = [battery_root / name for name in case.get("member_files", [])]
        if len(paths) != case["members"] or not all(path.is_file() for path in paths):
            recomputed_cases[case["case"]] = {"recomputable": False}
            continue
        rerun = _run_case(case["case"], paths, case["microbatch"], battery_root)
        recomputed_cases[case["case"]] = {
            "recomputable": True,
            "reference_tensor_sha256_match": rerun["reference_tensor_sha256"] == case["reference_tensor_sha256"],
            "pixels_exact": rerun["pixels_exact"],
        }
    checks["preprocess_battery_rerun"] = {
        "cases": recomputed_cases,
        "pass": all(
            not item.get("recomputable") or (item["reference_tensor_sha256_match"] and item["pixels_exact"])
            for item in recomputed_cases.values()
        ) and battery["pass"],
    }

    comparison = read_json(engineering / "anchor_comparison_20261016.json")
    from .anchor_stage import compare_anchor_runs

    recomputed = compare_anchor_runs(run_root, write=False)
    recomputed_body = {k: v for k, v in recomputed.items() if k not in ("created_at_utc", "comparison_sha256")}
    recorded_body = {k: v for k, v in comparison.items() if k not in ("created_at_utc", "comparison_sha256")}
    checks["anchor_comparison_recompute"] = {
        "pass": recomputed_body == recorded_body,
        "recorded_pass": comparison["pass"],
        "recomputed_pass": recomputed["pass"],
    }

    oof = read_json(engineering / "oof_diagnostics_20261016.json")
    checks["oof_table"] = {
        "pass": all(entry["matches_plan_table"] for entry in oof["table"].values()),
        "fsum_exact": oof["fsum_recompute_equals_registered"],
    }
    replay = read_json(engineering / "oof_replay_20261016.json")
    checks["oof_replay"] = {
        "pass": replay["pass"],
        "tool_exit": replay.get("historical_tool", {}).get("exit_code"),
    }

    ok = all(
        (item.get("pass") if "pass" in item else True) for item in checks.values()
    )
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
