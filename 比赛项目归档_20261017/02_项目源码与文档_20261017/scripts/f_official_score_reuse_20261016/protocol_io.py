"""Protocol loading/validation and the frozen input-member identity conventions.

The member order and hashing conventions reproduce the original C1 chunk plan exactly:
``names_sha256 = sha256(json.dumps(names, ensure_ascii=False))`` and
``members_sha256 = sha256(json.dumps([[name, sha256], ...], ensure_ascii=False))``.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .common import (
    A31_PLAN_PATH,
    A31_PLAN_SHA256,
    ANCHOR_LABEL_DIFFERENCES,
    ANCHOR_TOLERANCE,
    CHUNK_PLAN_PATH,
    CHUNK_PLAN_SHA256,
    FOLDS_CSV_PATH,
    FOLDS_CSV_SHA256,
    INFERENCE,
    InputError,
    MEMBERS_SHA_EXPECTED,
    NAMES_SHA_EXPECTED,
    PACK_DIR,
    PACK_CONFIG_FILE_SHA256,
    PACK_LOGICAL_SHA256,
    PACK_MANIFEST_SHA256,
    PROTOCOL_FILE_SHA256,
    PROTOCOL_PATH,
    SEEDS,
    SHARD_SIZES,
    TEST_COUNT,
    TEST_MANIFEST_PATH,
    TEST_MANIFEST_SHA256,
    THRESHOLD_DECIMAL,
    VISUAL_CSV,
    VISUAL_CSV_SHA256,
    InputError as _IE,  # noqa: F401  (re-export convenience)
    canonical_path_eq,
    json_members_sha256,
    json_names_sha256,
    object_sha,
    read_json,
    sha256_file,
    sha256_text,
)

PROTOCOL_SCOPE = "f_official_score_reuse_20261016"


def load_protocol(path: str | Path = PROTOCOL_PATH) -> tuple[dict, str, str]:
    """Return (protocol_document, protocol_file_sha256, protocol_object_sha256)."""
    payload = Path(path).read_bytes()
    protocol = json.loads(payload.decode("utf-8"))
    file_sha = __import__("hashlib").sha256(payload).hexdigest()
    if canonical_path_eq(path, PROTOCOL_PATH) and file_sha != PROTOCOL_FILE_SHA256:
        raise InputError(f"protocol file sha mismatch vs the published pin: {file_sha}")
    validate_protocol(protocol)
    return protocol, file_sha, object_sha(protocol)


def validate_protocol(protocol: dict) -> None:
    if not isinstance(protocol, dict):
        raise InputError("protocol must be a JSON object")
    if protocol.get("schema_version") != 1:
        raise InputError("protocol schema_version must be 1")
    if protocol.get("scope") != PROTOCOL_SCOPE:
        raise InputError(f"protocol scope mismatch: {protocol.get('scope')}")
    if protocol.get("candidate") != "F_official":
        raise InputError("protocol candidate mismatch")
    if protocol.get("new_training") is not False:
        raise InputError("protocol must forbid training")
    if protocol.get("cloud_paid_execution_authorized") is not False:
        raise InputError("protocol must forbid paid cloud execution")
    if protocol.get("agent_platform_upload_authorized") is not False:
        raise InputError("protocol must forbid agent platform upload")

    pack = protocol["original_pack"]
    if Path(str(pack["path"])) != PACK_DIR:
        raise InputError("protocol pack path drift")
    if pack["manifest_sha256"] != PACK_MANIFEST_SHA256:
        raise InputError("protocol pack manifest sha drift")
    if pack["config_sha256"] != PACK_CONFIG_FILE_SHA256:
        raise InputError("protocol pack config sha drift")
    if pack["logical_pack_sha256"] != PACK_LOGICAL_SHA256:
        raise InputError("protocol logical pack sha drift")

    models = protocol["models"]
    if [int(m["seed"]) for m in models] != list(SEEDS):
        raise InputError("protocol model/seed order drift")

    visual = protocol["visual_model"]
    if visual.get("formal_GPU_recompute") is not False:
        raise InputError("protocol must forbid visual GPU recompute")

    vsrc = protocol["visual_source"]
    if Path(str(vsrc["path"])) != VISUAL_CSV or vsrc["sha256"] != VISUAL_CSV_SHA256:
        raise InputError("protocol visual source drift")
    if str(vsrc["selected_column"]) != "old_visual_score":
        raise InputError("protocol visual column drift")

    fin = protocol["formal_inputs"]
    if str(fin["chunk_plan_sha256"]) != CHUNK_PLAN_SHA256 or str(fin["manifest_sha256"]) != TEST_MANIFEST_SHA256:
        raise InputError("protocol formal input sha drift")
    if [int(x) for x in fin["shard_sizes"]] != list(SHARD_SIZES):
        raise InputError("protocol shard sizes drift")
    if [int(s) for s in fin["seeds_order"]] != list(SEEDS):
        raise InputError("protocol seeds order drift")
    if int(fin["expected_seed_shards"]) != 33:
        raise InputError("protocol shard count drift")

    inf = protocol["inference"]
    for key, expected in INFERENCE.items():
        if key == "device":
            continue
        if inf.get(key) != expected:
            raise InputError(f"protocol inference.{key} drift: {inf.get(key)!r} != {expected!r}")
    if inf.get("matmul_tf32") is not False or inf.get("cudnn_tf32") is not False:
        raise InputError("protocol must require TF32 off")
    if inf.get("cudnn_benchmark") is not False:
        raise InputError("protocol must require cudnn benchmark off")
    if inf.get("automatic_batch_or_precision_fallback") is not False:
        raise InputError("protocol must forbid automatic fallback")

    arith = protocol["arithmetic"]
    if str(arith["threshold_decimal"]) != THRESHOLD_DECIMAL:
        raise InputError("protocol threshold drift")
    if str(arith["comparison"]) != ">=" or arith.get("rounding_before_comparison") is not False:
        raise InputError("protocol comparison rule drift")
    if arith.get("alternate_thresholds_or_weights") is not False:
        raise InputError("protocol must forbid alternate thresholds/weights")

    eng = protocol["engineering"]
    if str(eng["A31_plan_sha256"]) != A31_PLAN_SHA256:
        raise InputError("protocol A31 plan sha drift")
    if str(eng["train_folds_csv_sha256"]) != FOLDS_CSV_SHA256:
        raise InputError("protocol folds sha drift")
    for key, expected in (("max_seed_abs_diff", ANCHOR_TOLERANCE), ("max_YN_mean_abs_diff", ANCHOR_TOLERANCE),
                          ("max_visual_reuse_abs_diff", ANCHOR_TOLERANCE), ("max_fused_abs_diff", ANCHOR_TOLERANCE)):
        if float(eng[key]) != expected:
            raise InputError(f"protocol engineering.{key} drift")
    if int(eng["threshold_label_differences"]) != ANCHOR_LABEL_DIFFERENCES:
        raise InputError("protocol label-difference requirement drift")
    if eng.get("old_visual_probability_bridge_required") is not True:
        raise InputError("protocol bridge requirement missing")
    if eng.get("review_G0_before_formal") is not True:
        raise InputError("protocol G0 gate missing")

    review = protocol["review"]
    if str(review["G0_path"]) != "release/G0_F_official_20261016.json":
        raise InputError("protocol G0 path drift")
    if str(review["G1_path"]) != "acceptance/G1_F_official_20261016.json":
        raise InputError("protocol G1 path drift")
    if review.get("unsigned_draft_only_by_executor") is not True:
        raise InputError("protocol unsigned-draft rule missing")


def load_chunk_plan(path: str | Path = CHUNK_PLAN_PATH, expected_sha: str = CHUNK_PLAN_SHA256) -> tuple[dict, str]:
    actual = sha256_file(path)
    if actual != expected_sha:
        raise InputError(f"chunk plan sha mismatch: {actual}")
    plan = read_json(path)
    if int(plan["expect_count"]) != TEST_COUNT or len(plan["shards"]) != 11:
        raise InputError("chunk plan shape drift")
    return plan, actual


def load_test_manifest(path: str | Path = TEST_MANIFEST_PATH, expected_sha: str = TEST_MANIFEST_SHA256) -> tuple[dict, str]:
    actual = sha256_file(path)
    if actual != expected_sha:
        raise InputError(f"test manifest sha mismatch: {actual}")
    manifest = read_json(path)
    records = manifest.get("records")
    if not isinstance(records, list) or len(records) != TEST_COUNT:
        raise InputError("test manifest record count drift")
    return manifest, actual


def chunk_plan_members(plan: dict) -> tuple[list[str], list[str], list[list[str]]]:
    names = [str(name) for shard in plan["shards"] for name in shard["names"]]
    paths = [str(path) for shard in plan["shards"] for path in shard["paths"]]
    members = [[str(m[0]), str(m[1])] for shard in plan["shards"] for m in shard["members"]]
    return names, paths, members


def verify_member_order_conventions(plan: dict, names: list[str], paths: list[str],
                                    members: list[list[str]], *, expect_count: int = TEST_COUNT) -> dict:
    """Reproduce the original hashing conventions; any drift is a hard identity failure."""
    checks = {
        "names_sha256": {"expected": plan["names_sha256"], "actual": json_names_sha256(names)},
        "paths_sha256": {"expected": plan["paths_sha256"], "actual": sha256_text(json.dumps(paths, ensure_ascii=True))},
    }
    for index, shard in enumerate(plan["shards"]):
        shard_names = [str(n) for n in shard["names"]]
        if "names_sha256" in shard:
            checks[f"shard_{index:02d}_names_sha256"] = {
                "expected": shard["names_sha256"], "actual": json_names_sha256(shard_names)}
        if "members_sha256" in shard:
            shard_members = [[str(m[0]), str(m[1])] for m in shard["members"]]
            checks[f"shard_{index:02d}_members_sha256"] = {
                "expected": shard["members_sha256"], "actual": json_members_sha256(shard_members)}
    failures = [key for key, item in checks.items() if item["expected"] != item["actual"]]
    if failures:
        raise InputError(f"chunk plan hashing convention mismatch: {failures}")
    if len(names) != expect_count or len(paths) != expect_count or len(members) != expect_count:
        raise InputError("member concatenation count drift")
    if [m[0] for m in members] != names:
        raise InputError("members names disagree with names list")
    return {"checks": checks, "failures": failures, "names_sha256": checks["names_sha256"]["actual"]}


def load_a31_plan(path: str | Path = A31_PLAN_PATH, expected_sha: str = A31_PLAN_SHA256) -> tuple[dict, str, list[str], list[list[str]]]:
    actual = sha256_file(path)
    if actual != expected_sha:
        raise InputError(f"A31 plan sha mismatch: {actual}")
    plan = read_json(path)
    if int(plan["expect_count"]) != 31 or [int(s["count"]) for s in plan["shards"]] != [16, 15]:
        raise InputError("A31 plan shape drift")
    names = [str(n) for shard in plan["shards"] for n in shard["names"]]
    members = [[str(m[0]), str(m[1])] for shard in plan["shards"] for m in shard["members"]]
    evidence = verify_member_order_conventions(plan, names, [str(p) for shard in plan["shards"] for p in shard["paths"]],
                                               members, expect_count=31)
    return plan, actual, names, members


def load_folds(path: str | Path = FOLDS_CSV_PATH, expected_sha: str = FOLDS_CSV_SHA256) -> list[dict]:
    actual = sha256_file(path)
    if actual != expected_sha:
        raise InputError(f"train folds csv sha mismatch: {actual}")
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1100:
        raise InputError("train folds csv row count drift")
    for row in rows:
        if row["label"] not in ("0", "1"):
            raise InputError(f"folds label drift: {row}")
    return rows
