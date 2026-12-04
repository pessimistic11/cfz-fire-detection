"""Protocol loading/validation and the frozen input-member identity conventions.

The member order and hashing conventions reproduce the original C1 chunk plan exactly:
``names_sha256 = sha256(json.dumps(names, ensure_ascii=False))`` and
``members_sha256 = sha256(json.dumps([[name, sha256], ...], ensure_ascii=False))``.
"""
from __future__ import annotations

import json
from pathlib import Path

from .common import (
    BASE_PROTOCOL_FILE_SHA256,
    BASE_STOP_RELEASE_SHA256,
    CHUNK_PLAN_PATH,
    CHUNK_PLAN_SHA256,
    COORDINATOR_RECHECK_SHA256,
    MICROBATCH_ALTERNATIVE,
    MICROBATCH_DEFAULT,
    PROTOCOL_PATH,
    REV2_PROTOCOL_FILE_SHA256,
    SCOPE,
    SEEDS,
    SHARD_SIZE,
    TEST_COUNT,
    TEST_MANIFEST_PATH,
    TEST_MANIFEST_SHA256,
    THRESHOLD_DECIMALS,
    THRESHOLD_IDS,
    InputError,
    object_sha,
    read_json,
    sha256_text,
)

PROTOCOL_SCOPE = "N3_three_fixed_thresholds_official_inference_rev2_20261016"

REQUIRED_PROTOCOL_FIELDS = (
    "schema_version",
    "revision",
    "scope",
    "status",
    "thresholds",
    "seed_order",
    "models",
    "score",
    "predict",
    "inputs",
    "acceptance",
    "forbidden_in_this_scope",
)


def load_protocol(path: str | Path = PROTOCOL_PATH) -> tuple[dict, str, str]:
    """Return (protocol_document, protocol_file_sha256, protocol_object_sha256)."""
    payload = Path(path).read_bytes()
    protocol = json.loads(payload.decode("utf-8"))
    file_sha = __import__("hashlib").sha256(payload).hexdigest()
    if Path(path) == PROTOCOL_PATH and file_sha != REV2_PROTOCOL_FILE_SHA256:
        raise InputError(f"rev2 protocol file sha mismatch vs the published pin: {file_sha}")
    object_sha_value = object_sha(protocol)
    validate_protocol(protocol)
    return protocol, file_sha, object_sha_value


def validate_protocol(protocol: dict) -> None:
    if not isinstance(protocol, dict):
        raise InputError("protocol must be a JSON object")
    missing = [field for field in REQUIRED_PROTOCOL_FIELDS if field not in protocol]
    if missing:
        raise InputError(f"protocol missing fields: {missing}")
    if protocol["schema_version"] != 1:
        raise InputError("protocol schema_version must be 1")
    if protocol["scope"] != PROTOCOL_SCOPE:
        raise InputError(f"protocol scope mismatch: {protocol['scope']}")
    if protocol["new_training"] is not False or protocol["modify_original_N3_freeze"] is not False:
        raise InputError("protocol must forbid training and freeze edits")
    if protocol["threshold_selection_uses_official_N3_scores"] is not False:
        raise InputError("protocol must forbid official-score threshold selection")

    entries = protocol["thresholds"]
    if [entry["id"] for entry in entries] != list(THRESHOLD_IDS):
        raise InputError("protocol threshold ids/order mismatch")
    for entry in entries:
        expected = THRESHOLD_DECIMALS[entry["id"]]
        if str(entry["value_decimal"]) != expected:
            raise InputError(f"threshold {entry['id']} decimal drift: {entry['value_decimal']}")
    if protocol["decision_rule"] != "int(unrounded_ensemble_score >= float(value_decimal))":
        raise InputError("decision rule drift")

    if tuple(int(seed) for seed in protocol["seed_order"]) != tuple(SEEDS):
        raise InputError("seed order drift")
    models = protocol["models"]
    if len(models) != 3:
        raise InputError("model list drift")
    for model, expected_seed in zip(models, SEEDS):
        path = str(model["path"])
        if f"seed{expected_seed}" not in path:
            raise InputError(f"model list order drift: {path} does not name seed{expected_seed}")
        if len(str(model["sha256"])) != 64:
            raise InputError("model sha256 must be full length")

    predict = protocol["predict"]
    expected_predict = {
        "imgsz": 640,
        "conf": 0.001,
        "iou": 0.7,
        "max_det": 300,
        "half": False,
        "augment": False,
        "agnostic_nms": False,
        "rect": True,
        "microbatch_default": MICROBATCH_DEFAULT,
        "microbatch_alternative": MICROBATCH_ALTERNATIVE,
        "microbatch_alternative_requires_prior_anchor_pass": True,
        "mixed_configured_microbatch_caches_forbidden": True,
        "output_shard_members": SHARD_SIZE,
        "models_run_serially": True,
        "matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
    }
    for key, expected in expected_predict.items():
        if predict.get(key) != expected:
            raise InputError(f"predict.{key} drift: {predict.get(key)!r} != {expected!r}")
    if predict.get("same_shapes_scope") != "all decoded input members, fixed across microbatches":
        raise InputError("same_shapes_scope drift")

    inputs = protocol["inputs"]
    if int(inputs["test_count"]) != TEST_COUNT:
        raise InputError("test count drift")
    if inputs["test_manifest_sha256"] != TEST_MANIFEST_SHA256:
        raise InputError("manifest sha drift in protocol")
    if inputs["ordered_plan_sha256"] != CHUNK_PLAN_SHA256:
        raise InputError("chunk plan sha drift in protocol")

    acceptance = protocol["acceptance"]
    for key in (
        "preprocessing_pixels_exact",
        "strict_integer_binary_labels",
        "independent_recompute_required",
        "formal_scoring_requires_G0_release",
        "submission_requires_per_candidate_G1_acceptance",
        "deduplicate_identical_label_maps",
        "deduplicate_against_previously_submitted_maps",
        "prepare_and_merge_rehash_actual_image_bytes",
    ):
        if acceptance.get(key) is not True:
            raise InputError(f"acceptance.{key} must be true")
    if int(acceptance.get("strict_filename_count", -1)) != TEST_COUNT:
        raise InputError("acceptance.strict_filename_count must be the frozen test count")
    if float(acceptance.get("current_platform_reference_max_abs_score_error", -1)) != 2e-6:
        raise InputError("anchor tolerance drift")
    if int(acceptance.get("three_threshold_anchor_label_differences", -1)) != 0:
        raise InputError("anchor label-difference requirement drift")
    if float(acceptance.get("ensemble_reference_max_abs_score_error", -1)) != 1e-6:
        raise InputError("ensemble tolerance drift")
    if int(acceptance.get("ensemble_three_threshold_anchor_label_differences", -1)) != 0:
        raise InputError("ensemble anchor label-difference requirement drift")

    revision = protocol["revision"]
    if str(revision.get("base_protocol_sha256")) != BASE_PROTOCOL_FILE_SHA256:
        raise InputError("revision.base_protocol_sha256 drift")
    if str(revision.get("base_stop_release_sha256")) != BASE_STOP_RELEASE_SHA256:
        raise InputError("revision.base_stop_release_sha256 drift")
    if revision.get("post_engineering_revision_disclosed") is not True:
        raise InputError("revision disclosure flag missing")
    if revision.get("formal_scoring_requires_fresh_rev2_G0") is not True:
        raise InputError("revision fresh-G0 flag missing")
    if str(revision.get("raw_evidence_recheck_sha256")) != COORDINATOR_RECHECK_SHA256:
        raise InputError("revision.raw_evidence_recheck_sha256 drift")


def load_chunk_plan(path: str | Path = CHUNK_PLAN_PATH, expected_sha: str = CHUNK_PLAN_SHA256) -> tuple[dict, str]:
    from .common import sha256_file

    actual = sha256_file(path)
    if actual != expected_sha:
        raise InputError(f"chunk plan sha mismatch: {actual}")
    plan = read_json(path)
    if int(plan["expect_count"]) != TEST_COUNT or len(plan["shards"]) != 11:
        raise InputError("chunk plan shape drift")
    if int(plan["per_shard"]) != SHARD_SIZE:
        raise InputError("chunk plan per_shard drift")
    return plan, actual


def load_test_manifest(path: str | Path = TEST_MANIFEST_PATH, expected_sha: str = TEST_MANIFEST_SHA256) -> tuple[dict, str]:
    from .common import sha256_file

    actual = sha256_file(path)
    if actual != expected_sha:
        raise InputError(f"test manifest sha mismatch: {actual}")
    manifest = read_json(path)
    records = manifest.get("records")
    if not isinstance(records, list) or len(records) != TEST_COUNT:
        raise InputError("test manifest record count drift")
    return manifest, actual


def chunk_plan_members(plan: dict) -> tuple[list[str], list[str], list[list[str]]]:
    """Return (names, paths, members) concatenated over shards in frozen order."""
    names = [str(name) for shard in plan["shards"] for name in shard["names"]]
    paths = [str(path) for shard in plan["shards"] for path in shard["paths"]]
    members = [[str(m[0]), str(m[1])] for shard in plan["shards"] for m in shard["members"]]
    return names, paths, members


def verify_member_order_conventions(plan: dict, names: list[str], paths: list[str], members: list[list[str]]) -> dict:
    """Reproduce the original hashing conventions; any drift is a hard identity failure."""
    checks = {
        "names_sha256": {"expected": plan["names_sha256"], "actual": sha256_text(json.dumps(names, ensure_ascii=False))},
        "paths_sha256": {"expected": plan["paths_sha256"], "actual": sha256_text(json.dumps(paths, ensure_ascii=True))},
    }
    for index, shard in enumerate(plan["shards"]):
        shard_names = [str(n) for n in shard["names"]]
        shard_members = [[str(m[0]), str(m[1])] for m in shard["members"]]
        checks[f"shard_{index:02d}_names_sha256"] = {
            "expected": shard["names_sha256"],
            "actual": sha256_text(json.dumps(shard_names, ensure_ascii=False)),
        }
        checks[f"shard_{index:02d}_members_sha256"] = {
            "expected": shard["members_sha256"],
            "actual": sha256_text(json.dumps(shard_members, ensure_ascii=False)),
        }
    failures = [key for key, item in checks.items() if item["expected"] != item["actual"]]
    if failures:
        raise InputError(f"chunk plan hashing convention mismatch: {failures}")
    if len(names) != TEST_COUNT or len(paths) != TEST_COUNT or len(members) != TEST_COUNT:
        raise InputError("member concatenation count drift")
    if [m[0] for m in members] != names:
        raise InputError("members names disagree with names list")
    return {"checks": checks, "failures": failures, "names_sha256": checks["names_sha256"]["actual"]}


def member_concat_sha(names: list[str], members: list[list[str]]) -> str:
    """Canonical member identity of the full ordered member set."""
    return object_sha({"names_sha256": sha256_text(json.dumps(names, ensure_ascii=False)), "members": members})
