"""D independent readers for agent A's published artifacts (2026-10-14).

Re-derives every check from A's actual on-disk schemas — plan JSON (`shards`),
per-shard state and receipt, run manifest, merged receipt (`bindings`/`artifacts`)
— without importing or calling any A code. All hashes are recomputed from real
bytes here; recorded SHA strings are only ever compared against recomputation.

A's canonical object hash convention (re-derived here):
  object_sha(value) == sha256(json.dumps(value, sort_keys=True,
                                       ensure_ascii=True, allow_nan=False).encode())
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from scripts.competition_acceptance_20261014.acceptance_core_20261014 import (  # noqa
    AcceptanceFailure,
    C1_THRESHOLD,
    V_OFFICIAL_PACK_SHA,
    V_EXTERNAL_PACK_SHA,
    load_json_strict,
    sha256_file,
)

A_PLAN_SCOPE = "competition_execution_20261014_plan"
A_RUN_SCOPE = "competition_execution_20261014_run"
A_SHARD_SCOPE = "competition_execution_20261014_shard"
A_MERGED_SCOPE = "competition_execution_20261014_merged"
A_VERIFY_SCOPE = "competition_execution_20261014_verify"

C1_FUSION_FORMULA = "c1_score = (float(p_old) + float(p_ext)) / 2.0"
C1_ENTRY_MODULE = "scripts.c1_combined_delivery_20261011.run_c1"
C1_COMBINED_LOGICAL_SHA = "efd77395c583bd6a7c1182ae4c5a404186405768960adb16d54a429ff7aa2eb9"
C1_COMBINED_MANIFEST_SHA = "fc069fa73162cfc9bb85d63a2dbed92f05c51136f1b20acd4a48ddff8d1d9ddf"
C1_THRESHOLD_REPR = "0.013605316169559956"

REQUIRED_SHARD_ARTIFACTS = (
    "c1/predictions_20261011.csv",
    "c1/submission_20261011.json",
    "c1/run_receipt_20261011.json",
    "c1/branch_V_official/detailed_scores.csv",
    "c1/branch_V_official/run_receipt.json",
    "c1/branch_V_external/predictions_20261009.csv",
    "c1/branch_V_external/predict_receipt_20261009.json",
    "c1_run.log",
    "chunk_images_20261014.json",
)

BINDING_RETRY_KEYS = ("plan_sha256", "package_logical_sha256",
                      "combined_manifest_sha256", "source_sha256",
                      "environment_sha256", "acceptance_receipt_sha256",
                      "entry_module", "python")


def object_sha(value) -> str:
    """A's canonical hash convention, re-derived independently."""
    raw = json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _sorted_names(names, what):
    if not isinstance(names, list) or not names:
        raise AcceptanceFailure(what + " must be a non-empty array")
    for name in names:
        if not isinstance(name, str) or not name:
            raise AcceptanceFailure(what + " contains an invalid name")
    if list(names) != sorted(names):
        raise AcceptanceFailure(what + " are not in Unicode ascending order")
    return list(names)


def _pair_names_and_shas(members, names, what):
    if not isinstance(members, list) or len(members) != len(names):
        raise AcceptanceFailure(what + " members/name count mismatch")
    for member, name in zip(members, names):
        if not isinstance(member, list) or len(member) != 2 \
                or member[0] != str(member[0]) or member[1] != str(member[1]) \
                or member[0] != name or len(member[1]) != 64:
            raise AcceptanceFailure(
                what + " member pair malformed: %r" % (member,) if isinstance(member, list)
                else what + " member pair malformed")
    return members


# ---------------------------------------------------------------- plan

def _is_low64_hex(value):
    return isinstance(value, str) and len(value) == 64 \
        and all(c in "0123456789abcdef" for c in value)


def load_a_plan(plan_path, expect_count=None, expect_shard_count=None,
                verify_manifest_file=False):
    """Load and verify A's chunk plan: geometry, per-shard digests, identity."""
    plan = load_json_strict(plan_path)
    if plan.get("schema_version") != 1 or plan.get("scope") != A_PLAN_SCOPE:
        raise AcceptanceFailure("plan scope/schema mismatch")
    mode = plan.get("mode")
    if mode not in ("formal", "engineering"):
        raise AcceptanceFailure("plan mode invalid: %r" % (mode,))
    shards = plan.get("shards")
    split = plan.get("split")
    if not isinstance(shards, list) or not shards:
        raise AcceptanceFailure("plan shards must be a non-empty array")
    if not isinstance(split, list) or len(split) != len(shards):
        raise AcceptanceFailure("plan split/shards length mismatch")
    for index, shard in enumerate(shards):
        if shard.get("index") != index or shard.get("name") != "shard_%02d" % index:
            raise AcceptanceFailure("shard identity mismatch at slot %d" % index)
        if shard.get("count") != split[index]:
            raise AcceptanceFailure("shard %d count != split" % index)
        names = _sorted_names(shard.get("names"), "shard %d" % index)
        # R supplement: a shard declaring count=N must actually carry N members;
        # digest self-consistency alone cannot vouch for the declared geometry.
        if len(names) != shard["count"]:
            raise AcceptanceFailure(
                "shard %d carries %d names but declares count %d"
                % (index, len(names), shard["count"]))
        _pair_names_and_shas(shard.get("members"), names, "shard %d" % index)
        paths = shard.get("paths")
        if not isinstance(paths, list) or len(paths) != len(names):
            raise AcceptanceFailure("shard %d paths mismatch" % index)
        if [Path(p).name for p in paths] != names:
            raise AcceptanceFailure("shard %d path basenames mismatch names" % index)
        if shard.get("names_sha256") != object_sha(names):
            raise AcceptanceFailure("shard %d names_sha256 drift" % index)
        members_sha = shard.get("members_sha256")
        if members_sha != object_sha(shard.get("members")):
            raise AcceptanceFailure("shard %d members_sha256 drift" % index)
    if expect_shard_count is not None and len(shards) != expect_shard_count:
        raise AcceptanceFailure(
            "plan has %d shards, expected %d" % (len(shards), expect_shard_count))
    if any(not isinstance(n, int) or isinstance(n, bool) or n <= 0 for n in split):
        raise AcceptanceFailure("split values must be positive integers")
    count = plan.get("expect_count")
    if count != sum(split):
        raise AcceptanceFailure("plan expect_count != sum(split)")
    # D-F4: the two pinned geometries are verified against actual members, not
    # merely claimed count/split fields (R swapped 16+15 -> 15+16 and D accepted).
    if count == 31:
        want_split = [16, 15]
    elif count == 5313:
        want_split = [512] * 10 + [193]
    else:
        raise AcceptanceFailure("plan reports unsupported image count: %r" % (count,))
    if split != want_split:
        raise AcceptanceFailure(
            "plan split %r != pinned geometry %r for count %r" % (split, want_split, count))
    if expect_count is not None and count != expect_count:
        raise AcceptanceFailure("plan count mismatch")
    if plan.get("shard_count") != len(shards):
        raise AcceptanceFailure("plan shard_count mismatch")
    ordered = []
    for shard in shards:
        ordered.extend(shard["names"])
    if len(set(ordered)) != len(ordered):
        raise AcceptanceFailure("plan members repeat across shards")
    if plan.get("names_sha256") != object_sha(sorted(ordered)):
        raise AcceptanceFailure("plan names_sha256 drift")
    if plan.get("names_sha256") != object_sha(ordered):
        raise AcceptanceFailure("plan global ordering is not the shard order")
    paths_all = [p for shard in shards for p in (shard.get("paths") or [])]
    if plan.get("paths_sha256") != object_sha(sorted(paths_all)) \
            or plan.get("paths_sha256") != object_sha(paths_all):
        raise AcceptanceFailure("plan paths_sha256 drift")
    entry = plan.get("entry") or {}
    if entry.get("candidate") != "C1" or entry.get("threshold_repr") != C1_THRESHOLD_REPR \
            or not entry.get("module") or not entry.get("package"):
        raise AcceptanceFailure("plan entry identity mismatch")
    manifest = plan.get("manifest") or {}
    has_manifest = manifest.get("sha256") is not None or manifest.get("path") is not None
    if has_manifest:
        if manifest.get("count") != count or not _is_low64_hex(manifest.get("sha256")):
            raise AcceptanceFailure("plan manifest identity fields malformed")
        if verify_manifest_file and manifest.get("path"):
            if sha256_file(manifest["path"]) != manifest.get("sha256"):
                raise AcceptanceFailure("plan manifest file drift on disk")
    elif plan.get("mode") == "formal":
        raise AcceptanceFailure("formal plan must carry its manifest binding")
    # engineering 5313 interface trees (A's real CPU synthetic products) may
    # omit the manifest binding: the frozen-identity gate sits in the official
    # CLI branch, never on the engineering loader itself.
    return plan


def plan_member_names(plan):
    names = []
    for shard in plan["shards"]:
        names.extend(shard["names"])
    return names


# ---------------------------------------------------------------- shard bundle

def load_a_shard_bundle(shard_dir, plan, shard_index, expect_entry_module=None,
                        expect_bindings=None, expect_plan_file_sha=None,
                        pending_a05_ok=False, expect_branch_identity=False):
    """Read A's per-shard state machine artifacts and verify them by recomputation.

    pending_a05_ok=True also relaxes the strict shard binding-set comparison that
    depends on A-03 (shard plan_sha256 vs the plan file actually passed); the
    runner CLI never sets it. Both relaxations append to a pending fact list
    carried on the returned bundle, never shifting numeric checks.

    expect_branch_identity=True additionally checks the two branch receipts
    against the real frozen branch packs (V_official/V_external) and the V_external
    dual-TF32 runtime lock; candidate/pass/image-count fields are checked in both
    modes (D-F3).
    """
    shard_dir = Path(shard_dir)
    plan_shard = plan["shards"][shard_index]
    shard_name = "shard_%02d" % shard_index
    pending = []
    state_path = shard_dir / "chunk_state.json"
    receipt_path = shard_dir / "shard_receipt_20261014.json"
    c1_csv_path = shard_dir / "c1" / "predictions_20261011.csv"
    submission_path = shard_dir / "c1" / "submission_20261011.json"
    c1_receipt_path = shard_dir / "c1" / "run_receipt_20261011.json"
    chunk_images_path = shard_dir / "chunk_images_20261014.json"

    state = load_json_strict(state_path)
    receipt = load_json_strict(receipt_path)
    for document, origin in ((state, "chunk_state"), (receipt, "shard_receipt")):
        if document.get("scope") != A_SHARD_SCOPE:
            raise AcceptanceFailure("%s scope mismatch in %s" % (origin, shard_name))
        if document.get("index") != shard_index or document.get("shard") != shard_name:
            raise AcceptanceFailure("%s shard identity mismatch in %s"
                                    % (origin, shard_name))
        if document.get("state") != "VERIFIED":
            raise AcceptanceFailure(
                "%s is %r, only VERIFIED shards may be consumed"
                % (origin, document.get("state")))
        if document.get("count") != plan_shard["count"]:
            raise AcceptanceFailure(
                "%s count mismatch in %s" % (origin, shard_name))
        if document.get("candidate") not in (None, "C1"):
            raise AcceptanceFailure("%s candidate mismatch in %s"
                                    % (origin, shard_name))
    if receipt.get("threshold_repr") != C1_THRESHOLD_REPR:
        raise AcceptanceFailure("shard %d threshold_repr drift" % shard_index)
    if state.get("receipt_sha256") != sha256_file(receipt_path):
        raise AcceptanceFailure(
            "chunk_state receipt_sha256 does not match shard_receipt bytes in %s"
            % shard_name)
    names = plan_shard["names"]
    if receipt.get("names_sha256") != object_sha(names) \
            or state.get("names_sha256") != object_sha(names):
        raise AcceptanceFailure("shard %d names_sha256 drift" % shard_index)
    for field in ("plan_sha256",):
        if state.get(field) != receipt.get(field):
            raise AcceptanceFailure(
                "state/receipt %s divergence in shard %s" % (field, shard_name))
        if expect_plan_file_sha is not None and receipt.get(field) != expect_plan_file_sha:
            if not pending_a05_ok:
                raise AcceptanceFailure(
                    "shard %d %s does not match the plan file bytes (A-03 must "
                    "be fixed before strict consumption)" % (shard_index, field))
            pending.append({"pending": "A-03_state_and_bindings_plan_sha",
                            "shard": shard_name,
                            "recorded_value": receipt.get(field),
                            "actual_plan_sha256": expect_plan_file_sha})
        if expect_bindings is not None and expect_bindings.get(field) is not None \
                and receipt.get(field) != expect_bindings[field]:
            if not pending_a05_ok:
                raise AcceptanceFailure(
                    "shard %d %s vs merged bindings drift" % (shard_index, field))
            pending.append({"pending": "A-03_shard_vs_bindings_plan_sha",
                            "shard": shard_name})
    for field in ("package_logical_sha256", "combined_manifest_sha256",
                  "source_sha256", "environment_sha256", "entry_module", "python"):
        if state.get(field) != receipt.get(field):
            raise AcceptanceFailure(
                "state/receipt %s divergence in shard %s" % (field, shard_name))
        if expect_bindings is not None and expect_bindings.get(field) is not None \
                and receipt.get(field) != expect_bindings[field]:
            raise AcceptanceFailure(
                "shard %d %s vs merged bindings drift" % (shard_index, field))
    acceptance_state = state.get("acceptance_receipt_sha256")
    acceptance_receipt = receipt.get("acceptance_receipt_sha256")
    if acceptance_state != acceptance_receipt:
        raise AcceptanceFailure(
            "state/receipt acceptance divergence in shard %s" % shard_name)
    if expect_bindings is not None:
        merged_acceptance = expect_bindings.get("acceptance_receipt_sha256")
        if merged_acceptance is not None and acceptance_receipt != merged_acceptance:
            raise AcceptanceFailure(
                "shard %d acceptance receipt binding drift" % shard_index)
        if merged_acceptance is None and acceptance_receipt is not None:
            raise AcceptanceFailure(
                "shard %d carries an acceptance receipt the merged run lacks"
                % shard_index)
    mode_state = state.get("mode")
    if receipt.get("mode") is not None and receipt.get("mode") != mode_state:
        raise AcceptanceFailure("state/receipt mode divergence in shard %s" % shard_name)
    mode_receipt = receipt.get("mode") or mode_state

    artifacts = receipt.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise AcceptanceFailure("shard %d receipt lacks artifacts" % shard_index)
    for relative in REQUIRED_SHARD_ARTIFACTS:
        if relative not in artifacts:
            raise AcceptanceFailure("shard %d lacks required artifact %s"
                                    % (shard_index, relative))
    for relative, digest in artifacts.items():
        target = shard_dir / relative
        if not target.is_file():
            raise AcceptanceFailure("shard %d artifact missing on disk: %s"
                                    % (shard_index, relative))
        if sha256_file(target) != digest:
            raise AcceptanceFailure("shard %d artifact sha drift: %s"
                                    % (shard_index, relative))
    inputs = receipt.get("inputs") or {}
    if inputs.get("images_list_sha256") != artifacts["chunk_images_20261014.json"] \
            or inputs.get("images_list_sha256") != state.get("images_list_sha256"):
        raise AcceptanceFailure("shard %d images list binding divergence" % shard_index)
    if inputs.get("count") != plan_shard["count"]:
        raise AcceptanceFailure("shard %d inputs count mismatch" % shard_index)
    images = load_json_strict(chunk_images_path)
    if not isinstance(images, list) or len(images) != plan_shard["count"]:
        raise AcceptanceFailure("chunk_images length mismatch in %s" % shard_name)
    if [Path(p).name for p in images] != names:
        raise AcceptanceFailure(
            "chunk_images members mismatch the plan names in %s" % shard_name)
    c1_result = receipt.get("c1_result") or {}
    labels_positive = c1_result.get("labels_positive")
    if not isinstance(labels_positive, int) or isinstance(labels_positive, bool) \
            or labels_positive < 0:
        raise AcceptanceFailure("shard %d labels_positive malformed" % shard_index)

    branch_off_receipt = load_json_strict(
        shard_dir / "c1" / "branch_V_official" / "run_receipt.json")
    branch_ext_receipt = load_json_strict(
        shard_dir / "c1" / "branch_V_external" / "predict_receipt_20261009.json")
    if branch_off_receipt.get("candidate") != "V_official" \
            or branch_ext_receipt.get("candidate") != "V_external":
        raise AcceptanceFailure("branch receipt candidate drift in %s" % shard_name)
    if branch_off_receipt.get("pass") is not True \
            or branch_ext_receipt.get("pass") is not True:
        raise AcceptanceFailure("branch receipt pass is not boolean true in %s"
                                % shard_name)
    if branch_off_receipt.get("n_images") != plan_shard["count"] \
            or branch_ext_receipt.get("images") != plan_shard["count"]:
        raise AcceptanceFailure("branch receipt image count mismatch in %s"
                                % shard_name)
    for label, digest in (("V_official", branch_off_receipt.get("pack_sha256")),
                          ("V_external", branch_ext_receipt.get("pack_sha256"))):
        if not _is_low64_hex(digest):
            raise AcceptanceFailure(
                "branch %s pack sha malformed in %s" % (label, shard_name))
    if expect_branch_identity:
        if branch_off_receipt.get("pack_sha256") != V_OFFICIAL_PACK_SHA:
            raise AcceptanceFailure(
                "V_official branch pack sha is not the frozen pack in %s" % shard_name)
        if branch_ext_receipt.get("pack_sha256") != V_EXTERNAL_PACK_SHA:
            raise AcceptanceFailure(
                "V_external branch pack sha is not the frozen pack in %s" % shard_name)
        lock = branch_ext_receipt.get("runtime_lock")
        if not isinstance(lock, dict) or lock.get("matmul_tf32") is not False \
                or lock.get("cudnn_tf32") is not False \
                or lock.get("eval_mode") is not True:
            raise AcceptanceFailure(
                "V_external runtime dual-TF32 lock (both false, eval on) drifted "
                "in %s" % shard_name)

    branch_scores = {
        "old": load_a_branch_scores(shard_dir / "c1" / "branch_V_official"
                                    / "detailed_scores.csv", names),
        "ext": load_a_branch_scores(shard_dir / "c1" / "branch_V_external"
                                    / "predictions_20261009.csv", names),
    }
    if expect_entry_module is not None:
        for document in (state, receipt):
            if document.get("entry_module") != expect_entry_module:
                raise AcceptanceFailure(
                    "shard %s entry_module mismatch in %s; got %r"
                    % (shard_name, "state/receipt", document.get("entry_module")))
    return {
        "shard_dir": shard_dir, "shard_name": shard_name, "index": shard_index,
        "names": names, "state": state, "receipt": receipt,
        "state_path": state_path, "receipt_path": receipt_path,
        "artifact_paths": {relative: shard_dir / relative
                           for relative in artifacts},
        "branch_scores": branch_scores,
        "labels_positive_claimed": labels_positive,
        "mode": mode_receipt,
        "c1_csv": c1_csv_path, "submission": submission_path,
        "c1_receipt": c1_receipt_path,
        "pending": pending,
    }


def load_a_branch_scores(path, expected_names=None):
    """Read one raw branch CSV (visual_score) with member-name column detection."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = _csv_reader(handle)
        header = next(reader, None)
        if not header:
            raise AcceptanceFailure("empty branch CSV: " + str(path))
        header = [column.strip("\ufeff") for column in header]
        if "visual_score" not in header:
            raise AcceptanceFailure("branch CSV lacks visual_score: %r" % (header,))
        name_column = None
        for candidate in ("file_name", "filename", "image", "image_name", "name"):
            if candidate in header:
                name_column = candidate
                break
        if name_column is None:
            raise AcceptanceFailure("branch CSV name column unknown: %r" % (header,))
        score_index = header.index("visual_score")
        name_index = header.index(name_column)
        scores = {}
        for fields in reader:
            if not fields or all(not field.strip() for field in fields):
                continue
            if len(fields) <= max(name_index, score_index):
                raise AcceptanceFailure("short branch CSV row in " + str(path))
            name = fields[name_index]
            if not name:
                raise AcceptanceFailure("branch CSV has an empty member name")
            if name in scores:
                raise AcceptanceFailure("branch CSV repeats member: " + name)
            value = float(fields[score_index])
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise AcceptanceFailure(
                    "branch score outside [0,1] or non-finite for %s" % name)
            scores[name] = value
    if expected_names is not None:
        missing = sorted(set(expected_names) - set(scores))
        extra = sorted(set(scores) - set(expected_names))
        if missing or extra:
            raise AcceptanceFailure(
                "branch CSV membership mismatch: missing=%d %s... extra=%d %s..."
                % (len(missing), missing[:3], len(extra), extra[:3]))
    return scores


def _csv_reader(handle):
    import csv
    return csv.reader(handle)


# ---------------------------------------------------------------- merged receipt

def load_a_merged_receipt(merged_dir, plan_path, plan, expect_mode=None,
                          pending_a05_ok=False):
    """Read A's merged receipt (new schema) and verify it by recomputation.

    pending_a05_ok=True (interface calibration only) records the pre-fix
    formal_test_inference_started value instead of raising; the runner CLI never
    sets it, so real acceptance stays strict about A-05.
    """
    merged_dir = Path(merged_dir)
    receipt_path = merged_dir / "merged_run_receipt_20261014.json"
    csv_path = merged_dir / "predictions_20261014.csv"
    submission_path = merged_dir / "submission_20261014.json"
    receipt = load_json_strict(receipt_path)
    pending = []
    if receipt.get("schema_version") != 1 \
            or receipt.get("scope") != A_MERGED_SCOPE:
        raise AcceptanceFailure("merged receipt scope/schema mismatch")
    if receipt.get("candidate") != "C1" \
            or receipt.get("threshold_repr") != C1_THRESHOLD_REPR \
            or receipt.get("formula") != C1_FUSION_FORMULA:
        raise AcceptanceFailure("merged receipt identity mismatch")
    if receipt.get("pass") is not True:
        raise AcceptanceFailure(
            "merged receipt pass is not boolean true: %r" % (receipt.get("pass"),))
    mode = receipt.get("mode")
    if mode not in ("formal", "engineering"):
        raise AcceptanceFailure("merged receipt mode invalid: %r" % (mode,))
    if expect_mode is not None and mode != expect_mode:
        raise AcceptanceFailure(
            "merged receipt mode %r != expected %r" % (mode, expect_mode))
    started = receipt.get("formal_test_inference_started")
    if mode == "formal" and started is not True:
        raise AcceptanceFailure(
            "formal merged receipt must record formal_test_inference_started=true")
    if mode == "engineering" and started is not False:
        if not pending_a05_ok:
            raise AcceptanceFailure(
                "engineering merged receipt must not claim formal inference "
                "started before the A-05 fix lands")
        pending.append({"pending": "A-05_formal_test_inference_started",
                        "recorded_value": started})
    names = plan_member_names(plan)
    if receipt.get("images") != len(names):
        raise AcceptanceFailure("merged receipt images mismatch")
    if receipt.get("names_sha256") != object_sha(sorted(names)):
        raise AcceptanceFailure("merged receipt names_sha256 drift")
    if receipt.get("plan_sha256") != sha256_file(plan_path):
        raise AcceptanceFailure("merged plan_sha256 drift")
    bindings = receipt.get("bindings")
    if not isinstance(bindings, dict):
        raise AcceptanceFailure("merged receipt lacks bindings")
    for key in BINDING_RETRY_KEYS:
        if key not in bindings:
            raise AcceptanceFailure("merged receipt bindings lacks " + key)
    if mode == "formal":
        if bindings.get("package_logical_sha256") != C1_COMBINED_LOGICAL_SHA:
            raise AcceptanceFailure("formal merged package identity is not frozen C1")
        if bindings.get("combined_manifest_sha256") != C1_COMBINED_MANIFEST_SHA:
            raise AcceptanceFailure(
                "formal merged combined manifest identity is not frozen C1")
    else:
        for key in ("package_logical_sha256", "combined_manifest_sha256"):
            value = bindings.get(key)
            if not isinstance(value, str) or len(value) != 64 \
                    or any(c not in "0123456789abcdef" for c in value):
                raise AcceptanceFailure("engineering merged %s not hex64" % key)
    plan_sha_value = receipt.get("plan_sha256")
    if bindings.get("plan_sha256") != plan_sha_value:
        raise AcceptanceFailure("merged plan_sha256 top-level vs bindings drift")
    artifacts = receipt.get("artifacts")
    if not isinstance(artifacts, dict) or set(artifacts) != {
            "predictions_20261014.csv", "submission_20261014.json"}:
        raise AcceptanceFailure("merged receipt artifacts incomplete")
    for name, digest in artifacts.items():
        target = merged_dir / name
        if not target.is_file():
            raise AcceptanceFailure("merged artifact missing on disk: " + name)
        if sha256_file(target) != digest:
            raise AcceptanceFailure("merged artifact sha drift: " + name)
    shard_rows = receipt.get("shards")
    if not isinstance(shard_rows, list) or len(shard_rows) != len(plan["shards"]):
        raise AcceptanceFailure("merged shards length mismatch")
    seen_ids = set()
    for row, plan_shard in zip(shard_rows, plan["shards"]):
        shard_name = row.get("shard")
        if shard_name != plan_shard["name"] or shard_name in seen_ids:
            raise AcceptanceFailure("merged shard rows identity/sequence malformed")
        seen_ids.add(shard_name)
        if row.get("count") != plan_shard["count"]:
            raise AcceptanceFailure("merged shard row count mismatch")
        for field in ("receipt_sha256", "state_sha256", "shard_predictions_sha256"):
            if not _is_low64_hex(row.get(field)):
                raise AcceptanceFailure(
                    "merged shard row %s malformed for %s" % (field, shard_name))
    labels_positive = receipt.get("labels_positive")
    if not isinstance(labels_positive, int) or isinstance(labels_positive, bool) \
            or labels_positive < 0:
        raise AcceptanceFailure("merged labels_positive malformed")
    return {
        "merged_dir": merged_dir, "receipt": receipt, "csv": csv_path,
        "submission": submission_path, "mode": mode, "names": names,
        "bindings": bindings, "labels_positive_claimed": labels_positive,
        "shard_rows": shard_rows,
        "pending": pending,
    }


# ---------------------------------------------------------------- run manifest

def load_a_run_manifest(path, merged_receipt, environment_path=None):
    manifest = load_json_strict(path)
    if manifest.get("schema_version") != 1 or manifest.get("scope") != A_RUN_SCOPE:
        raise AcceptanceFailure("run manifest scope/schema mismatch")
    env_receipt_sha = manifest.get("environment_receipt_sha256")
    # D-F3: the recorded environment receipt SHA is checked against the
    # environment file bytes, not merely displayed.
    if not _is_low64_hex(env_receipt_sha):
        raise AcceptanceFailure("run manifest environment_receipt_sha256 malformed")
    if environment_path is not None and env_receipt_sha != sha256_file(environment_path):
        raise AcceptanceFailure(
            "run manifest environment_receipt_sha256 != environment file bytes")
    manifest_bindings = manifest.get("bindings")
    if not isinstance(manifest_bindings, dict):
        raise AcceptanceFailure("run manifest lacks bindings")
    merged_bindings = merged_receipt["bindings"]
    for key in BINDING_RETRY_KEYS:
        if key in merged_bindings:
            if manifest_bindings.get(key) != merged_bindings[key]:
                raise AcceptanceFailure(
                    "run manifest vs merged binding drift: %s" % key)
    if manifest_bindings.get("mode") != merged_receipt["mode"]:
        raise AcceptanceFailure(
            "run manifest mode drift: %r vs %r"
            % (manifest_bindings.get("mode"), merged_receipt["mode"]))
    return manifest


def verify_a_source_binding(source_binding_path, bindings):
    """Re-hash every file of A's source tree; source_sha256 is object_sha(files)."""
    source = load_json_strict(source_binding_path)
    root = Path(source.get("root") or "")
    files = source.get("files")
    if not isinstance(files, dict) or not files:
        raise AcceptanceFailure("source binding files malformed")
    for relative, digest in files.items():
        target = root / relative
        if not target.is_file():
            raise AcceptanceFailure("source file missing: " + str(target))
        if sha256_file(target) != digest:
            raise AcceptanceFailure("source file drift: " + str(target))
    recomputed_source = object_sha(files)
    if source.get("source_sha256") != recomputed_source:
        raise AcceptanceFailure("source_sha256 is not object_sha(files)")
    recorded = bindings.get("source_sha256")
    if recorded is not None and recorded != recomputed_source:
        raise AcceptanceFailure("merged source binding drift")
    return {"root": str(root), "files": len(files),
            "source_sha256": recomputed_source}


def check_a_environment(environment_path, bindings):
    """A's environment object: core content hash is object_sha(core), written into
    both the self field and every binding; file bytes never enter the binding."""
    environment = load_json_strict(environment_path)
    core = environment.get("core") or {}
    if not isinstance(core, dict) or not core:
        raise AcceptanceFailure("environment core malformed")
    version_short = str(core.get("python_version_short", core.get("python_version", "")))
    if not version_short.startswith("3.11."):
        raise AcceptanceFailure("environment python prefix not 3.11.x")
    self_digest = environment.get("environment_sha256")
    if self_digest != object_sha(core):
        raise AcceptanceFailure("environment self hash is not object_sha(core)")
    recorded = bindings.get("environment_sha256")
    if recorded is not None and recorded != self_digest:
        raise AcceptanceFailure("environment binding drift")
    return {"python_version_short": version_short,
            "environment_sha256": self_digest}


# ---------------------------------------------------------------- review receipt

REVIEW_REQUIRED_FIELDS = {
    "candidate": "C1",
    "threshold": 0.013605316169559956,
    "anchor_images": 31,
    "anchor_label_changes": 0,
    "review_decision": "ACCEPT_FOR_OFFICIAL_INFERENCE",
    "allow_formal_test_inference": True,
    "allow_training": False,
    "allow_cloud_paid_execution": False,
    "allow_platform_submission": False,
}


REVIEW_BINDING_SEMANTICS = (
    # semantic -> (alias keys, kind). kind "exact": every recorded value must
    # equal the value D recomputed from real files. kind "presence": every
    # recorded value must be a full hex64 SHA (value provable elsewhere).
    ("source_object",
     ("A_source_sha256", "source_sha256"), "exact"),
    ("test_manifest",
     ("test_manifest_sha256", "official_test_manifest_sha256",
      "test_members_sha256"), "exact"),
    ("combined_manifest", ("combined_manifest_sha256",), "exact"),
    ("combined_package", ("combined_pack_sha256", "package_logical_sha256"), "exact"),
    ("formal_plan", ("formal_plan_sha256", "plan_sha256"), "exact"),
    ("environment_object",
     ("environment_object_sha256", "environment_sha256"), "exact"),
    ("anchor31_receipt",
     ("anchor31_receipt_sha256", "anchor_receipt_sha256"), "presence"),
    ("d_engineering_receipt",
     ("d_engineering_receipt_sha256", "d_engineering_verification_sha256"),
     "presence"),
)


def check_a_review_receipt(review_path, actuals):
    """D-F2: strict R1 acceptance semantics for an official final.

    Every mandated value is compared by type and exact value against what D
    recomputed from the real files (actuals); recorded review bindings are never
    trusted as display-only strings. The review file bytes must be bound by the
    merged run's acceptance_receipt_sha256 binding (non-null, exact).
    """
    review = load_json_strict(review_path)
    if review.get("pass") is not True:
        raise AcceptanceFailure(
            "review receipt pass is not boolean true: %r" % (review.get("pass"),))
    candidate = review.get("candidate")
    if not isinstance(candidate, str) or candidate != "C1":
        raise AcceptanceFailure(
            "review receipt candidate mismatch: %r" % (candidate,))
    threshold = review.get("threshold")
    if isinstance(threshold, bool) or threshold not in \
            (C1_THRESHOLD_REPR, C1_THRESHOLD):
        raise AcceptanceFailure(
            "review receipt threshold mismatch: %r" % (threshold,))
    for field in ("anchor_images", "anchor_label_changes"):
        value = review.get(field)
        if not isinstance(value, int) or isinstance(value, bool) \
                or value != REVIEW_REQUIRED_FIELDS[field]:
            raise AcceptanceFailure(
                "review receipt field %s is %r, must be %r (strict int)"
                % (field, value, REVIEW_REQUIRED_FIELDS[field]))
    if review.get("review_decision") != "ACCEPT_FOR_OFFICIAL_INFERENCE":
        raise AcceptanceFailure(
            "review receipt review_decision is %r" % (review.get("review_decision"),))
    if review.get("allow_formal_test_inference") is not True:
        raise AcceptanceFailure(
            "review receipt allow_formal_test_inference is %r"
            % (review.get("allow_formal_test_inference"),))
    for field in ("allow_training", "allow_cloud_paid_execution",
                  "allow_platform_submission"):
        if review.get(field) is not False:
            raise AcceptanceFailure(
                "review receipt %s is %r, must be exactly false"
                % (field, review.get(field)))
    bindings = review.get("bindings")
    if not isinstance(bindings, dict) or not bindings:
        raise AcceptanceFailure("review receipt lacks a bindings object")
    for semantic, aliases, kind in REVIEW_BINDING_SEMANTICS:
        recorded = [bindings[alias] for alias in aliases if alias in bindings]
        if not recorded:
            raise AcceptanceFailure(
                "review bindings lack semantic %s (aliases %r)"
                % (semantic, aliases))
        for value in recorded:
            if not _is_low64_hex(value):
                raise AcceptanceFailure(
                    "review binding %s is not a full hex64 SHA: %r"
                    % (semantic, value))
            if kind == "exact":
                want = actuals.get(semantic)
                if want is None:
                    raise AcceptanceFailure(
                        "review binding %s required but no recomputed actual was "
                        "supplied" % semantic)
                if value != want:
                    raise AcceptanceFailure(
                        "review binding %s (%s) drifts from the recomputed actual"
                        % (semantic, value))
    bound = actuals.get("acceptance_receipt_sha256")
    if not _is_low64_hex(bound):
        raise AcceptanceFailure(
            "official acceptance requires the merged run to bind a non-null "
            "acceptance receipt SHA")
    if sha256_file(review_path) != bound:
        raise AcceptanceFailure(
            "review receipt bytes drift from the merged acceptance binding")
    return {"pass": True,
            "bindings_verified": [semantic for semantic, _, _ in REVIEW_BINDING_SEMANTICS]}


# ---------------------------------------------------------------- closure / ids

def check_ids_exhaustive(ids, expected):
    """IDs must equal the expected id set exactly: no dupes/gaps/negatives/extra."""
    if not isinstance(ids, (list, tuple, set)) or len(ids) != len(set(ids)):
        raise AcceptanceFailure("shard id list contains duplicates")
    ids = sorted(ids)
    if len(ids) != len(expected):
        raise AcceptanceFailure(
            "shard ids %r != expected %r" % (ids, sorted(expected)))
    for got, want in zip(ids, sorted(expected)):
        if got != want:
            raise AcceptanceFailure(
                "shard ids %r != expected %r" % (ids, sorted(expected)))
    return ids


def verify_directory_deduplication(entries):
    """--chunk entries may not repeat directories."""
    normalized = []
    for path in entries:
        normalized.append(Path(path).resolve())
    if len(normalized) != len(set(normalized)):
        raise AcceptanceFailure("duplicate shard directory passed")
    return normalized


def plan_geometry_for_mode(mode, expect_count):
    """Expected (shard count, split) for the two pinned geometries."""
    if expect_count == 5313:
        split = [512] * 10 + [193]
    elif expect_count == 31:
        split = [16, 15]
    else:
        raise AcceptanceFailure("unsupported geometry count: %d" % expect_count)
    if mode == "formal" and expect_count != 5313:
        raise AcceptanceFailure("formal mode requires the 5313-image geometry")
    if mode == "engineering" and expect_count != 31:
        raise AcceptanceFailure("engineering mode requires the 31-image geometry")
    return len(split), split
