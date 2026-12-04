"""D independent readers for A's CPU portfolio tool (2026-10-14 supplement).

Re-derives every check from A's actual on-disk portfolio artifacts — the
portfolio manifest (scope competition_portfolio_20261014_manifest), per-candidate
derive receipts/submissions, the duplicates document and the frozen C1-derived
branch sources — without importing or calling any A code. The list semantics R
ported from its six manifest-integrity probes are enforced here independently:
a fixed canonical registry, exact selected/candidate set equality, strict bools
for pass/complete, per-candidate field equality against recomputation and the
required disclaimer language for engineering products.

Frozen candidate rules (fixed before any formal inference / submission):
  V_official: old visual_score >= 0.014730332884937525
  V_external: ext visual_score >= 0.009277916047722101
  V_OR : old>=T_old or  ext>=T_ext (priority 4)
  V_AND: old>=T_old and ext>=T_ext (priority 7, optional)
"""
from __future__ import annotations

from pathlib import Path

from scripts.competition_acceptance_20261014.acceptance_core_20261014 import (  # noqa
    AcceptanceFailure,
    C1_THRESHOLD_REPR,
    load_json_strict,
    sha256_file,
)
from scripts.competition_acceptance_20261014.a_schema_20261014 import (  # noqa
    _is_low64_hex,
    check_a_environment,
    load_a_run_manifest,
    load_a_shard_bundle,
    object_sha,
    plan_member_names,
)

PORTFOLIO_MANIFEST_SCOPE = "competition_portfolio_20261014_manifest"
PORTFOLIO_DERIVE_SCOPE = "competition_portfolio_20261014_derive"
PORTFOLIO_DUP_SCOPE = "competition_portfolio_20261014_manifest_duplicates"

THRESHOLD_OLD = 0.014730332884937525
THRESHOLD_EXT = 0.009277916047722101
THRESHOLD_OLD_REPR = "0.014730332884937525"
THRESHOLD_EXT_REPR = "0.009277916047722101"

ENGINEERING_PLAN_SHA = "625b7805289fe36d8992094a9b0082a5cc427ccd81b2c3438fc6e9e05dceb818"
FORMAL_PLAN_SHA = "939eb562e6e808b423df7991659e19579666c4bc231e0fc582ab7080856f75ee"

REQUIRED_BOUNDARY_PHRASES = ("NOT an official test result",
                             "NOT a submission approval")

CANONICAL_REGISTRY = {
    "V_external": {"kind": "branch", "branch": "V_external",
                   "formula": "ext_visual_score >= " + THRESHOLD_EXT_REPR,
                   "optional": False, "priority": 2,
                   "threshold_repr": THRESHOLD_EXT_REPR},
    "V_official": {"kind": "branch", "branch": "V_official",
                   "formula": "old_visual_score >= " + THRESHOLD_OLD_REPR,
                   "optional": False, "priority": 3,
                   "threshold_repr": THRESHOLD_OLD_REPR},
    "V_OR": {"kind": "binary", "op": "or",
             "formula": ("(old_visual_score >= " + THRESHOLD_OLD_REPR
                         + ") or (ext_visual_score >= " + THRESHOLD_EXT_REPR + ")"),
             "optional": False, "priority": 4,
             "threshold_old_repr": THRESHOLD_OLD_REPR,
             "threshold_ext_repr": THRESHOLD_EXT_REPR},
    "V_AND": {"kind": "binary", "op": "and",
              "formula": ("(old_visual_score >= " + THRESHOLD_OLD_REPR
                          + ") and (ext_visual_score >= " + THRESHOLD_EXT_REPR + ")"),
              "optional": True, "priority": 7,
              "threshold_old_repr": THRESHOLD_OLD_REPR,
              "threshold_ext_repr": THRESHOLD_EXT_REPR},
}


def _strict_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


APPROVED_PORTFOLIO_SOURCE_SHA = \
    "3c408487783d4dc90e1947d19fd0f0c86bda1090f59d0159721c2ad81245091c"


def _verify_portfolio_source(source, fixture=False, source_root=None):
    """Independently verify the portfolio tool's own source binding (D-02): the
    files object digest, the reviewed v2 source object, and every member file
    SHA on disk. Never display-accepted."""
    if not isinstance(source, dict) or not isinstance(source.get("files"), dict) \
            or not source["files"]:
        raise AcceptanceFailure("portfolio source mapping malformed")
    digest = object_sha(source["files"])
    if digest != source.get("source_sha256"):
        raise AcceptanceFailure("portfolio source sha differs from files object")
    if not fixture:
        if digest != APPROVED_PORTFOLIO_SOURCE_SHA:
            raise AcceptanceFailure(
                "portfolio source is not the reviewed v2 identity")
        root = (Path(source_root) if source_root is not None else
                Path(__file__).resolve().parents[1] / "competition_portfolio_20261014")
        root = root.resolve()
        for relative, expected in source["files"].items():
            member = (root / relative).resolve()
            if not member.is_relative_to(root) or not member.is_file() \
                    or sha256_file(member) != expected:
                raise AcceptanceFailure(
                    "portfolio source member drift: " + str(relative))
    return source


def candidate_rule(name, p_old, p_ext):
    """Recompute a candidate's per-image labels from raw branch scores. C1 uses
    the fused mean >= the frozen C1 threshold; both branch maps are required."""
    if name == "C1":
        return {key: int((float(p_old[key]) + float(p_ext[key])) / 2.0
                         >= _c1_threshold()) for key in p_old}
    spec = CANONICAL_REGISTRY[name]
    if spec["kind"] == "branch":
        source = p_ext if spec["branch"] == "V_external" else p_old
        threshold = THRESHOLD_EXT if spec["branch"] == "V_external" else THRESHOLD_OLD
        return {key: int(float(value) >= threshold)
                for key, value in source.items()}
    old = {key: int(float(value) >= THRESHOLD_OLD) for key, value in p_old.items()}
    ext = {key: int(float(value) >= THRESHOLD_EXT) for key, value in p_ext.items()}
    if spec["op"] == "or":
        return {key: int(old[key] or ext[key]) for key in old}
    return {key: int(old[key] and ext[key]) for key in old}


def _c1_threshold():
    from scripts.competition_acceptance_20261014.acceptance_core_20261014 import (
        C1_THRESHOLD)
    return C1_THRESHOLD


def load_branch_scores_from_run_root(run_root, plan):
    """Recompute the full-branch score maps A derives from, straight from the
    per-shard raw branch CSVs of the referenced run root."""
    old, ext = {}, {}
    for index in range(len(plan["shards"])):
        bundle = load_a_shard_bundle(run_root / "chunks" / ("shard_%02d" % index),
                                     plan, index)
        old.update(bundle["branch_scores"]["old"])
        ext.update(bundle["branch_scores"]["ext"])
    return {"old": old, "ext": ext}


def verify_portfolio_manifest(manifest_path, expect_mode="engineering",
                              run_root=None, plan=None, fixture=False,
                              environment_path=None, portfolio_source_root=None):
    """Read A's portfolio manifest and verify every recorded semantic against
    fixed constants or recomputation — candidate rules, registry, identity
    chain and disclaimer language (R review §2 independently enforced here)."""
    manifest_path = Path(manifest_path)
    manifest = load_json_strict(manifest_path)
    if manifest.get("scope") != PORTFOLIO_MANIFEST_SCOPE \
            or manifest.get("schema_version") != 1:
        raise AcceptanceFailure("portfolio manifest scope/schema mismatch")
    if manifest.get("pass") is not True:
        raise AcceptanceFailure("portfolio manifest pass is not boolean true")
    mode = manifest.get("mode")
    if mode not in ("engineering", "formal"):
        raise AcceptanceFailure("portfolio manifest mode invalid: %r" % (mode,))
    if expect_mode is not None and mode != expect_mode:
        raise AcceptanceFailure("portfolio manifest mode %r != expected %r"
                                % (mode, expect_mode))
    started = manifest.get("formal_test_inference_started")
    boundary = str(manifest.get("boundary") or "")
    if mode == "engineering":
        if started is not False:
            raise AcceptanceFailure(
                "engineering portfolio must record formal_test_inference_started=false")
        for phrase in REQUIRED_BOUNDARY_PHRASES:
            if phrase not in boundary:
                raise AcceptanceFailure(
                    "engineering portfolio boundary lacks required disclaimer %r"
                    % (phrase,))
    elif started is not True:
        raise AcceptanceFailure(
            "formal portfolio must record formal_test_inference_started=true")
    if type(manifest.get("complete")) is not bool:
        raise AcceptanceFailure("portfolio complete is not a strict boolean")
    if manifest.get("missing"):
        raise AcceptanceFailure("portfolio manifest reports missing pieces: %r"
                                % (manifest.get("missing"),))
    if manifest.get("c1_threshold_repr") != C1_THRESHOLD_REPR:
        raise AcceptanceFailure("portfolio c1_threshold_repr drift")

    plan_sha = manifest.get("plan_sha256")
    if not _is_low64_hex(plan_sha):
        raise AcceptanceFailure("portfolio plan sha malformed")
    want_plan_sha = FORMAL_PLAN_SHA if mode == "formal" else ENGINEERING_PLAN_SHA
    if not fixture and plan_sha != want_plan_sha:
        raise AcceptanceFailure("portfolio plan sha is not the frozen %s plan" % mode)

    portfolio_source = _verify_portfolio_source(
        manifest.get("portfolio_source_binding"), fixture=fixture,
        source_root=portfolio_source_root)

    run_manifest = None
    source_sha_recomputed = None
    if run_root is not None:
        run_root = Path(run_root)
        if manifest.get("run_manifest_sha256") != sha256_file(
                run_root / "run_manifest_20261014.json"):
            raise AcceptanceFailure(
                "portfolio run_manifest_sha256 != run manifest file bytes")
        run_manifest = load_a_run_manifest(
            run_root / "run_manifest_20261014.json",
            {"bindings": manifest["bindings"], "mode": mode},
            environment_path=environment_path
            if environment_path is not None
            else run_root / "environment_20261014.json")
        inline = run_manifest.get("source_binding") or {}
        if inline.get("files"):
            source_sha_recomputed = object_sha(inline["files"])
            if inline.get("source_sha256") != source_sha_recomputed:
                raise AcceptanceFailure("run manifest inline source binding drift")
        recorded_source = manifest["bindings"].get("source_sha256")
        if recorded_source is not None:
            if source_sha_recomputed is None \
                    or recorded_source != source_sha_recomputed:
                raise AcceptanceFailure(
                    "portfolio bindings source sha != recomputed source identity")
        check_a_environment(environment_path if environment_path is not None
                            else run_root / "environment_20261014.json",
                            manifest["bindings"])

    if manifest.get("registry") != CANONICAL_REGISTRY:
        raise AcceptanceFailure("portfolio registry is not the fixed canonical table")
    selected = manifest.get("selected")
    if not isinstance(selected, list) or not selected:
        raise AcceptanceFailure("portfolio selected must be a non-empty list")
    seen = set()
    for name in selected:
        if not isinstance(name, str) or name not in CANONICAL_REGISTRY:
            raise AcceptanceFailure("portfolio selected carries unregistered %r"
                                    % (name,))
        if name in seen:
            raise AcceptanceFailure("portfolio selected repeats %r" % (name,))
        seen.add(name)
    candidates = manifest.get("candidates")
    if not isinstance(candidates, dict) or set(candidates) != seen:
        raise AcceptanceFailure(
            "portfolio candidate records do not exactly match the selected set")
    for name, record in candidates.items():
        spec = CANONICAL_REGISTRY[name]
        if record.get("kind") != spec["kind"] \
                or record.get("formula") != spec["formula"] \
                or record.get("optional") != spec["optional"] \
                or record.get("priority") != spec["priority"]:
            raise AcceptanceFailure("candidate %s metadata drift" % name)
        thresholds = record.get("thresholds") or {}
        if spec["kind"] == "branch":
            threshold = THRESHOLD_EXT if spec["branch"] == "V_external" else THRESHOLD_OLD
            if thresholds.get("threshold") != threshold:
                raise AcceptanceFailure("candidate %s threshold drift" % name)
        elif thresholds.get("V_official") != THRESHOLD_OLD \
                or thresholds.get("V_external") != THRESHOLD_EXT:
            raise AcceptanceFailure("binary candidate %s thresholds drift" % name)
        submission = record.get("submission") or {}
        receipt = record.get("receipt") or {}
        for binding in (submission, receipt):
            if not isinstance(binding.get("path"), str) or not binding["path"]:
                raise AcceptanceFailure(
                    "candidate %s artifact binding malformed" % name)
            if not _is_low64_hex(binding.get("sha256")):
                raise AcceptanceFailure(
                    "candidate %s artifact sha malformed" % name)
        if not _strict_int(record.get("images")) \
                or not _strict_int(record.get("labels_positive")):
            raise AcceptanceFailure(
                "candidate %s images/labels_positive must be strict integers" % name)
        if plan is not None and record.get("images") != len(plan_member_names(plan)):
            raise AcceptanceFailure("candidate %s images != plan member count" % name)

    duplicates_path = manifest.get("duplicates")
    if not isinstance(duplicates_path, str) or not duplicates_path:
        raise AcceptanceFailure("portfolio duplicates field malformed")
    duplicate_pairs = manifest.get("duplicate_pairs")
    allowed_pair_members = set(selected) | {"C1"}
    # D-01: an empty duplicates list is legitimate when no two candidates
    # agree; the expected pairs are derived from recomputed labels later.
    if not isinstance(duplicate_pairs, list):
        raise AcceptanceFailure("portfolio duplicate_pairs malformed")
    for pair in duplicate_pairs:
        if not isinstance(pair, dict) \
                or not isinstance(pair.get("candidates"), list) \
                or len(pair["candidates"]) != 2 \
                or not set(pair["candidates"]) <= allowed_pair_members \
                or not _strict_int(pair.get("rows")):
            raise AcceptanceFailure("portfolio duplicate_pairs entry malformed")

    c1_reference = manifest.get("c1_reference") or {}
    if c1_reference.get("kind") != "reference" \
            or not isinstance(c1_reference.get("note"), str) \
            or not isinstance(c1_reference.get("merged_dir"), str) \
            or not _strict_int(c1_reference.get("labels_positive")) \
            or set(c1_reference.get("artifacts") or {}) != {
                "submission_20261014.json", "predictions_20261014.csv"}:
        raise AcceptanceFailure("portfolio c1_reference malformed")
    merged_receipt = c1_reference.get("merged_receipt") or {}
    if not isinstance(merged_receipt.get("path"), str) \
            or not _is_low64_hex(merged_receipt.get("sha256")):
        raise AcceptanceFailure(
            "portfolio c1_reference merged receipt binding malformed")
    return {"manifest": manifest, "manifest_path": manifest_path,
            "root_dir": manifest_path.parent, "mode": mode,
            "selected": list(selected), "candidates": candidates,
            "plan_sha": plan_sha, "duplicates_path": duplicates_path,
            "duplicate_pairs": duplicate_pairs, "c1_reference": c1_reference,
            "bindings": manifest.get("bindings") or {}, "run_root": run_root,
            "run_manifest_sha256": manifest.get("run_manifest_sha256"),
            "portfolio_source_binding": portfolio_source,
            "names": plan_member_names(plan) if plan is not None else None,
            "labels": None}


def compute_document_labels(document, branch_scores):
    """Attach independently recomputed per-image labels for C1 (reference) and
    every selected candidate to the working document."""
    labels = {"C1": candidate_rule("C1", branch_scores["old"], branch_scores["ext"])}
    for name in document["selected"]:
        labels[name] = candidate_rule(name, branch_scores["old"], branch_scores["ext"])
    document["labels"] = labels
    return labels


def verify_portfolio_tree(manifest_path, plan_path, run_root,
                          expect_mode="engineering", fixture=False,
                          environment_path=None, portfolio_source_root=None):
    """One-shot independent acceptance of a portfolio tree: manifest semantics,
    raw-branch recomputation, per-candidate end-to-end equality, duplicates and
    the C1 reference. Raises AcceptanceFailure on the first violation."""
    from scripts.competition_acceptance_20261014.a_schema_20261014 import (
        load_a_plan)
    try:
        plan = load_a_plan(plan_path, expect_count=31, expect_shard_count=2)
        shard_count = 2
    except AcceptanceFailure:
        plan = load_a_plan(plan_path, expect_count=5313, expect_shard_count=11)
        shard_count = 11
    document = verify_portfolio_manifest(manifest_path,
                                         expect_mode=expect_mode,
                                         run_root=run_root, plan=plan,
                                         fixture=fixture,
                                         environment_path=environment_path,
                                         portfolio_source_root=portfolio_source_root)
    document["plan_shards"] = plan["shards"]
    branch_scores = load_branch_scores_from_run_root(Path(run_root), plan)
    compute_document_labels(document, branch_scores)
    verified = {}
    for name in document["selected"]:
        verified[name] = verify_portfolio_candidate(name, document)
    duplicates = verify_duplicates_document(document)
    c1_reference = verify_c1_reference(document, branch_scores)
    return {"document": document, "plan_shard_count": shard_count,
            "branch_images": len(branch_scores["old"]),
            "candidates": verified, "duplicates": duplicates,
            "c1_reference": c1_reference}


def verify_portfolio_candidate(selected_name, document):
    """Recompute one candidate end-to-end from raw branch score maps; compares
    the candidate record, strict-integer submission JSON and the receipt."""
    record = document["candidates"][selected_name]
    spec = CANONICAL_REGISTRY[selected_name]
    labels = document["labels"][selected_name]
    if record.get("images") != len(document["names"]):
        raise AcceptanceFailure("candidate %s images mismatch" % selected_name)
    if record.get("labels_positive") != sum(labels.values()):
        raise AcceptanceFailure("candidate %s labels_positive drift" % selected_name)
    submission_path = document["root_dir"] / record["submission"]["path"]
    if record["submission"]["sha256"] != sha256_file(submission_path):
        raise AcceptanceFailure("candidate %s submission sha drift" % selected_name)
    submission = load_json_strict(submission_path)
    if not isinstance(submission, dict) or set(submission) != set(document["names"]):
        raise AcceptanceFailure("candidate %s submission membership mismatch"
                                % selected_name)
    for name, value in submission.items():
        if type(value) is not int or value not in (0, 1):
            raise AcceptanceFailure(
                "candidate %s submission label %r is not a strict 0/1 integer"
                % (selected_name, name))
        if submission[name] != labels[name]:
            raise AcceptanceFailure(
                "candidate %s submission label drift at %s" % (selected_name, name))
    receipt_path = document["root_dir"] / record["receipt"]["path"]
    if record["receipt"]["sha256"] != sha256_file(receipt_path):
        raise AcceptanceFailure("candidate %s receipt sha drift" % selected_name)
    receipt = load_json_strict(receipt_path)
    if receipt.get("scope") != PORTFOLIO_DERIVE_SCOPE \
            or receipt.get("candidate") != selected_name \
            or receipt.get("kind") != spec["kind"] \
            or receipt.get("mode") != document["mode"] \
            or receipt.get("formula") != spec["formula"]:
        raise AcceptanceFailure("candidate %s receipt identity drift" % selected_name)
    if receipt.get("pass") is not True:
        raise AcceptanceFailure("candidate %s receipt pass is not true" % selected_name)
    if receipt.get("portfolio_source_binding") != document["portfolio_source_binding"]:
        raise AcceptanceFailure(
            "candidate %s portfolio source binding drift" % selected_name)
    if receipt.get("bindings") != document["bindings"]:
        raise AcceptanceFailure(
            "candidate %s dependency bindings drift" % selected_name)
    if receipt.get("plan_sha256") != document["plan_sha"]:
        raise AcceptanceFailure("candidate %s receipt plan sha drift" % selected_name)
    if receipt.get("run_manifest_sha256") != document["run_manifest_sha256"]:
        raise AcceptanceFailure(
            "candidate %s receipt run manifest sha drift" % selected_name)
    recorded_images = receipt.get("images")
    if not _strict_int(recorded_images) or recorded_images != len(document["names"]):
        raise AcceptanceFailure("candidate %s receipt images drift" % selected_name)
    thresholds = receipt.get("thresholds")
    if thresholds != record.get("thresholds"):
        raise AcceptanceFailure(
            "candidate %s receipt/record threshold drift" % selected_name)
    recorded_labels = receipt.get("labels_positive")
    if not _strict_int(recorded_labels) or recorded_labels != sum(labels.values()):
        raise AcceptanceFailure(
            "candidate %s receipt labels_positive drift" % selected_name)
    recorded_names_sha = receipt.get("names_sha256")
    if recorded_names_sha is not None \
            and recorded_names_sha != object_sha(sorted(document["names"])):
        raise AcceptanceFailure(
            "candidate %s receipt names_sha256 drift" % selected_name)
    receipt_shards = receipt.get("shards")
    if receipt_shards is not None:
        if not isinstance(receipt_shards, list) \
                or len(receipt_shards) != len(document["plan_shards"]) \
                or sum(int(entry.get("count", 0)) for entry in receipt_shards) \
                != len(document["names"]):
            raise AcceptanceFailure(
                "candidate %s receipt shard rows inconsistent" % selected_name)
        for entry, plan_shard in zip(receipt_shards, document["plan_shards"]):
            if entry.get("count") != plan_shard["count"]:
                raise AcceptanceFailure(
                    "candidate %s receipt shard count drift" % selected_name)
    return {"labels_positive": sum(labels.values())}


def verify_duplicates_document(document):
    """D-01: duplicates are recorded exactly when two independently recomputed
    label maps are equal; missing pairs, fabricated pairs, duplicated records,
    self-pairs and wrong row counts are all rejected."""
    if not isinstance(document.get("labels"), dict):
        raise AcceptanceFailure(
            "labels must be recomputed before the duplicates check")
    names_count = len(document["names"])
    duplicates = load_json_strict(document["root_dir"] / document["duplicates_path"])
    if duplicates.get("scope") != PORTFOLIO_DUP_SCOPE:
        raise AcceptanceFailure("duplicates document scope mismatch")
    recorded = duplicates.get("pairs")
    if recorded != document["duplicate_pairs"]:
        raise AcceptanceFailure(
            "duplicates file vs manifest duplicate_pairs drift")
    all_candidates = sorted(set(document["selected"]) | {"C1"})
    expected = set()
    for i, left in enumerate(all_candidates):
        for right in all_candidates[i + 1:]:
            if document["labels"][left] == document["labels"][right]:
                expected.add((left, right))
    normalised = set()
    for pair in recorded or []:
        if not isinstance(pair.get("candidates"), list) \
                or len(pair["candidates"]) != 2 \
                or pair["candidates"][0] == pair["candidates"][1]:
            raise AcceptanceFailure("duplicates pair entry malformed: %r"
                                    % (pair.get("candidates"),))
        if not _strict_int(pair.get("rows")) or pair["rows"] != names_count:
            raise AcceptanceFailure("duplicates pair rows != full image count")
        normalised.add(tuple(sorted(pair["candidates"])))
    if len(normalised) != len(recorded or []) or normalised != expected:
        raise AcceptanceFailure(
            "duplicates pairs are not exactly the equal-label pairs over %r"
            % (sorted(expected),))
    return {"pairs": len(recorded), "expected": len(expected)}


def verify_c1_reference(document, branch_scores):
    """Recompute C1's labels from the raw branch maps; re-hash the referenced
    merged artifacts and compare the recorded counts/SHAs."""
    reference = document["c1_reference"]
    labels = document["labels"]["C1"]
    if reference.get("labels_positive") != sum(labels.values()):
        raise AcceptanceFailure("c1_reference labels_positive drift")
    merged_dir = Path(reference["merged_dir"])
    for filename, digest in reference["artifacts"].items():
        target = merged_dir / filename
        if sha256_file(target) != digest:
            raise AcceptanceFailure("c1_reference artifact sha drift: " + filename)
    submission = load_json_strict(merged_dir / "submission_20261014.json")
    if not isinstance(submission, dict) or len(submission) != len(document["names"]):
        raise AcceptanceFailure("c1_reference submission size mismatch")
    if set(submission) != set(document["names"]):
        raise AcceptanceFailure("c1_reference submission membership mismatch")
    for name, value in submission.items():
        if submission[name] != labels[name]:
            raise AcceptanceFailure("c1_reference label drift at " + name)
    merged_receipt_path = Path(reference["merged_receipt"]["path"])
    if sha256_file(merged_receipt_path) != reference["merged_receipt"]["sha256"]:
        raise AcceptanceFailure("c1_reference merged receipt sha drift")
    return {"labels_positive": sum(labels.values())}
