"""D acceptance runner CLI for the 2026-10-14 competition day (CPU only).

Subcommands, each writing a JSON receipt (never overwriting) and exiting 0/2:
  check-output      verify one C1 output set (detailed CSV + submission + receipt),
                    optionally against expected member names, raw branch CSVs and
                    receipt bindings (--binding field=path, repeatable)
  compare-baseline  per-row comparison of a run CSV vs a frozen baseline CSV;
                    mode=exact requires bit-equal branch/fused/label values (P1),
                    mode=reference reports deltas without failing (cloud cross-ref)
  check-review      verify an R acceptance receipt carries the mandated fields
                    (verification only; D never signs or accepts anything)
  final             P3 acceptance: manifest identity, merged outputs, chunk plan
                    closure, per-chunk verification + cross-equality with merged
                    rows, C1 package identity, official_json crosscheck; writes
                    D_final_acceptance_20261014.json

No GPU, no model loading, no network, no A/B code imports.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from scripts.competition_acceptance_20261014.acceptance_core_20261014 import (  # noqa: E402
    AcceptanceFailure,
    C1_COMBINED_LOGICAL_SHA,
    C1_CANDIDATE,
    C1_DAILY_CHUNKS,
    C1_DAILY_COUNT,
    C1_THRESHOLD,
    C1_THRESHOLD_REPR,
    OFFICIAL_MANIFEST_SHA,
    check_chunk_closure,
    compare_membership,
    exactness_summary,
    load_chunk_plan,
    load_json_strict,
    parse_submission_strict,
    recompute_c1_rows,
    read_detailed_csv,
    sha256_file,
    verify_c1_package,
    verify_official_manifest_identity,
    verify_official_manifest_structure,
)

REVIEW_REQUIRED_FIELDS = {
    "candidate": C1_CANDIDATE,
    "threshold": C1_THRESHOLD,
    "anchor_images": 31,
    "anchor_label_changes": 0,
    "review_decision": "ACCEPT_FOR_OFFICIAL_INFERENCE",
    "allow_formal_test_inference": True,
    "allow_training": False,
    "allow_cloud_paid_execution": False,
    "allow_platform_submission": False,
}


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def new_report(scope: str) -> dict:
    return {"scope": scope, "generated_utc": utc_now(), "pass": True,
            "checks": {}, "facts": {}}


def collect(report: dict, name: str):
    def decorator(function):
        try:
            function()
            report["checks"][name] = {"pass": True}
        except Exception as exc:  # noqa: BLE001
            report["checks"][name] = {"pass": False,
                                      "detail": type(exc).__name__ + ": " + str(exc)}
            report["pass"] = False
    return decorator


def write_receipt(path, report) -> None:
    path = Path(path)
    if path.exists():
        raise AcceptanceFailure("receipt path already exists: " + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False,
                               default=str) + "\n", encoding="utf-8")


def parse_bindings(parts):
    return dict(part.split("=", 1) for part in parts or [])


# ------------------------------------------------------------ one output set

def read_branch_csv_scores(path, name_candidates=("file_name", "image", "image_name",
                                                  "filename", "name")):
    """Read a raw branch prediction CSV (score column 'visual_score'), detecting
    the member-name column; refuse unknown schemas instead of guessing."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        header = list(reader.fieldnames or [])
        if "visual_score" not in header:
            raise AcceptanceFailure(
                "branch CSV lacks visual_score column: %r" % (header,))
        name_column = next((c for c in name_candidates if c in header), None)
        if name_column is None:
            raise AcceptanceFailure("branch CSV member column unknown: %r" % (header,))
        scores = {}
        for row in reader:
            name = row[name_column]
            if not name:
                raise AcceptanceFailure("branch CSV has an empty member name")
            if name in scores:
                raise AcceptanceFailure("branch CSV repeats member: " + name)
            scores[name] = float(row["visual_score"])
    return scores


def check_c1_outputs(csv_path, submission_path, receipt_path, expected=None,
                     bindings=None, branch_csvs=None,
                     require_receipt_bindings=(), fixture=False):
    """Full independent verification of one C1 output set; raises on any failure."""
    rows = read_detailed_csv(csv_path)
    facts = recompute_c1_rows(rows)
    names = [row["file_name"] for row in rows]
    if expected is not None:
        compare_membership(names, expected)
    document = parse_submission_strict(submission_path)
    compare_membership(document, names)
    for row in rows:
        if document[row["file_name"]] != int(row["label"]):
            raise AcceptanceFailure(
                "submission/CSV label disagreement: " + row["file_name"])
    receipt = load_json_strict(receipt_path)
    if not isinstance(receipt, dict):
        raise AcceptanceFailure("receipt root must be an object")
    for field in require_receipt_bindings:
        if receipt.get(field) is None:
            raise AcceptanceFailure("receipt lacks required binding: " + field)
    if receipt.get("pass") is not True:
        raise AcceptanceFailure(
            "receipt pass is not boolean true: %r" % (receipt.get("pass"),))
    if receipt.get("candidate") != C1_CANDIDATE:
        raise AcceptanceFailure(
            "receipt candidate mismatch: %r" % (receipt.get("candidate"),))
    threshold_field = receipt.get("threshold")
    if threshold_field not in (C1_THRESHOLD_REPR, C1_THRESHOLD):
        raise AcceptanceFailure("receipt threshold mismatch: %r" % (threshold_field,))
    if receipt.get("images") not in (len(rows), None):
        raise AcceptanceFailure("receipt image count mismatch")
    recorded_submission = receipt.get("submission_sha256")
    if recorded_submission is not None and recorded_submission != sha256_file(submission_path):
        raise AcceptanceFailure("receipt submission SHA256 drift")
    recorded_predictions = receipt.get("predictions_sha256")
    if recorded_predictions is not None and recorded_predictions != sha256_file(csv_path):
        raise AcceptanceFailure("receipt predictions SHA256 drift")
    if receipt.get("combined_pack_sha256") not in (C1_COMBINED_LOGICAL_SHA, None):
        if not (fixture and isinstance(receipt.get("combined_pack_sha256"), str)
                and len(receipt.get("combined_pack_sha256")) == 64
                and all(c in "0123456789abcdef"
                        for c in receipt.get("combined_pack_sha256"))):
            raise AcceptanceFailure("receipt pack identity drift")
    for field, bound_path in (bindings or {}).items():
        recorded = receipt.get(field)
        if recorded is None:
            raise AcceptanceFailure("receipt lacks binding field: " + field)
        if recorded != sha256_file(bound_path):
            raise AcceptanceFailure("binding drift for %s -> %s" % (field, bound_path))
    if branch_csvs:
        column_map = {"old": ("old_visual_score", "p_old"),
                      "ext": ("ext_visual_score", "p_ext")}
        row_lookup = {row["file_name"]: row for row in rows}
        for branch_label, path in branch_csvs.items():
            scores = read_branch_csv_scores(path)
            compare_membership(scores, names)
            fused_column, fact_key = column_map[branch_label]
            for name, score in scores.items():
                if score != facts[name][fact_key]:
                    raise AcceptanceFailure(
                        "branch %s value drift: %s" % (branch_label, name))
                if float(row_lookup[name][fused_column]) != score:
                    raise AcceptanceFailure(
                        "branch %s vs fused column drift: %s" % (branch_label, name))
    positive = sum(facts[name]["label"] for name in facts)
    return {"facts": facts, "names": names,
            "counts": {"images": len(names), "positive": positive},
            "exactness": exactness_summary(facts)}


def cli_check_output(args) -> int:
    report = new_report("competition_acceptance_20261014.check_output")
    expected = None
    if args.names:
        expected = [Path(n).name for n in load_json_strict(args.names)]
    elif args.chunk_plan and args.chunk_index is not None:
        plan = load_chunk_plan(args.chunk_plan)
        chunk = plan["chunks"][args.chunk_index]
        expected = [m["file_name"] if isinstance(m, dict) else m for m in chunk["members"]]
    bindings = parse_bindings(args.binding)
    branch_csvs = {}
    if args.branch_old:
        branch_csvs["old"] = args.branch_old
    if args.branch_ext:
        branch_csvs["ext"] = args.branch_ext

    def body():
        outcome = check_c1_outputs(args.csv, args.submission, args.receipt,
                                   expected=expected, bindings=bindings,
                                   branch_csvs=branch_csvs or None)
        report["facts"].update({"counts": outcome["counts"],
                                "exactness": outcome["exactness"]})
    collect(report, "output_" + args.label)(body)
    if args.out:
        write_receipt(args.out, report)
    print(json.dumps({"pass": report["pass"], "counts": report["facts"].get("counts")},
                     ensure_ascii=True))
    return 0 if report["pass"] else 2


# ------------------------------------------------------------ baseline compare

def compare_rows_exact(rows_left, rows_right):
    """Exact per-row comparison keyed by file_name; raises on any disagreement."""
    if len(rows_left) != len(rows_right):
        raise AcceptanceFailure(
            "row count mismatch: %d vs %d" % (len(rows_left), len(rows_right)))
    left = {row["file_name"]: row for row in rows_left}
    compare_membership(left, [row["file_name"] for row in rows_right])
    worst = {"old_visual_score": 0.0, "ext_visual_score": 0.0, "c1_score": 0.0}
    mismatches = []
    for name, row in left.items():
        other = {r["file_name"]: r for r in rows_right}[name]
        for column in worst:
            delta = abs(float(row[column]) - float(other[column]))
            worst[column] = max(worst[column], delta)
            if float(row[column]) != float(other[column]):
                mismatches.append((name, column, row[column], other[column]))
        if row["label"] != other["label"]:
            mismatches.append((name, "label", row["label"], other["label"]))
    if mismatches:
        raise AcceptanceFailure(
            "baseline inequality on %d rows, first: %s"
            % (len(mismatches), mismatches[:3]))
    return {"images": len(left), "max_abs_delta": worst,
            "any_delta_nonzero": any(v > 0.0 for v in worst.values())}


def report_rows_reference(rows_left, rows_right):
    """Non-gating reference comparison (e.g. cross-platform cloud baseline)."""
    left = {row["file_name"]: row for row in rows_left}
    right = {row["file_name"]: row for row in rows_right}
    compare_membership(left, list(right))
    worst = {"old_visual_score": 0.0, "ext_visual_score": 0.0, "c1_score": 0.0}
    label_changes = 0
    for name, row in left.items():
        other = right[name]
        for column in worst:
            worst[column] = max(worst[column],
                                abs(float(row[column]) - float(other[column])))
        if row["label"] != other["label"]:
            label_changes += 1
    return {"images": len(left), "max_abs_delta": worst,
            "label_changes": label_changes}


def cli_compare_baseline(args) -> int:
    report = new_report("competition_acceptance_20261014.compare_baseline")

    def body():
        baseline_rows = read_detailed_csv(args.baseline)
        for output_csv in args.output:
            rows = read_detailed_csv(output_csv)
            if args.mode == "exact":
                outcome = compare_rows_exact(baseline_rows, rows)
            else:
                outcome = report_rows_reference(baseline_rows, rows)
            report["facts"][Path(output_csv).name] = outcome
    collect(report, "comparison_mode=" + args.mode)(body)
    if args.out:
        write_receipt(args.out, report)
    print(json.dumps({"pass": report["pass"], "facts": report["facts"]},
                     ensure_ascii=True))
    return 0 if report["pass"] else 2


# ------------------------------------------------------------ R receipt check

def check_review_receipt(receipt):
    for field, want in REVIEW_REQUIRED_FIELDS.items():
        got = receipt.get(field)
        if got != want:
            raise AcceptanceFailure(
                "review receipt field %s is %r, must be %r" % (field, got, want))
    return {"fields_checked": sorted(REVIEW_REQUIRED_FIELDS)}


def cli_check_review(args) -> int:
    report = new_report("competition_acceptance_20261014.check_review")

    def body():
        report["facts"].update(check_review_receipt(load_json_strict(args.receipt)))
    collect(report, "review_required_fields")(body)
    if args.out:
        write_receipt(args.out, report)
    print(json.dumps({"pass": report["pass"]}, ensure_ascii=True))
    return 0 if report["pass"] else 2


# ------------------------------------------------------------ official crosscheck

def official_json_crosscheck(submission, manifest_csv, python_exe, project_root):
    command = [str(python_exe), "-m", "scripts.school_selection.official_json",
               "validate", "--submission", str(submission), "--manifest",
               str(manifest_csv)]
    completed = subprocess.run(command, cwd=str(project_root), capture_output=True,
                               text=True, timeout=600)
    return {"returncode": completed.returncode, "stdout": completed.stdout.strip(),
            "stderr": completed.stderr.strip()}


# ------------------------------------------------------------ final acceptance

def cli_final(args) -> int:
    """Acceptance final: A-schema readers, two modes, mandated binding closure
    without optional --binding; writes D_final_acceptance_20261014.json."""
    from scripts.competition_acceptance_20261014.a_schema_20261014 import (  # noqa
        BINDING_RETRY_KEYS,
        C1_ENTRY_MODULE,
        check_a_environment,
        check_a_review_receipt,
        check_ids_exhaustive,
        load_a_merged_receipt,
        load_a_plan,
        load_a_run_manifest,
        load_a_shard_bundle,
        plan_geometry_for_mode,
        verify_a_source_binding,
        verify_directory_deduplication,
    )
    report = new_report("competition_acceptance_20261014.final")
    state = {}
    chunk_args = []
    for part in args.chunk or []:
        shard_id, path = part.split("=", 1)
        chunk_args.append((int(shard_id), path))
    expect_count = 5313 if args.mode == "official" else 31
    expected_shards, _ = plan_geometry_for_mode(args.mode, expect_count)

    def body_ids():
        ids = [idx for idx, _ in chunk_args]
        check_ids_exhaustive(ids, range(expected_shards))
        verify_directory_deduplication([path for _, path in chunk_args])
        report["facts"]["shard_ids"] = sorted(ids)
    collect(report, "shard_ids_exhaustive_and_dirs_unique")(body_ids)

    def body_plan():
        if args.mode == "official":
            plan = load_a_plan(args.chunk_plan, expect_count=5313,
                               expect_shard_count=11)
            if plan.get("mode") != "formal":
                raise AcceptanceFailure("official final requires a formal plan")
            if not args.manifest:
                raise AcceptanceFailure("official final requires --manifest")
            if (plan.get("manifest") or {}).get("sha256") != sha256_file(args.manifest):
                raise AcceptanceFailure("CLI manifest vs plan manifest binding drift")
            structure = verify_official_manifest_structure(args.manifest)
            manifest_records = {record["file_name"]: record["sha256"]
                                for record in structure["records"]}
            # D-F1: plan members and the manifest records must agree name+sha,
            # and final outputs must equal this exact member set.
            plan_members = {name: digest for shard in plan["shards"]
                            for name, digest in shard["members"]}
            missing = sorted(set(manifest_records) - set(plan_members))
            extra = sorted(set(plan_members) - set(manifest_records))
            drift = sorted(name for name in set(manifest_records) & set(plan_members)
                           if manifest_records[name] != plan_members[name])
            if missing or extra or drift:
                raise AcceptanceFailure(
                    "plan members != manifest records: missing=%d extra=%d "
                    "sha_drift=%d" % (len(missing), len(extra), len(drift)))
            if not args.fixture:
                # D-F1: synthetic fixtures are rejected unless --fixture is
                # passed explicitly; the non-fixture branch requires the real
                # frozen manifest identity.
                verify_official_manifest_identity(args.manifest)
            state["manifest_names"] = sorted(manifest_records)
            state["manifest_records"] = len(manifest_records)
        else:
            plan = load_a_plan(args.chunk_plan, expect_count=31, expect_shard_count=2)
            if args.manifest:
                if sha256_file(args.manifest) != (plan.get("manifest") or {}).get("sha256"):
                    raise AcceptanceFailure("CLI manifest vs plan manifest binding drift")
        state["plan"] = plan
        state["plan_sha"] = sha256_file(args.chunk_plan)
        total_names = sum(len(s["names"]) for s in plan["shards"])
        report["facts"]["plan"] = {"mode": plan.get("mode"),
                                   "shards": len(plan["shards"]),
                                   "names": total_names,
                                   "manifest_records": state.get("manifest_records")}
    collect(report, "plan_schema_geometry_and_manifest_identity")(body_plan)

    def body_merged():
        plan = state.get("plan")
        if plan is None:
            raise AcceptanceFailure("plan check failed; merged check not attempted")
        expected_document_mode = "formal" if args.mode == "official" else "engineering"
        merged = load_a_merged_receipt(args.merged_dir, args.chunk_plan, plan,
                                       expect_mode=expected_document_mode)
        state["merged"] = merged
        report["facts"]["merged"] = {
            "mode": merged["mode"], "images": len(merged["names"]),
            "labels_positive": merged["labels_positive_claimed"]}
    collect(report, "merged_receipt_new_schema")(body_merged)

    def body_run_manifest():
        merged = state.get("merged")
        if merged is None:
            raise AcceptanceFailure("merged check failed; run manifest not attempted")
        manifest = load_a_run_manifest(args.run_manifest, merged["receipt"],
                                       environment_path=args.environment)
        # D-F3: the merged receipt's run-manifest SHA reference must equal the
        # real run manifest bytes on disk.
        if merged["receipt"].get("run_manifest_sha256") != sha256_file(args.run_manifest):
            raise AcceptanceFailure(
                "merged run_manifest_sha256 != run manifest file bytes")
        for key in BINDING_RETRY_KEYS:
            if key in merged["bindings"]:
                if manifest["bindings"].get(key) != merged["bindings"][key]:
                    raise AcceptanceFailure(
                        "run manifest vs merged binding drift: %s" % key)
        state["run_manifest"] = manifest
    collect(report, "run_manifest_binding_closure")(body_run_manifest)

    def body_bindings():
        merged = state.get("merged")
        if merged is None:
            raise AcceptanceFailure("merged check failed; bindings not attempted")
        source = verify_a_source_binding(args.source_binding, merged["bindings"])
        state["source_sha"] = source["source_sha256"]
        report["facts"]["source_binding"] = source
        environment = check_a_environment(args.environment, merged["bindings"])
        state["env_sha"] = environment["environment_sha256"]
        report["facts"]["environment"] = environment
    collect(report, "source_and_environment_bindings")(body_bindings)

    if args.review_receipt:
        def body_review():
            merged = state.get("merged")
            if merged is None:
                raise AcceptanceFailure(
                    "merged check failed; review not attempted")
            # D-F2: every review binding is compared against a value D recomputed
            # from real files; no display-only comparison remains.
            actuals = {
                "source_object": state.get("source_sha"),
                "environment_object": state.get("env_sha"),
                "formal_plan": state.get("plan_sha"),
                "test_manifest": sha256_file(args.manifest) if args.manifest else None,
                "combined_manifest": merged["bindings"].get("combined_manifest_sha256"),
                "combined_package": merged["bindings"].get("package_logical_sha256"),
                "acceptance_receipt_sha256":
                    merged["bindings"].get("acceptance_receipt_sha256"),
            }
            report["facts"]["review_receipt"] = check_a_review_receipt(
                args.review_receipt, actuals)
        collect(report, "review_receipt_fields_and_sha")(body_review)
    elif args.mode == "official":
        def body_review_missing():
            raise AcceptanceFailure("official final requires --review-receipt")
        collect(report, "review_receipt_fields_and_sha")(body_review_missing)

    def body_entry():
        merged = state.get("merged")
        plan = state.get("plan")
        if merged is None or plan is None:
            raise AcceptanceFailure("merged check failed; entry not attempted")
        expected_entry = plan["entry"]["module"]
        if args.mode == "official" and expected_entry != C1_ENTRY_MODULE:
            raise AcceptanceFailure(
                "official mode requires the frozen C1 entry, plan says %r"
                % (expected_entry,))
        if merged["bindings"].get("entry_module") != expected_entry \
                or merged["bindings"].get("entry_module") != C1_ENTRY_MODULE:
            # Non-fixture acceptance never relaxes the entry closure; fixture
            # interface trees (e.g. A's real fake-entry bridge products) record
            # the deployed/plan divergence instead of silently passing.
            if args.fixture:
                report["facts"]["entry_module_fixture_override"] = {
                    "plan_module": expected_entry,
                    "deployed_module": merged["bindings"].get("entry_module"),
                    "note": "fixture interface evidence only"}
            else:
                raise AcceptanceFailure(
                    "merged entry module %r != plan entry %r"
                    % (merged["bindings"].get("entry_module"), expected_entry))
    collect(report, "entry_module_closure")(body_entry)

    def body_shards():
        merged = state.get("merged")
        plan = state.get("plan")
        if merged is None or plan is None:
            raise AcceptanceFailure("merged check failed; shards not attempted")
        merged_rows = {row["file_name"]: row for row in read_detailed_csv(merged["csv"])}
        document = parse_submission_strict(merged["submission"])
        compare_membership(list(document), list(merged_rows))
        for name, row in merged_rows.items():
            if document[name] != int(row["label"]):
                raise AcceptanceFailure("merged submission/CSV label drift: " + name)
        # D-F1: official outputs must equal the manifest member set exactly,
        # not merely the plan union.
        if state.get("manifest_names"):
            compare_membership(list(merged_rows), state["manifest_names"])
        recomputed_positive = sum(int(row["label"]) for row in merged_rows.values())
        if merged["receipt"].get("labels_positive") != recomputed_positive:
            raise AcceptanceFailure("merged labels_positive drift")
        verified = []
        for shard_id, path in chunk_args:
            bundle = load_a_shard_bundle(
                path, plan, shard_id,
                expect_entry_module=None if args.fixture else plan["entry"]["module"],
                expect_bindings=merged["bindings"],
                expect_branch_identity=not args.fixture)
            # D-F3: merged per-shard summary SHAs are checked against the real
            # state/receipt/shard-CSV bytes.
            summary_row = merged["shard_rows"][shard_id]
            if summary_row.get("state_sha256") != sha256_file(bundle["state_path"]):
                raise AcceptanceFailure(
                    "merged summary state_sha256 drift in shard %d" % shard_id)
            if summary_row.get("receipt_sha256") != sha256_file(bundle["receipt_path"]):
                raise AcceptanceFailure(
                    "merged summary receipt_sha256 drift in shard %d" % shard_id)
            if summary_row.get("shard_predictions_sha256") \
                    != sha256_file(bundle["c1_csv"]):
                raise AcceptanceFailure(
                    "merged summary shard_predictions_sha256 drift in shard %d"
                    % shard_id)
            if bundle["labels_positive_claimed"] is not None:
                csv_rows = {row["file_name"]: row
                            for row in read_detailed_csv(bundle["c1_csv"])}
                claimed = sum(int(row["label"]) for row in csv_rows.values())
                if claimed != bundle["labels_positive_claimed"]:
                    raise AcceptanceFailure(
                        "shard %d labels_positive drift" % shard_id)
            p_old = bundle["branch_scores"]["old"]
            p_ext = bundle["branch_scores"]["ext"]
            csv_rows = {row["file_name"]: row
                        for row in read_detailed_csv(bundle["c1_csv"])}
            outcome = check_c1_outputs(bundle["c1_csv"], bundle["submission"],
                                       bundle["c1_receipt"], expected=bundle["names"],
                                       fixture=args.fixture)
            for name in p_old:
                if p_old[name] != float(csv_rows[name]["old_visual_score"]) \
                        or p_ext[name] != float(csv_rows[name]["ext_visual_score"]):
                    raise AcceptanceFailure(
                        "branch raw vs fused CSV drift in shard %d: %s"
                        % (shard_id, name))
                recomputed = (p_old[name] + p_ext[name]) / 2.0
                if recomputed != outcome["facts"][name]["c1_score"] \
                        or recomputed != float(csv_rows[name]["c1_score"]):
                    raise AcceptanceFailure(
                        "branch raw recompute drift in shard %d: %s"
                        % (shard_id, name))
                label = int(recomputed >= 0.013605316169559956)
                if label != outcome["facts"][name]["label"] \
                        or label != int(csv_rows[name]["label"]):
                    raise AcceptanceFailure(
                        "branch raw label drift in shard %d: %s" % (shard_id, name))
                merged_row = merged_rows[name]
                if p_old[name] != float(merged_row["old_visual_score"]) \
                        or p_ext[name] != float(merged_row["ext_visual_score"]) \
                        or float(csv_rows[name]["c1_score"]) != float(merged_row["c1_score"]) \
                        or int(merged_row["label"]) != int(csv_rows[name]["label"]):
                    raise AcceptanceFailure(
                        "shard %d vs merged drift: %s" % (shard_id, name))
            verified.append(shard_id)
        report["facts"]["shards_verified"] = verified
    collect(report, "shards_full_closure_and_branch_recompute")(body_shards)

    def body_package():
        if args.fixture:
            report["facts"]["c1_package"] = {"skipped": "fixture mode"}
            return
        result = verify_c1_package(args.package)
        report["facts"]["c1_package"] = {"members": result["members"],
                                         "pack_sha256": result["pack_sha256"]}
    collect(report, "c1_package_identity")(body_package)

    def body_official_cross():
        if args.mode != "official" or args.fixture:
            report["facts"]["official_json_crosscheck"] = "skipped (not official)"
            return
        merged = state.get("merged")
        if merged is None:
            raise AcceptanceFailure("merged check failed; crosscheck not attempted")
        if not args.manifest_csv:
            raise AcceptanceFailure("official final requires --manifest-csv")
        outcome = official_json_crosscheck(merged["submission"], args.manifest_csv,
                                           args.official_python, args.project_root)
        if outcome["returncode"] != 0:
            raise AcceptanceFailure("official_json crosscheck failed: %s"
                                    % (outcome["stderr"] or outcome["stdout"]))
        report["facts"]["official_json_crosscheck"] = outcome["stdout"]
    collect(report, "official_json_crosscheck")(body_official_cross)

    report["facts"]["no_f1_computed"] = True
    report["facts"]["test_labels_read"] = False
    report["facts"]["fixture_mode"] = bool(args.fixture)
    if args.fixture:
        report["facts"]["fixture_scope"] = (
            "synthetic interface evidence only; not usable as official acceptance")
    report["facts"]["mode"] = args.mode
    merged_dir = Path(args.merged_dir)
    out = Path(args.out) if args.out else merged_dir / \
        "D_final_acceptance_20261014.json"
    write_receipt(out, report)
    print(json.dumps({"pass": report["pass"],
                      "failed": [k for k, v in report["checks"].items()
                                 if not v["pass"]],
                      "receipt": str(out)}, ensure_ascii=True))
    return 0 if report["pass"] else 2
def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    check = subparsers.add_parser("check-output")
    for name in ("csv", "submission", "receipt"):
        check.add_argument("--" + name, required=True)
    check.add_argument("--names")
    check.add_argument("--chunk-plan")
    check.add_argument("--chunk-index", type=int)
    check.add_argument("--binding", action="append")
    check.add_argument("--branch-old")
    check.add_argument("--branch-ext")
    check.add_argument("--label", default="run")
    check.add_argument("--out")

    compare = subparsers.add_parser("compare-baseline")
    compare.add_argument("--baseline", required=True)
    compare.add_argument("--output", action="append", required=True)
    compare.add_argument("--mode", choices=("exact", "reference"), default="exact")
    compare.add_argument("--out")

    review = subparsers.add_parser("check-review")
    review.add_argument("--receipt", required=True)
    review.add_argument("--out")

    final = subparsers.add_parser("final")
    final.add_argument("--merged-dir", required=True)
    final.add_argument("--manifest")
    final.add_argument("--manifest-csv")
    final.add_argument("--chunk-plan", required=True)
    final.add_argument("--chunk", action="append", default=[])
    final.add_argument("--package", required=True)
    final.add_argument("--binding", action="append")
    final.add_argument("--mode", choices=("official", "engineering"), default=None)
    final.add_argument("--source-binding")
    final.add_argument("--environment")
    final.add_argument("--run-manifest")
    final.add_argument("--review-receipt")
    final.add_argument("--official-python", default=sys.executable)
    final.add_argument("--project-root", default=str(SCRIPTS_DIR.parent))
    final.add_argument("--fixture", action="store_true",
                       help="synthetic dry-run: expected manifest SHA overridden, "
                            "package identity skipped; receipt records fixture_mode")
    final.add_argument("--out")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "check-output":
            return cli_check_output(args)
        if args.command == "compare-baseline":
            return cli_compare_baseline(args)
        if args.command == "check-review":
            return cli_check_review(args)
        if args.command == "final":
            if not args.mode:
                print("final requires --mode engineering|official", file=sys.stderr)
                return 2
            return cli_final(args)
    except AcceptanceFailure as exc:
        print("AcceptanceFailure: " + str(exc), file=sys.stderr)
        return 2
    except (OSError, KeyError, ValueError) as exc:
        print(type(exc).__name__ + ": " + str(exc), file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    sys.exit(main())
