"""P0 synthetic negative battery for D's independent acceptance core (CPU only).

Builds synthetic submissions/CSVs/chunk plans in temp trees and proves every
refusal path actually refuses: membership/format/limits failures, fusion and
threshold arithmetic, chunk geometry/closure, duplicate JSON keys, bool/int
confusion, NaN/Infinity payloads, and (with --real) identity binding of the real
frozen assets: the official test manifest, the C1 package members, the original
C1 tar.

No official test image is scored; no model loads; no GPU; no A/B/C code.
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
import tempfile
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from scripts.competition_acceptance_20261014.acceptance_core_20261014 import (  # noqa: E402
    AcceptanceFailure,
    check_chunk_closure,
    check_threshold_boundary_examples,
    compare_membership,
    fuse_c1,
    label_of_c1,
    load_chunk_plan,
    load_json_strict,
    membership_deltas,
    parse_submission_strict,
    recompute_c1_rows,
    read_detailed_csv,
    verify_c1_package,
    verify_c1_tar,
    verify_official_manifest_identity,
)

RESULT_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else None
REAL_ASSETS = "--real" in sys.argv

C1_THRESHOLD_TEXT = "0.013605316169559956"
C1_FULL_PLAN_SIZES = [512] * 10 + [193]
C1_DAILY_COUNT = 5313

PASSED: list = []
FAILED: list = []


class temp_dir:
    def __enter__(self):
        self.path = Path(tempfile.mkdtemp(prefix="d_acceptance_"))
        return self.path

    def __exit__(self, *args):
        shutil.rmtree(self.path, ignore_errors=True)
        return False


def record(name):
    def decorator(function):
        def wrapped():
            try:
                function()
                PASSED.append(name)
            except Exception as exc:  # noqa: BLE001
                FAILED.append((name, type(exc).__name__ + ": " + str(exc)))
        wrapped.case_name = name
        return wrapped
    return decorator


def expects_failure(function, *args, **kwargs) -> None:
    try:
        function(*args, **kwargs)
    except AcceptanceFailure:
        return
    raise AssertionError(
        "expected AcceptanceFailure from " + getattr(function, "__name__", repr(function)))


# ------------------------------------------------------- synthetic builders

DETAIL_COLUMNS = ["file_name", "old_visual_score", "ext_visual_score", "c1_score",
                  "threshold", "label"]


def make_csv_rows(names, mutate=None):
    rows = []
    for index, name in enumerate(names):
        p_old = 0.010 * (index + 1)
        p_ext = (0.020 * (index + 1)) % 0.995
        c1 = fuse_c1(p_old, p_ext)
        row = {
            "file_name": name,
            "old_visual_score": repr(p_old),
            "ext_visual_score": repr(p_ext),
            "c1_score": repr(c1),
            "threshold": C1_THRESHOLD_TEXT,
            "label": str(label_of_c1(c1)),
        }
        if mutate is not None:
            row = mutate(index, row)
        rows.append(row)
    return rows


def write_csv(path, rows, columns=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns or DETAIL_COLUMNS,
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def make_chunk_plan(names, path, sizes=None, corrupt_file_name=None):
    if sizes is None:
        sizes = [len(names)]
    chunks = []
    cursor = 0
    for size in sizes:
        members = [{"file_name": corrupt_file_name or name}
                   for name in names[cursor:cursor + size]]
        chunks.append({"index": len(chunks), "members": members})
        cursor += size
    document = {"schema_version": 1, "chunk_size": 512, "chunks": chunks,
                "synthetic": True}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


# ---------------------------------------------------------------- cases

@record("boundary_threshold_labeling")
def case_boundary_threshold():
    failures = check_threshold_boundary_examples()
    if failures:
        raise AssertionError("boundary mismatches: %r" % (failures,))


@record("submission_rejects_non_object_root")
def case_submission_root():
    with temp_dir() as tmp:
        target = tmp / "root.json"
        target.write_text('{"a.jpg": 0}', encoding="utf-8")
        if parse_submission_strict(target) != {"a.jpg": 0}:
            raise AssertionError("positive parse drifted")
        for text in ("[1, 2]", '"str"', "42", "null"):
            target.write_text(text, encoding="utf-8")
            expects_failure(parse_submission_strict, target)


@record("submission_rejects_bool_string_float_values")
def case_submission_value_types():
    with temp_dir() as tmp:
        for index, text in enumerate(('{"a.jpg": true, "b.jpg": false}',
                                      '{"a.jpg": "1"}', '{"a.jpg": 1.0}')):
            target = tmp / ("v%d.json" % index)
            target.write_text(text, encoding="utf-8")
            expects_failure(parse_submission_strict, target)


@record("submission_rejects_duplicate_keys")
def case_submission_duplicate_keys():
    with temp_dir() as tmp:
        target = tmp / "dup.json"
        target.write_text('{"a.jpg": 1, "a.jpg": 0}', encoding="utf-8")
        expects_failure(parse_submission_strict, target)


@record("submission_rejects_nan_infinity_tokens")
def case_submission_nan_infinity():
    with temp_dir() as tmp:
        for token in ("NaN", "Infinity", "-Infinity"):
            target = tmp / "token.json"
            target.write_text('{"a.jpg": %s}' % token, encoding="utf-8")
            expects_failure(parse_submission_strict, target)


@record("submission_rejects_pathlike_and_empty_keys")
def case_submission_pathlike_keys():
    with temp_dir() as tmp:
        for bad in ("dir/a.jpg", "..\\a.jpg", "C:/a.jpg", "", ".."):
            target = tmp / "bad.json"
            target.write_text(json.dumps({bad: 1}), encoding="utf-8")
            expects_failure(parse_submission_strict, target)


@record("submission_rejects_malformed_json")
def case_submission_malformed_json():
    with temp_dir() as tmp:
        target = tmp / "bad.json"
        target.write_text('{"a.jpg": 1,}', encoding="utf-8")
        expects_failure(parse_submission_strict, target)


@record("membership_missing_extra_and_duplicate_expectation")
def case_membership():
    expected = ["a.jpg", "b.jpg", "c.jpg"]
    missing, extra = membership_deltas({"a.jpg": 0, "b.jpg": 1, "intruder.jpg": 0}, expected)
    if list(missing) != ["c.jpg"] or list(extra) != ["intruder.jpg"]:
        raise AssertionError("membership deltas wrong: %r %r" % (missing, extra))
    missing, extra = membership_deltas({"a.jpg": 0, "b.jpg": 1, "c.jpg": 0}, expected)
    if missing or extra:
        raise AssertionError("exact match should produce no deltas")
    expects_failure(compare_membership, {"a.jpg": 0, "b.jpg": 1, "intruder.jpg": 0}, expected)
    expects_failure(compare_membership, {"a.jpg": 0, "b.jpg": 1}, expected)
    expects_failure(compare_membership, {"a.jpg": 0}, expected + ["a.jpg"])


@record("detailed_csv_positive_path_exact_fusion")
def case_csv_positive():
    with temp_dir() as tmp:
        target = write_csv(tmp / "ok.csv", make_csv_rows(["a.jpg", "b.jpg"]))
        rows = read_detailed_csv(target)
        facts = recompute_c1_rows(rows)
        if set(facts) != {"a.jpg", "b.jpg"}:
            raise AssertionError("facts keys wrong: %r" % sorted(facts))
        for name in facts:
            if float(facts[name]["exact_abs_error"]) > 2.0 ** -53:
                raise AssertionError("exactness beyond half ulp: %s" % name)


@record("detailed_csv_rejects_header_drift")
def case_csv_header():
    with temp_dir() as tmp:
        extra_columns = DETAIL_COLUMNS + ["extra_col"]
        rows = make_csv_rows(["a.jpg"], mutate=lambda i, r: {**r, "extra_col": "1"})
        target = write_csv(tmp / "extra.csv", rows, columns=extra_columns)
        expects_failure(read_detailed_csv, target)
        missing_columns = DETAIL_COLUMNS[:-1]
        rows = make_csv_rows(["a.jpg"])
        for row in rows:
            row.pop("label")
        target = write_csv(tmp / "missing.csv", rows, columns=missing_columns)
        expects_failure(read_detailed_csv, target)


@record("detailed_csv_rejects_nonfinite_scores")
def case_csv_nonfinite():
    with temp_dir() as tmp:
        for value in ("nan", "inf", "-inf", "1e400"):
            rows = make_csv_rows(
                ["a.jpg"], mutate=lambda i, r, v=value: {**r, "old_visual_score": v})
            target = write_csv(tmp / "nonfinite.csv", rows)
            expects_failure(read_detailed_csv, target)


@record("detailed_csv_rejects_out_of_range_scores")
def case_csv_range():
    with temp_dir() as tmp:
        for value in ("1.5", "-0.1", "2.0"):
            rows = make_csv_rows(
                ["a.jpg"], mutate=lambda i, r, v=value: {**r, "c1_score": v})
            target = write_csv(tmp / "range.csv", rows)
            expects_failure(read_detailed_csv, target)


@record("detailed_csv_rejects_wrong_threshold_column")
def case_csv_threshold_column():
    with temp_dir() as tmp:
        for value in ("0.014", "0.013605316169559955", "1e-2"):
            rows = make_csv_rows(
                ["a.jpg"], mutate=lambda i, r, v=value: {**r, "threshold": v})
            target = write_csv(tmp / "thr.csv", rows)
            expects_failure(read_detailed_csv, target)


@record("detailed_csv_rejects_bad_label_text")
def case_csv_label_text():
    with temp_dir() as tmp:
        for bad in ("1.0", "true", "01", "2", "-0", "yes"):
            rows = make_csv_rows(
                ["a.jpg"], mutate=lambda i, r, b=bad: {**r, "label": b})
            target = write_csv(tmp / "label.csv", rows)
            expects_failure(read_detailed_csv, target)


@record("detailed_csv_rejects_fusion_drift")
def case_csv_fusion_drift():
    with temp_dir() as tmp:
        rows = make_csv_rows(["a.jpg"], mutate=lambda i, r: {
            **r, "c1_score": repr(fuse_c1(0.010, 0.020) + 1e-12)})
        target = write_csv(tmp / "drift.csv", rows)
        expects_failure(recompute_c1_rows, read_detailed_csv(target))


@record("detailed_csv_rejects_label_drift")
def case_csv_label_drift():
    with temp_dir() as tmp:
        rows = [dict(file_name="a.jpg", old_visual_score="0.001", ext_visual_score="0.001",
                     c1_score="0.001", threshold=C1_THRESHOLD_TEXT, label="1")]
        target = write_csv(tmp / "labeldrift.csv", rows)
        expects_failure(recompute_c1_rows, read_detailed_csv(target))


@record("detailed_csv_rejects_duplicate_rows")
def case_csv_duplicates():
    with temp_dir() as tmp:
        target = write_csv(tmp / "dup.csv", make_csv_rows(["a.jpg", "a.jpg"]))
        expects_failure(read_detailed_csv, target)


@record("detailed_csv_rejects_empty_name")
def case_csv_empty_name():
    with temp_dir() as tmp:
        rows = make_csv_rows(["a.jpg"], mutate=lambda i, r: {**r, "file_name": ""})
        target = write_csv(tmp / "empty.csv", rows)
        expects_failure(read_detailed_csv, target)


@record("chunk_plan_geometry_ok_and_drifts")
def case_chunk_geometry():
    with temp_dir() as tmp:
        names = ["m%04d.jpg" % i for i in range(C1_DAILY_COUNT)]
        good = make_chunk_plan(names, tmp / "good.json", sizes=C1_FULL_PLAN_SIZES)
        plan = load_chunk_plan(good)
        if len(plan["chunks"]) != 11:
            raise AssertionError("good plan should have 11 chunks")
        bad = make_chunk_plan(names[:512], tmp / "bad_count.json", sizes=[512])
        expects_failure(load_chunk_plan, bad)
        bad = make_chunk_plan(names, tmp / "bad_size.json", sizes=[500] * 10 + [313])
        expects_failure(load_chunk_plan, bad)
        longer = ["m%04d.jpg" % i for i in range(C1_DAILY_COUNT + 1)]
        bad = make_chunk_plan(longer, tmp / "bad_total.json", sizes=[512] * 10 + [194])
        expects_failure(load_chunk_plan, bad)
        bad = make_chunk_plan(names, tmp / "bad_member.json", corrupt_file_name="")
        expects_failure(load_chunk_plan, bad)


@record("chunk_closure_missing_crossplan_duplicates")
def case_chunk_closure():
    with temp_dir() as tmp:
        names = ["m%04d.jpg" % i for i in range(C1_DAILY_COUNT)]
        plan_path = make_chunk_plan(names, tmp / "plan.json", sizes=C1_FULL_PLAN_SIZES)
        plan = load_chunk_plan(plan_path)
        check_chunk_closure([plan], names)
        plan_missing = load_chunk_plan(
            make_chunk_plan(names[:-1], tmp / "missing.json", sizes=[512] * 10 + [192]),
            expect_size=512, expect_count=5312, expect_chunks=11)
        expects_failure(check_chunk_closure, [plan_missing], names)
    with temp_dir() as tmp:
        base = ["s%04d.jpg" % i for i in range(24)]
        shared = base[-10:]
        plan_a = load_json_strict(
            make_chunk_plan(base[:14] + shared[:5], tmp / "pa.json", sizes=[14, 5]))
        plan_b = load_json_strict(
            make_chunk_plan(shared[5:] + base[:14], tmp / "pb.json", sizes=[5, 14]))
        universe = base[:14] + shared
        expects_failure(check_chunk_closure, [plan_a], universe)
        expects_failure(check_chunk_closure, [plan_a, plan_b], universe)


# ------------------------------------------------------- real frozen assets

REAL_MANIFEST = Path("F:/AI/fire_project/runs/official_test_release_20261014/"
                     "attempt1_20261014/test_manifest_20261014.json")
REAL_C1_PACKAGE = Path("F:/AI/fire_project/dist/c1_combined_delivery_20261011/"
                       "package_attempt3/c1_combined_20261011")
REAL_C1_TAR = Path("F:/AI/fire_project/dist/c1_combined_delivery_20261011/"
                   "package_attempt3/c1_combined_20261011.tar")


@record("real_manifest_identity_and_structure")
def case_real_manifest():
    manifest = verify_official_manifest_identity(REAL_MANIFEST)
    if manifest["count"] != C1_DAILY_COUNT or len(manifest["records"]) != C1_DAILY_COUNT:
        raise AssertionError("manifest count mismatch")


@record("real_c1_package_members_75")
def case_real_c1_package():
    result = verify_c1_package(REAL_C1_PACKAGE)
    if result["members"] != 75:
        raise AssertionError("unexpected member count %r" % result["members"])


@record("real_c1_tar_identity")
def case_real_c1_tar():
    if not verify_c1_tar(REAL_C1_TAR):
        raise AssertionError("C1 tar SHA mismatch")


CASES = (case_boundary_threshold, case_submission_root, case_submission_value_types,
         case_submission_duplicate_keys, case_submission_nan_infinity,
         case_submission_pathlike_keys, case_submission_malformed_json,
         case_membership, case_csv_positive, case_csv_header, case_csv_nonfinite,
         case_csv_range, case_csv_threshold_column, case_csv_label_text,
         case_csv_fusion_drift, case_csv_label_drift, case_csv_duplicates,
         case_csv_empty_name, case_chunk_geometry, case_chunk_closure)
REAL_CASES = (case_real_manifest, case_real_c1_package, case_real_c1_tar)


def main():
    cases = list(CASES)
    if REAL_ASSETS:
        cases += list(REAL_CASES)
    for case_function in cases:
        case_function()
    summary = {
        "scope": "competition_acceptance_20261014_negative_battery",
        "passed": PASSED,
        "failed": FAILED,
        "counts": {"passed": len(PASSED), "failed": len(FAILED)},
        "real_assets": REAL_ASSETS,
    }
    print(json.dumps(summary["counts"], ensure_ascii=False))
    if RESULT_PATH:
        RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
        RESULT_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
    if FAILED:
        for name, message in FAILED:
            print("FAILED: %s -- %s" % (name, message), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
