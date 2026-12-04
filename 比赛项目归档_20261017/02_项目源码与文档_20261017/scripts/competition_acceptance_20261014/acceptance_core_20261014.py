"""D independent acceptance checker for the 2026-10-14 competition inference day.

Self-contained CPU acceptance core: strict JSON submission parsing, threshold
arithmetic recomputation from the two branch CSVs, chunk-plan geometry/closure
checks and frozen-asset identity checks. It does not import or call agent A's
code; the strict JSON validator (scripts.school_selection.official_json) may be
used by callers as a second independent check on top of this one.

All numeric semantics are re-derived here from the frozen C1 contract, never
imported from the frozen package: fusion is `(float(p_old) + float(p_ext)) / 2.0`
in double precision; a label is `int(c1_score >= 0.013605316169559956)`.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path, PurePosixPath

C1_CANDIDATE = "C1"
C1_THRESHOLD = 0.013605316169559956
C1_THRESHOLD_REPR = "0.013605316169559956"
C1_COMBINED_LOGICAL_SHA = "efd77395c583bd6a7c1182ae4c5a404186405768960adb16d54a429ff7aa2eb9"
C1_COMBINED_MANIFEST_SHA = "fc069fa73162cfc9bb85d63a2dbed92f05c51136f1b20acd4a48ddff8d1d9ddf"
C1_TAR_SHA = "049e9ae6e758a649754f319d0055755433ddeed41c1a00f640491dc3fda53b6f"
V_OFFICIAL_PACK_SHA = "8d635cd4400ade37c3637e660cf74d1e9f29391e0413c93b2ce56c78bd8f354a"
V_EXTERNAL_PACK_SHA = "967e3296921a7f1cc2aac5eebc05011150b557edf5b3999a4c4fee86220f7207"

C1_DAILY_COUNT = 5313
C1_DAILY_CHUNKS = 11
C1_DAILY_CHUNK_SIZE = 512
C1_DETAILED_COLUMNS = ["file_name", "old_visual_score", "ext_visual_score", "c1_score",
                       "threshold", "label"]

OFFICIAL_MANIFEST_SCOPE = "official_test_release_20261014"
OFFICIAL_MANIFEST_SHA = "733ca129ac78a682fb3d32b1a284a96859e4990e03f449709c71e5ca1f5198b7"

HALF_ULP = 2.0 ** -53


class AcceptanceFailure(ValueError):
    """A submission or artifact violates the frozen acceptance contract."""


# ---------------------------------------------------------------- primitives

def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise AcceptanceFailure("duplicate JSON key: " + str(key))
        result[key] = value
    return result


def _reject_constant(value):
    raise AcceptanceFailure("non-finite JSON constant accepted nowhere: " + str(value))


def load_json_strict(path):
    """Read JSON refusing duplicate keys, NaN/Infinity tokens and decode errors."""
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise AcceptanceFailure("file is not valid UTF-8: %s" % exc) from exc
    try:
        return json.loads(text, object_pairs_hook=_reject_duplicate_keys,
                          parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise AcceptanceFailure("malformed JSON: %s" % exc) from exc


def fuse_c1(p_old, p_ext) -> float:
    """Frozen C1 fusion arithmetic, re-derived in double precision."""
    return (float(p_old) + float(p_ext)) / 2.0


def label_of_c1(c1_score) -> int:
    return int(float(c1_score) >= C1_THRESHOLD)


def fusion_exact_error(p_old, p_ext, c1_score) -> Fraction:
    """Absolute error of the stored double vs the exact rational mean."""
    exact = (Fraction(p_old) + Fraction(p_ext)) / 2
    return abs(Fraction(c1_score) - exact)


# ---------------------------------------------------------------- submissions

def _plain_basename(name):
    """Reject path separators, drive letters and . / .. (WindowsPath quirk-safe)."""
    return (isinstance(name, str) and name and name not in (".", "..")
            and Path(name).name == name and "/" not in name
            and "\\" not in name and ":" not in name)


def parse_submission_strict(path):
    """Parse submission JSON: object root, basename keys, plain int 0/1 values."""
    value = load_json_strict(path)
    if not isinstance(value, dict):
        raise AcceptanceFailure("submission root must be a JSON object")
    for name, label in value.items():
        if not _plain_basename(name):
            raise AcceptanceFailure("submission key is not a plain basename: " + repr(name))
        if type(label) is not int or label not in (0, 1):
            raise AcceptanceFailure(
                "submission value must be plain integer 0/1: %s=%r" % (name, label))
    return value


def membership_deltas(submission, expected_names):
    """Return (missing, extra) sorted lists without raising."""
    if len(expected_names) != len(set(expected_names)):
        raise AcceptanceFailure("expected member list contains duplicates")
    expected_set, actual_set = set(expected_names), set(submission)
    return sorted(expected_set - actual_set), sorted(actual_set - expected_set)


def compare_membership(submission, expected_names):
    """Membership gate: raise on any missing/extra member; deltas otherwise."""
    missing, extra = membership_deltas(submission, expected_names)
    if missing or extra:
        raise AcceptanceFailure(
            "submission membership mismatch: missing=%d %s... extra=%d %s..."
            % (len(missing), missing[:3], len(extra), extra[:3]))
    return missing, extra


# ---------------------------------------------------------------- detailed CSV

def read_detailed_csv(path):
    """Parse a C1 detailed CSV; enforce exact header, finite bounded floats, 0/1 label."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != C1_DETAILED_COLUMNS:
            raise AcceptanceFailure("detailed CSV header mismatch: %r" % (reader.fieldnames,))
        rows = list(reader)
    names = []
    for index, row in enumerate(rows, start=2):
        name = row["file_name"]
        if not name:
            raise AcceptanceFailure("detailed CSV row %d has an empty file_name" % index)
        names.append(name)
        for column in ("old_visual_score", "ext_visual_score", "c1_score", "threshold"):
            text = row[column]
            try:
                value = float(text)
            except (TypeError, ValueError):
                raise AcceptanceFailure(
                    "detailed CSV row %d column %s is not a float: %r"
                    % (index, column, text))
            if not math.isfinite(value):
                raise AcceptanceFailure(
                    "detailed CSV row %d column %s is non-finite: %r"
                    % (index, column, text))
            if column != "threshold" and not 0.0 <= value <= 1.0:
                raise AcceptanceFailure(
                    "detailed CSV row %d column %s outside [0,1]: %r"
                    % (index, column, text))
        if row["threshold"] != C1_THRESHOLD_REPR:
            raise AcceptanceFailure(
                "detailed CSV row %d threshold column mismatch: %r"
                % (index, row["threshold"]))
        raw_label = row["label"].strip()
        if raw_label not in ("0", "1"):
            raise AcceptanceFailure(
                "detailed CSV row %d label must be exactly '0' or '1': %r"
                % (index, row["label"]))
    if len(names) != len(set(names)):
        raise AcceptanceFailure("detailed CSV contains duplicate file_name rows")
    return rows


def recompute_c1_rows(rows):
    """Recompute fusion and label per row; refuse any mismatch, no tolerance widening.

    Returns {file_name: {p_old, p_ext, c1_score, label, exact_abs_error}}.
    """
    facts = {}
    for row in rows:
        name = row["file_name"]
        p_old = float(row["old_visual_score"])
        p_ext = float(row["ext_visual_score"])
        stored_c1 = float(row["c1_score"])
        stored_label = int(row["label"])
        recomputed = fuse_c1(p_old, p_ext)
        if recomputed != stored_c1:
            raise AcceptanceFailure(
                "c1_score mismatch for %s: recomputed %r != stored %r"
                % (name, recomputed, stored_c1))
        label = label_of_c1(stored_c1)
        if label != stored_label:
            raise AcceptanceFailure(
                "label mismatch for %s: recomputed %d != stored %d"
                % (name, label, stored_label))
        error = fusion_exact_error(p_old, p_ext, recomputed)
        if not (0.0 <= float(error) <= HALF_ULP):
            raise AcceptanceFailure(
                "exact-fusion error beyond half ulp for %s: %s" % (name, error))
        facts[name] = {"p_old": p_old, "p_ext": p_ext, "c1_score": recomputed,
                       "label": label, "exact_abs_error": error}
    return facts


def exactness_summary(facts):
    worst = max((facts[name]["exact_abs_error"] for name in facts), default=Fraction(0))
    return {"rows": len(facts), "max_exact_abs_error_fraction": str(worst),
            "max_exact_abs_error_float": float(worst), "half_ulp": HALF_ULP}


# ---------------------------------------------------------------- chunk plans

def _member_name(member):
    if isinstance(member, dict):
        return member.get("file_name")
    return member


def load_chunk_plan(path, expect_size=C1_DAILY_CHUNK_SIZE, expect_count=C1_DAILY_COUNT,
                    expect_chunks=C1_DAILY_CHUNKS):
    """Load and verify a chunk plan document against the fixed daily geometry."""
    plan = load_json_strict(path)
    chunks = plan.get("chunks")
    if not isinstance(chunks, list) or not chunks:
        raise AcceptanceFailure("chunk plan lacks a non-empty 'chunks' array")
    if len(chunks) != expect_chunks:
        raise AcceptanceFailure(
            "chunk plan must have exactly %d chunks, got %d" % (expect_chunks, len(chunks)))
    sizes = []
    for index, chunk in enumerate(chunks):
        members = (chunk or {}).get("members")
        if not isinstance(members, list) or not members:
            raise AcceptanceFailure("chunk %d lacks a non-empty members array" % index)
        names = []
        for member in members:
            name = member.get("file_name") if isinstance(member, dict) else member
            if not isinstance(name, str) or not name:
                raise AcceptanceFailure("chunk %d has an invalid member name" % index)
            names.append(name)
        if len(names) != len(set(names)):
            raise AcceptanceFailure("chunk %d repeats a member" % index)
        sizes.append(len(names))
    expected_tail = expect_count - expect_size * (expect_chunks - 1)
    if sizes != [expect_size] * (expect_chunks - 1) + [expected_tail]:
        raise AcceptanceFailure(
            "chunk sizes must be %dx%d + %d, got %r"
            % (expect_size, expect_chunks - 1, expected_tail, sizes))
    if sum(sizes) != expect_count:
        raise AcceptanceFailure(
            "chunk plan covers %d members, expected %d" % (sum(sizes), expect_count))
    return plan


def check_chunk_closure(chunk_plans, member_names):
    """Every member exactly once across all plans; no cross-plan duplicates."""
    seen = {}
    for plan_index, plan in enumerate(chunk_plans):
        for chunk in plan["chunks"]:
            for member in chunk["members"]:
                name = member.get("file_name") if isinstance(member, dict) else member
                if name in seen:
                    raise AcceptanceFailure(
                        "member %s appears in plans %d and %d"
                        % (name, seen[name], plan_index))
                seen[name] = plan_index
    expected, actual = set(member_names), set(seen)
    missing, extra = sorted(expected - actual), sorted(actual - expected)
    if missing or extra:
        raise AcceptanceFailure(
            "chunk closure mismatch: missing=%d %s... extra=%d %s..."
            % (len(missing), missing[:3], len(extra), extra[:3]))
    return {"members": len(seen), "plans": len(chunk_plans)}


# ---------------------------------------------------------------- frozen identity

def verify_official_manifest_structure(path, expected_count=C1_DAILY_COUNT):
    """Structural check of a test manifest (no frozen-SHA binding)."""
    manifest = load_json_strict(path)
    if manifest.get("scope") != OFFICIAL_MANIFEST_SCOPE:
        raise AcceptanceFailure("unexpected manifest scope: %r" % (manifest.get("scope"),))
    records = manifest.get("records")
    if not isinstance(records, list) or manifest.get("count") != expected_count \
            or len(records) != expected_count:
        raise AcceptanceFailure("manifest count/records mismatch")
    names = [r.get("file_name") for r in records]
    if len(names) != len(set(names)):
        raise AcceptanceFailure("manifest contains duplicate file_name")
    for name, record in zip(names, records):
        if not isinstance(record, dict) or record.get("file_name") != name:
            raise AcceptanceFailure("manifest record/name mismatch near: " + repr(name))
        if not _plain_basename(name):
            raise AcceptanceFailure("manifest file_name is not a basename: " + repr(name))
        if name.lower().rsplit(".", 1)[-1] != "jpg":
            raise AcceptanceFailure("manifest member is not a .jpg: " + name)
        digest = record.get("sha256")
        if not isinstance(digest, str) or len(digest) != 64 \
                or any(c not in "0123456789abcdef" for c in digest):
            raise AcceptanceFailure("manifest sha256 malformed for: " + name)
        size = record.get("bytes")
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise AcceptanceFailure("manifest bytes malformed for: " + name)
        if record.get("mode") != "RGB":
            raise AcceptanceFailure("manifest mode mismatch for: " + name)
    if "sha256" in manifest:
        raise AcceptanceFailure("manifest carries a stale self-hash field")
    return manifest


def verify_official_manifest_identity(path, expected_sha=OFFICIAL_MANIFEST_SHA):
    """The frozen manifest: exact bytes SHA, scope, record structure, C1 identity."""
    if sha256_file(path) != expected_sha:
        raise AcceptanceFailure("test manifest bytes do not match the frozen SHA256")
    manifest = verify_official_manifest_structure(path, expected_count=C1_DAILY_COUNT)
    if manifest.get("candidate") != C1_CANDIDATE \
            or manifest.get("threshold") != C1_THRESHOLD \
            or manifest.get("model_logical_sha256") != C1_COMBINED_LOGICAL_SHA:
        raise AcceptanceFailure("manifest candidate/threshold/model identity mismatch")
    return manifest


def verify_c1_package(package_root):
    """Independently re-verify the frozen C1 package: manifest + all 75 members."""
    package_root = Path(package_root)
    manifest_path = package_root / "combined_manifest_20261011.json"
    manifest = load_json_strict(manifest_path)
    if sha256_file(manifest_path) != C1_COMBINED_MANIFEST_SHA:
        raise AcceptanceFailure("C1 combined manifest bytes changed")
    if manifest.get("pack_sha256") != C1_COMBINED_LOGICAL_SHA:
        raise AcceptanceFailure("C1 logical pack SHA changed")
    config = manifest.get("config") or {}
    if config.get("threshold") != C1_THRESHOLD or config.get("candidate") != C1_CANDIDATE:
        raise AcceptanceFailure("C1 manifest config identity mismatch")
    members = manifest.get("members") or {}
    verified = 0
    for name, item in members.items():
        rel = PurePosixPath(name)
        if rel.is_absolute() or ".." in rel.parts or name.startswith("/") or "\\" in name:
            raise AcceptanceFailure("unsafe model member path: " + name)
        member_path = package_root.joinpath(*rel.parts)
        if not member_path.is_file():
            raise AcceptanceFailure("model member missing: " + name)
        if member_path.stat().st_size != item.get("bytes"):
            raise AcceptanceFailure("model member size mismatch: " + name)
        if sha256_file(member_path) != item.get("sha256"):
            raise AcceptanceFailure("model member sha256 mismatch: " + name)
        verified += 1
    if verified != 75:
        raise AcceptanceFailure("C1 package member count changed: %d" % verified)
    branch_sha = {}
    for branch, frozen in (("V_official", V_OFFICIAL_PACK_SHA),
                           ("V_external", V_EXTERNAL_PACK_SHA)):
        recorded = ((config.get("branches") or {}).get(branch) or {}).get("pack_sha256")
        if recorded != frozen:
            raise AcceptanceFailure("%s branch pack identity changed" % branch)
        branch_sha[branch] = recorded
    return {"pass": True, "members": verified, "pack_sha256": C1_COMBINED_LOGICAL_SHA,
            "branch_pack_sha256": branch_sha, "threshold": C1_THRESHOLD}


def verify_c1_tar(tar_path) -> bool:
    return sha256_file(tar_path) == C1_TAR_SHA


def check_threshold_boundary_examples():
    """Synthetic proof that label arithmetic sits exactly on the frozen threshold."""
    checks = [
        (C1_THRESHOLD, 1),
        (math.nextafter(C1_THRESHOLD, 0.0), 0),
        (math.nextafter(C1_THRESHOLD, math.inf), 1),
        (0.0, 0),
        (1.0, 1),
    ]
    failures = []
    for score, want in checks:
        got = label_of_c1(score)
        if got != want:
            failures.append({"score": repr(score), "got": got, "want": want})
    fused = fuse_c1(C1_THRESHOLD, C1_THRESHOLD)
    if fused != C1_THRESHOLD:
        failures.append({"case": "threshold_with_itself", "got": repr(fused),
                         "want": repr(C1_THRESHOLD)})
    return failures
