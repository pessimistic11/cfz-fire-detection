"""Source diff and classification: sealed final attempt1 source vs the rev2 module.

Hard assertions:
- the numeric/engine files (bounded_predictor, reference_io, labels, shard_engine,
  derive_stage, pack_entry_template, __init__) are byte-identical between the sealed
  final source and rev2 - if not, the old anchors could not be re-evaluated;
- every added/changed file carries a classification reason (an unclassified change
  fails the stage).

Writes engineering/source_diff_rev2_20261016.json plus a unified-diff artifact.
"""
from __future__ import annotations

import difflib
from pathlib import Path

from .common import REUSE_SOURCE_RUN_ROOT, SCOPE, ensure_dir, object_sha, sha256_file, utc_now

SNAPSHOT_DIR = (
    REUSE_SOURCE_RUN_ROOT / "inputs" / "source_revision_20261016" / "source_snapshot_20261016"
)

NUMERIC_IDENTICAL = (
    "__init__.py",
    "bounded_predictor.py",
    "derive_stage.py",
    "labels.py",
    "pack_entry_template.py",
    "reference_io.py",
    "shard_engine.py",
)

CATEGORIES = {
    "common.py": ("IDENTITY_AND_ROUTING", "rev2 SCOPE/PROTOCOL/PLAN/DEFAULT_RUN_ROOT plus rev2 pins and reuse-source constants; no numeric logic"),
    "protocol_io.py": ("VALIDATION", "rev2 scope pin, protocol file sha pin, acceptance 2e-6/1e-6/ensemble-label-0 and revision lineage; member hashing conventions untouched"),
    "prepare_stage.py": ("SEALING", "seals the rev2 instruction and rev2 protocol plus the frozen base plan/protocol lineage; rehash/decode scan logic untouched"),
    "env_report.py": ("NAMING", "environment scope string only"),
    "independent_recompute.py": ("NAMING", "standalone independent-recompute scope string only; the script shares no code with the package by design"),
    "battery_stage.py": ("NAMING", "pytest path now targets the rev2 tests; battery numerics unchanged (evidence reused)"),
    "accept_stage.py": ("VALIDATION_ROUTING", "rev2 release/G1 filenames; independent recompute protocol path; strict battery fixtures and expected members both use the same eight names, with rejection reasons retained"),
    "score_stage.py": ("EVIDENCE_BINDING", "release evidence file list bound to the rev2 set; scoring/merge/shard logic untouched"),
    "package_stage.py": ("DELIVERY_VALIDATION_ROUTING", "rev2 pack routing and replay evidence; reject delivery-ready status if offline recheck fails; current known best metadata updated, numeric inference unchanged"),
    "review_materials.py": ("MATERIALS", "rev2 G0/G1 drafts and reviewer instructions"),
    "verify_stage.py": ("VERIFICATION", "rev2 inputs/engineering verification including bridge, source diff and reused-evidence checks"),
    "anchor_stage.py": ("EVALUATION", "GPU anchor workers removed; evaluation-only re-evaluation of frozen raw scores with the ensemble block and rev2 tolerances"),
    "oof_stage.py": ("EVALUATION", "OOF diagnostics unchanged; GPU replay replaced by signed-receipt re-evaluation"),
    "__main__.py": ("CLI", "rev2 command surface; anchor worker commands removed"),
    "bridge_stage.py": ("NEW_STAGE", "evidence reuse bridge builder"),
    "source_diff_stage.py": ("NEW_STAGE", "this source diff/classification builder"),
    "tests/test_units.py": ("TESTS", "adapted suite plus rev2 boundary/label/pixel/identity negatives"),
}


def _tree_identity(root: Path) -> dict[str, str]:
    files = {}
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        files[path.relative_to(root).as_posix()] = sha256_file(path)
    return files


def build_source_diff() -> dict:
    module_dir = Path(__file__).resolve().parent
    old = _tree_identity(SNAPSHOT_DIR)
    new = _tree_identity(module_dir)

    added = sorted(set(new) - set(old))
    removed = sorted(set(old) - set(new))
    common = sorted(set(old) & set(new))
    changed = [name for name in common if old[name] != new[name]]
    identical = [name for name in common if old[name] == new[name]]

    numeric_checks = {}
    for name in NUMERIC_IDENTICAL:
        numeric_checks[name] = {
            "old": old.get(name),
            "new": new.get(name),
            "byte_identical": old.get(name) is not None and old.get(name) == new.get(name),
        }
    numeric_ok = all(entry["byte_identical"] for entry in numeric_checks.values())

    classifications = {}
    unclassified = []
    for name in added + removed + changed:
        category = CATEGORIES.get(name)
        if category is None:
            unclassified.append(name)
        else:
            classifications[name] = {"category": category[0], "reason": category[1]}

    diff_lines: list[str] = []
    for name in sorted(changed):
        old_text = (SNAPSHOT_DIR / name).read_text(encoding="utf-8").splitlines(keepends=True)
        new_text = (module_dir / name).read_text(encoding="utf-8").splitlines(keepends=True)
        diff_lines.extend(
            difflib.unified_diff(old_text, new_text, fromfile=f"a/{name}", tofile=f"b/{name}")
        )
        diff_lines.append("")

    payload = {
        "schema_version": 1,
        "scope": f"{SCOPE}_source_diff",
        "created_at_utc": utc_now(),
        "old_snapshot_dir": str(SNAPSHOT_DIR),
        "rev2_module_dir": str(module_dir),
        "old_source_release_sha256": object_sha(old),
        "new_source_release_sha256": object_sha(new),
        "counts": {
            "old_files": len(old),
            "new_files": len(new),
            "identical": len(identical),
            "changed": len(changed),
            "added": len(added),
            "removed": len(removed),
        },
        "identical_files": identical,
        "changed_files": changed,
        "added_files": added,
        "removed_files": removed,
        "numeric_identity": numeric_checks,
        "numeric_files_byte_identical": numeric_ok,
        "classifications": classifications,
        "unclassified_changes": unclassified,
        "pass": bool(numeric_ok and not unclassified),
        "notes": [
            "Numeric/engine byte-identity is what allows the frozen attempt1 raw scores and pixel/reload/recovery evidence to be re-evaluated under rev2 without a GPU rerun.",
            "Unified diff artifact: engineering/source_diff_rev2_20261016.diff",
        ],
    }
    payload["report_sha256"] = object_sha({key: value for key, value in payload.items() if key != "report_sha256"})
    return payload


def run_source_diff(run_root: Path, *, write: bool = True) -> dict:
    payload = build_source_diff()
    if write:
        engineering = ensure_dir(Path(run_root) / "engineering")
        from .common import write_json, write_text_atomic

        write_json(engineering / "source_diff_rev2_20261016.json", payload)
        module_dir = Path(__file__).resolve().parent
        diff_lines: list[str] = []
        for name in sorted(payload["changed_files"]):
            old_text = (SNAPSHOT_DIR / name).read_text(encoding="utf-8").splitlines(keepends=True)
            new_text = (module_dir / name).read_text(encoding="utf-8").splitlines(keepends=True)
            diff_lines.extend(difflib.unified_diff(old_text, new_text, fromfile=f"a/{name}", tofile=f"b/{name}"))
            diff_lines.append("")
        write_text_atomic(engineering / "source_diff_rev2_20261016.diff", "".join(diff_lines))
    return payload
