"""rev2 anchor evaluation (no GPU, no workers): re-evaluate the frozen attempt1 raw anchor
scores under the published rev2 engineering criteria.

Provenance (see engineering/evidence_reuse_bridge_20261016.json): the 36 raw per-seed
anchor score files were produced in ``attempt1_20261016`` under the base protocol and the
base final source.  This stage never claims they ran under rev2; it re-reads them and
applies the rev2 decision criteria:

- per-seed per-image max abs score error vs the same-set whole-list reference <= 2e-6;
- per-seed three-threshold label differences = 0 (strict ``>=`` on unrounded scores);
- three-seed ensemble (``math.fsum(seed scores)/3.0``, unrounded) max abs error <= 1e-6;
- ensemble three-threshold label differences = 0.

The numbers are cross-checked for exact equality against the coordinator's published
independent numeric recheck (reviews/n3_engineering_continuation_20261016).  No anchor
worker exists in this module: GPU anchor reruns are forbidden by the rev2 instruction.
"""
from __future__ import annotations

import json
from pathlib import Path

from .common import (
    BASE_STOP_RELEASE_SHA256,
    COORDINATOR_RECHECK_PATH,
    COORDINATOR_RECHECK_SHA256,
    ENSEMBLE_TOLERANCE,
    REUSE_SOURCE_RUN_ROOT,
    SCOPE,
    SEEDS,
    SINGLE_SEED_TOLERANCE,
    StateError,
    ensure_dir,
    object_sha,
    read_json,
    read_jsonl,
    sha256_file,
    utc_now,
    write_json,
)
from .labels import THRESHOLD_IDS, ensemble_score, label_of, threshold_value

MODES = ("bounded16", "bounded8")


def _load_anchor_scores(run_root: Path, set_id: str, mode: str, seed: int) -> tuple[dict[str, float], Path]:
    path = Path(run_root) / "engineering" / "anchor" / "runs" / set_id / f"{mode}__seed{seed}" / "scores_20261016.jsonl"
    if not path.is_file():
        raise StateError(f"raw anchor file missing: {path}")
    rows = read_jsonl(path)
    scores: dict[str, float] = {}
    for row in rows:
        name = row["file_name"]
        if name in scores:
            raise StateError(f"duplicate member {name} in {path}")
        value = float(row["score"])
        if not (value == value and 0.0 <= value <= 1.0):  # NaN-safe range check
            raise StateError(f"score out of range for {name} in {path}: {value}")
        scores[name] = value
    if not rows:
        raise StateError(f"empty raw anchor file: {path}")
    return scores, path


def evaluate_block(
    *,
    set_id: str,
    mode: str,
    ref_seeds: dict[int, dict[str, float]],
    bound_seeds: dict[int, dict[str, float]],
    member_names: list[str],
    single_tol: float = SINGLE_SEED_TOLERANCE,
    ensemble_tol: float = ENSEMBLE_TOLERANCE,
) -> dict:
    """Pure comparison core for one (set, mode) block.  Tolerances are parameters so the
    boundary behaviour is unit-testable; real invocations use the published constants."""
    expected = set(member_names)
    per_seed: dict[str, dict] = {}
    worst_single: list[tuple[float, int, str]] = []
    for seed in SEEDS:
        ref = ref_seeds[seed]
        bound = bound_seeds[seed]
        if set(ref) != expected or set(bound) != expected:
            raise StateError(f"member set mismatch in ({set_id}, {mode}, seed {seed})")
        deltas = {name: abs(bound[name] - ref[name]) for name in member_names}
        worst_name = max(deltas, key=lambda name: deltas[name])
        label_diffs = {
            candidate_id: sum(
                1
                for name in member_names
                if label_of(bound[name], threshold_value(candidate_id)) != label_of(ref[name], threshold_value(candidate_id))
            )
            for candidate_id in THRESHOLD_IDS
        }
        per_seed[str(seed)] = {
            "max_abs_error": deltas[worst_name],
            "worst_file_name": worst_name,
            "threshold_label_differences": label_diffs,
        }
        worst_single.append((deltas[worst_name], seed, worst_name))

    max_single = max(item[0] for item in worst_single)
    single_labels_ok = all(
        value == 0
        for seed_block in per_seed.values()
        for value in seed_block["threshold_label_differences"].values()
    )

    ens_ref = {name: ensemble_score([ref_seeds[seed][name] for seed in SEEDS]) for name in member_names}
    ens_bound = {name: ensemble_score([bound_seeds[seed][name] for seed in SEEDS]) for name in member_names}
    ens_deltas = {name: abs(ens_bound[name] - ens_ref[name]) for name in member_names}
    worst_ens_name = max(ens_deltas, key=lambda name: ens_deltas[name])
    max_ens = ens_deltas[worst_ens_name]
    ens_label_diffs = {
        candidate_id: sum(
            1
            for name in member_names
            if label_of(ens_bound[name], threshold_value(candidate_id)) != label_of(ens_ref[name], threshold_value(candidate_id))
        )
        for candidate_id in THRESHOLD_IDS
    }

    block_pass = (
        max_single <= single_tol
        and single_labels_ok
        and max_ens <= ensemble_tol
        and all(value == 0 for value in ens_label_diffs.values())
    )
    return {
        "set": set_id,
        "mode": mode,
        "members": len(member_names),
        "per_seed": per_seed,
        "max_single_seed_error": max_single,
        "single_seed_tolerance": single_tol,
        "single_seed_within_tolerance": max_single <= single_tol,
        "single_seed_label_differences_zero": single_labels_ok,
        "max_ensemble_error": max_ens,
        "ensemble_tolerance": ensemble_tol,
        "ensemble_within_tolerance": max_ens <= ensemble_tol,
        "ensemble_threshold_label_differences": ens_label_diffs,
        "ensemble_label_differences_zero": all(value == 0 for value in ens_label_diffs.values()),
        "worst_single_seed_members": [
            {"seed": seed, "file_name": name, "abs_error": delta}
            for delta, seed, name in sorted(worst_single, reverse=True)[:5]
        ],
        "worst_ensemble_member": {"file_name": worst_ens_name, "abs_error": max_ens},
        "pass": block_pass,
    }


def _core_numbers(block: dict) -> dict:
    return {
        "set": block["set"],
        "mode": block["mode"],
        "members": block["members"],
        "per_seed": {
            seed: {
                "max_abs_error": entry["max_abs_error"],
                "threshold_label_differences": entry["threshold_label_differences"],
            }
            for seed, entry in block["per_seed"].items()
        },
        "max_single_seed_error": block["max_single_seed_error"],
        "max_ensemble_error": block["max_ensemble_error"],
        "ensemble_threshold_label_differences": block["ensemble_threshold_label_differences"],
    }


def run_anchor_eval(run_root: Path, *, write: bool = True) -> dict:
    run_root = Path(run_root)
    plan_path = REUSE_SOURCE_RUN_ROOT / "engineering" / "anchor_plan_20261016.json"
    plan = read_json(plan_path)
    plan_sha = sha256_file(plan_path)
    plan_modes = tuple(plan["modes"])
    plan_seeds = tuple(int(seed) for seed in plan["seeds"])
    if set(plan_modes) != {"reference", *MODES}:
        raise StateError(f"anchor plan modes drift: {plan_modes}")
    if plan_seeds != tuple(SEEDS):
        raise StateError(f"anchor plan seeds drift: {plan_seeds}")

    raw_files: dict[str, str] = {}
    results: list[dict] = []
    for set_id in sorted(plan["sets"]):
        member_names = [member["file_name"] for member in plan["sets"][set_id]["members"]]
        for mode in MODES:
            ref_seeds: dict[int, dict[str, float]] = {}
            bound_seeds: dict[int, dict[str, float]] = {}
            for seed in SEEDS:
                ref, ref_path = _load_anchor_scores(REUSE_SOURCE_RUN_ROOT, set_id, "reference", seed)
                bound, bound_path = _load_anchor_scores(REUSE_SOURCE_RUN_ROOT, set_id, mode, seed)
                ref_seeds[seed] = ref
                bound_seeds[seed] = bound
                raw_files[str(ref_path)] = sha256_file(ref_path)
                raw_files[str(bound_path)] = sha256_file(bound_path)
            results.append(
                evaluate_block(
                    set_id=set_id, mode=mode, ref_seeds=ref_seeds, bound_seeds=bound_seeds, member_names=member_names
                )
            )
    if len(results) != len(plan["sets"]) * len(MODES):
        raise StateError("anchor evaluation block count drift")
    if len(raw_files) != 36:
        raise StateError(f"expected 36 raw anchor files, bound {len(raw_files)}")

    # ---- cross-check: exact equality with the coordinator's published independent recheck
    if sha256_file(COORDINATOR_RECHECK_PATH) != COORDINATOR_RECHECK_SHA256:
        raise StateError("coordinator recheck file sha changed; refusing to cross-check against a different document")
    recheck = read_json(COORDINATOR_RECHECK_PATH)
    recheck_by_key = {(entry["set"], entry["mode"]): entry for entry in recheck["results"]}
    mismatches: list[dict] = []
    for block in results:
        entry = recheck_by_key.get((block["set"], block["mode"]))
        if entry is None:
            mismatches.append({"set": block["set"], "mode": block["mode"], "kind": "missing_block"})
            continue
        core = _core_numbers(block)
        for field in ("members", "max_single_seed_error", "max_ensemble_error"):
            if entry[field] != core[field]:
                mismatches.append({"set": block["set"], "mode": block["mode"], "field": field,
                                   "mine": core[field], "coordinator": entry[field]})
        for seed, seed_block in core["per_seed"].items():
            coord_seed = entry["per_seed"][seed]
            if coord_seed["max_abs_error"] != seed_block["max_abs_error"]:
                mismatches.append({"set": block["set"], "mode": block["mode"], "field": f"per_seed[{seed}].max_abs_error",
                                   "mine": seed_block["max_abs_error"], "coordinator": coord_seed["max_abs_error"]})
            if coord_seed["threshold_label_differences"] != seed_block["threshold_label_differences"]:
                mismatches.append({"set": block["set"], "mode": block["mode"], "field": f"per_seed[{seed}].threshold_label_differences",
                                   "mine": seed_block["threshold_label_differences"],
                                   "coordinator": coord_seed["threshold_label_differences"]})
        if entry["ensemble_threshold_label_differences"] != core["ensemble_threshold_label_differences"]:
            mismatches.append({"set": block["set"], "mode": block["mode"], "field": "ensemble_threshold_label_differences",
                               "mine": core["ensemble_threshold_label_differences"],
                               "coordinator": entry["ensemble_threshold_label_differences"]})
    if mismatches:
        raise StateError(f"rev2 evaluation disagrees with the coordinator recheck: {mismatches[:5]}")

    # ---- re-hash the coordinator's bound raw files against our own hashes
    coordinator_files = recheck["raw_anchor_files"]
    raw_mismatches = []
    for path_str, recorded_sha in coordinator_files.items():
        actual = raw_files.get(path_str)
        if actual is None:
            raw_mismatches.append({"path": path_str, "kind": "not_bound_by_rev2_eval"})
        elif actual != recorded_sha:
            raw_mismatches.append({"path": path_str, "kind": "sha_changed", "mine": actual, "coordinator": recorded_sha})
    if len(coordinator_files) != 36:
        raw_mismatches.append({"kind": "coordinator_raw_file_count", "value": len(coordinator_files)})
    if raw_mismatches:
        raise StateError(f"raw anchor file hashes disagree with the coordinator record: {raw_mismatches[:5]}")

    old_release_path = REUSE_SOURCE_RUN_ROOT / "release" / "engineering_release_20261016.json"
    old_release_sha = sha256_file(old_release_path)

    overall_pass = all(block["pass"] for block in results)
    receipt = {
        "schema_version": 1,
        "scope": f"{SCOPE}_anchor_rev2_comparison",
        "created_at_utc": utc_now(),
        "criteria": {
            "single_seed_tolerance": SINGLE_SEED_TOLERANCE,
            "ensemble_tolerance": ENSEMBLE_TOLERANCE,
            "label_differences_per_seed_and_ensemble": 0,
            "ensemble_definition": "math.fsum(three seed scores in frozen order)/3.0, unrounded",
            "label_rule": "int(unrounded_score >= float(value_decimal))",
        },
        "raw_source": {
            "run_root": str(REUSE_SOURCE_RUN_ROOT),
            "anchor_plan": {"path": str(plan_path), "sha256": plan_sha},
            "raw_files": dict(sorted(raw_files.items())),
            "raw_files_count": len(raw_files),
        },
        "coordinator_crosscheck": {
            "path": str(COORDINATOR_RECHECK_PATH),
            "sha256": COORDINATOR_RECHECK_SHA256,
            "blocks_compared": len(results),
            "mismatches": 0,
            "raw_files_rehashed": len(coordinator_files),
            "raw_mismatches": 0,
            "proposed_seed_abs_tolerance": recheck["proposed_seed_abs_tolerance"],
            "proposed_ensemble_abs_tolerance": recheck["proposed_ensemble_abs_tolerance"],
        },
        "old_release": {
            "path": str(old_release_path),
            "sha256": old_release_sha,
            "expected_base_stop_sha256": BASE_STOP_RELEASE_SHA256,
            "unchanged_and_still_stop": old_release_sha == BASE_STOP_RELEASE_SHA256,
        },
        "results": results,
        "max_single_seed_error_overall": max(block["max_single_seed_error"] for block in results),
        "max_ensemble_error_overall": max(block["max_ensemble_error"] for block in results),
        "pass": overall_pass,
        "evidence_reuse_statement": (
            "The 36 raw anchor score files were produced in attempt1_20261016 under the base protocol and the "
            "base final source. They are re-evaluated here under rev2 criteria; no GPU anchor rerun was performed "
            "in rev2 (see the evidence reuse bridge). The old engineering gate remains failed and unchanged."
        ),
        "notes": [
            "Comparison core is pure; unit tests exercise the exact 2e-6 / 1e-6 boundaries plus label-change rejection.",
            "No formal scoring artifacts exist at this stage; formal scoring still requires a fresh rev2 G0 release.",
        ],
    }
    receipt["receipt_sha256"] = object_sha(receipt)
    if write:
        engineering = ensure_dir(run_root / "engineering")
        write_json(engineering / "anchor_rev2_comparison_20261016.json", receipt)
    return receipt
