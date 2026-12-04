"""Training-side OOF diagnostics (three fixed thresholds) and the rev2 fold1 replay re-evaluation.

Diagnostics: recompute the frozen three-threshold table from the authoritative pooled OOF
CSV and prove it reproduces the plan's numbers exactly.  This is historical training-side
evidence only - it is never written into the formal prediction CSV and does not promise
official scores.

Replay re-evaluation (rev2): the fold1 bounded-vs-reference replay was executed in
attempt1 under the base protocol/source and signed there; its per-image raw values were
not persisted, so it cannot be re-derived from raw.  rev2 re-evaluates the signed receipt
under the rev2 single-seed tolerance (<= 2e-6) and records the reuse basis explicitly
(the numeric units that produced it are byte-identical between base final source and
rev2; see source_diff_rev2).  No GPU replay is re-run in rev2.
"""
from __future__ import annotations

import csv
from pathlib import Path

from .common import (
    FOLDS_CSV_PATH,
    FOLDS_CSV_SHA256,
    OOF_CSV_PATH,
    OOF_CSV_SHA256,
    REUSE_SOURCE_RUN_ROOT,
    SCOPE,
    SEEDS,
    SINGLE_SEED_TOLERANCE,
    InputError,
    ensure_dir,
    object_sha,
    read_json,
    sha256_file,
    utc_now,
    write_json,
)
from .labels import THRESHOLD_DECIMALS  # noqa: F401  (documented dependency for receipts)
from .labels import label_of, threshold_value

EXPECTED_TABLE = {
    "N3_LOW": {"tp": 836, "fp": 190, "fn": 28, "tn": 46, "precision": 0.814815, "recall": 0.967593, "f1": 0.884656},
    "N3_BASE": {"tp": 818, "fp": 158, "fn": 46, "tn": 78, "precision": 0.838115, "recall": 0.946759, "f1": 0.889130},
    "N3_HIGH": {"tp": 762, "fp": 126, "fn": 102, "tn": 110, "precision": 0.858108, "recall": 0.881944, "f1": 0.869863},
}


def _confusion(labels: list[int], truths: list[int]) -> dict:
    tp = sum(1 for p, t in zip(labels, truths) if p == 1 and t == 1)
    fp = sum(1 for p, t in zip(labels, truths) if p == 1 and t == 0)
    fn = sum(1 for p, t in zip(labels, truths) if p == 0 and t == 1)
    tn = sum(1 for p, t in zip(labels, truths) if p == 0 and t == 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": round(precision, 6), "recall": round(recall, 6), "f1": round(f1, 6)}


def run_oof_diagnostics(run_root: Path) -> dict:
    import math

    run_root = Path(run_root)
    engineering = ensure_dir(run_root / "engineering")
    oof_sha = sha256_file(OOF_CSV_PATH)
    folds_sha = sha256_file(FOLDS_CSV_PATH)
    if oof_sha != OOF_CSV_SHA256:
        raise InputError(f"OOF csv sha mismatch: {oof_sha}")
    if folds_sha != FOLDS_CSV_SHA256:
        raise InputError(f"folds csv sha mismatch: {folds_sha}")

    with OOF_CSV_PATH.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1100:
        raise InputError(f"OOF row count drift: {len(rows)}")

    fsum_exact = 0
    fsum_vs_registered_max = 0.0
    sum_differs_rows = []
    registered_records = []
    for row in rows:
        seeds = [float(row[f"seed{seed}"]) for seed in SEEDS]
        registered = float(row["ensemble_score"])
        recomputed = math.fsum(seeds) / 3.0
        delta = abs(recomputed - registered)
        fsum_vs_registered_max = max(fsum_vs_registered_max, delta)
        if recomputed == registered:
            fsum_exact += 1
        plain = (seeds[0] + seeds[1] + seeds[2]) / 3.0
        if plain != recomputed:
            sum_differs_rows.append({"file_name": row["file_name"], "fsum": recomputed, "plain_sum": plain})
        registered_records.append({
            "file_name": row["file_name"],
            "truth": int(row["true_label"]),
            "ensemble_score": registered,
        })
    if fsum_vs_registered_max != 0.0:
        raise InputError(f"registered ensemble column disagrees with math.fsum recompute: max {fsum_vs_registered_max}")

    table: dict[str, dict] = {}
    for candidate_id in ("N3_LOW", "N3_BASE", "N3_HIGH"):
        threshold = threshold_value(candidate_id)
        labels = [label_of(rec["ensemble_score"], threshold) for rec in registered_records]
        truths = [rec["truth"] for rec in registered_records]
        metrics = _confusion(labels, truths)
        expected = EXPECTED_TABLE[candidate_id]
        for key in ("tp", "fp", "fn", "tn", "precision", "recall", "f1"):
            if metrics[key] != expected[key]:
                raise InputError(f"OOF table mismatch for {candidate_id}.{key}: {metrics[key]} != {expected[key]}")
        table[candidate_id] = {
            "threshold_decimal": THRESHOLD_DECIMALS[candidate_id],
            **metrics,
            "matches_plan_table": True,
        }

    positives = sum(rec["truth"] for rec in registered_records)
    report = {
        "schema_version": 1,
        "scope": f"{SCOPE}_oof_diagnostics",
        "created_at_utc": utc_now(),
        "oof_csv": str(OOF_CSV_PATH),
        "oof_csv_sha256": oof_sha,
        "folds_csv": str(FOLDS_CSV_PATH),
        "folds_csv_sha256": folds_sha,
        "members": len(rows),
        "positive_members": positives,
        "negative_members": len(rows) - positives,
        "fsum_recompute_equals_registered": fsum_exact == len(rows),
        "fsum_vs_registered_max_abs_diff": fsum_vs_registered_max,
        "plain_sum_differs_examples": sum_differs_rows[:5],
        "plain_sum_differs_rows": len(sum_differs_rows),
        "table": table,
        "notes": [
            "Historical pooled OOF diagnostics: 864 positive / 236 negative historical composition may differ from the official set.",
            "Diagnostics only: never written into the formal prediction CSV; no score promise; thresholds were fixed in plan and protocol before N3 scoring.",
        ],
    }
    report["report_sha256"] = object_sha(report)
    write_json(engineering / "oof_diagnostics_20261016.json", report)
    return report


def run_replay_reeval(run_root: Path, *, write: bool = True) -> dict:
    """Re-evaluate the signed attempt1 fold1 replay receipt under the rev2 single-seed
    criterion.  Reuse basis: the original replay stage did not persist per-image raw
    values, so the signed receipt is the deepest available record; the numeric units that
    produced it (bounded_predictor/reference_io) are byte-identical to rev2."""
    run_root = Path(run_root)
    old_path = REUSE_SOURCE_RUN_ROOT / "engineering" / "oof_replay_20261016.json"
    if not old_path.is_file():
        raise InputError(f"attempt1 replay receipt missing: {old_path}")
    old_sha = sha256_file(old_path)
    replay = read_json(old_path)
    if replay.get("scope") != "n3_threshold_portfolio_20261016_oof_replay":
        raise InputError(f"unexpected replay receipt scope: {replay.get('scope')}")
    bounded_vs_ref = replay["bounded_vs_reference_on_this_platform"]["max_abs_diff"]
    label_diffs = replay["three_threshold_label_diffs_bounded_vs_reference"]
    within = bounded_vs_ref <= SINGLE_SEED_TOLERANCE
    label_diffs_zero = all(value == 0 for value in label_diffs.values())
    receipt = {
        "schema_version": 1,
        "scope": f"{SCOPE}_replay_reeval",
        "created_at_utc": utc_now(),
        "old_receipt": {"path": str(old_path), "sha256": old_sha},
        "reuse_basis": (
            "Signed attempt1 receipt; the original replay stage did not persist per-image raw "
            "values, so a raw re-derivation is impossible. The numeric units that produced it "
            "(bounded_predictor/reference_io) are byte-identical to rev2 (see source_diff_rev2)."
        ),
        "fold": replay["fold"],
        "seed": replay["seed"],
        "members": replay["members"],
        "bounded_vs_reference_on_this_platform": replay["bounded_vs_reference_on_this_platform"],
        "single_seed_tolerance": SINGLE_SEED_TOLERANCE,
        "within_tolerance": within,
        "three_threshold_label_diffs": label_diffs,
        "label_diffs_zero": label_diffs_zero,
        "reference_vs_registered_cross_platform_max_abs_diff": replay["reference_vs_registered"]["max_abs_diff"],
        "old_verdict_under_base_criteria": replay["pass"],
        "old_tool_exit": replay.get("historical_tool", {}).get("exit_code"),
        "pass": bool(within and label_diffs_zero),
        "notes": [
            "rev2 verdict only re-applies the published tolerance; the numbers are the signed attempt1 measurements.",
            "The cross-platform registered-CSV difference is informational (historical fold1 CSV was produced elsewhere).",
        ],
    }
    receipt["receipt_sha256"] = object_sha(receipt)
    if write:
        engineering = ensure_dir(run_root / "engineering")
        write_json(engineering / "replay_reeval_rev2_20261016.json", receipt)
    return receipt
