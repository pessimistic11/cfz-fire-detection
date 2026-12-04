"""Training-side OOF diagnostics (three fixed thresholds) and the historical fold1 replay.

Diagnostics: recompute the frozen three-threshold table from the authoritative pooled OOF
CSV and prove it reproduces the plan's numbers exactly.  This is historical training-side
evidence only - it is never written into the formal prediction CSV and does not promise
official scores.

Replay: the historical fold1 question is separate from production-weight scoring: use the
fold1 seed20260721 fold weights and its registered CSV (never the production weights).
The registered CSV was produced on a different platform; differences are recorded and the
engineering tolerance is not silently widened.  The bounded path is additionally compared
against the fresh whole-list reference run on this platform.
"""
from __future__ import annotations

import csv
from pathlib import Path

from .common import (
    FOLDS_CSV_PATH,
    FOLDS_CSV_SHA256,
    N3_ARCHIVE_ROOT,
    OOF_CSV_PATH,
    OOF_CSV_SHA256,
    SCOPE,
    SEEDS,
    TRAIN_IMAGES_FLAT_DIR,
    InputError,
    ensure_dir,
    object_sha,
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


def run_oof_replay(run_root: Path, *, device: str = "0") -> dict:
    """Fold1 seed20260721 replay: registered CSV vs fresh whole-list vs fresh bounded."""
    run_root = Path(run_root)
    engineering_root = ensure_dir(run_root / "engineering")
    engineering = ensure_dir(run_root / "engineering" / "replay_20261016")
    folds_rows = list(csv.DictReader(FOLDS_CSV_PATH.open(newline="", encoding="utf-8-sig")))
    fold_rows = [row for row in folds_rows if int(row["fold"]) == 1]
    if len(fold_rows) != 82:
        raise InputError(f"fold1 member count drift: {len(fold_rows)}")

    registered_csv = N3_ARCHIVE_ROOT / "oof_predictions" / "fold1_seed20260721.csv"
    fold_weight = N3_ARCHIVE_ROOT / "oof" / "fold1_seed20260721" / "weights" / "last.pt"
    if not registered_csv.is_file() or not fold_weight.is_file():
        raise InputError("registered fold1 replay inputs missing")
    registered = {}
    with registered_csv.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            registered[str(row["file_name"])] = float(row["max_conf"])

    # verify member bytes against the folds CSV hashes before replaying
    members = []
    byte_mismatches = []
    for row in fold_rows:
        path = TRAIN_IMAGES_FLAT_DIR / row["file_name"]
        if not path.is_file():
            raise InputError(f"fold1 image missing: {path}")
        actual = sha256_file(path)
        if actual != row["sha256"]:
            byte_mismatches.append(row["file_name"])
        members.append({"file_name": row["file_name"], "path": str(path), "sha256": actual})
    if byte_mismatches:
        raise InputError(f"fold1 image byte sha mismatch: {byte_mismatches[:5]}")
    if set(registered) != {m["file_name"] for m in members}:
        raise InputError("registered fold1 CSV member set differs from folds CSV")

    # fresh whole-list reference with fold weights (the exact historical entry shape)
    from ultralytics import YOLO

    from .bounded_predictor import apply_precision_profile, extract_result, run_bounded_scores
    from .reference_io import decoded_pixel_sha, reference_load_bgr

    apply_precision_profile()
    model = YOLO(str(fold_weight))
    ref_results = list(model.predict(
        source=[m["path"] for m in members], imgsz=640, conf=0.001, device=device, verbose=False, stream=False,
    ))
    if len(ref_results) != len(members):
        raise InputError("reference replay result count drift")
    reference = {}
    for member, result in zip(members, ref_results):
        reference[member["file_name"]] = extract_result(result)["score"]
    del model
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # pragma: no cover
        pass

    # fresh bounded with fold weights; global flag frozen from the full set
    full_members = []
    for member in members:
        array = reference_load_bgr(member["path"])
        full_members.append({
            **member,
            "width": int(array.shape[1]),
            "height": int(array.shape[0]),
            "decoded_pixel_sha256": decoded_pixel_sha(array),
        })
    global_same_shapes = len({(m["width"], m["height"]) for m in full_members}) == 1
    bounded_rows, bounded_stats = run_bounded_scores(
        fold_weight, sha256_file(fold_weight), full_members,
        microbatch=16, global_same_shapes=global_same_shapes, device=device,
    )
    bounded = {row["file_name"]: row["score"] for row in bounded_rows}

    def diff(a: dict, b: dict) -> dict:
        deltas = {name: abs(a[name] - b[name]) for name in a}
        worst = sorted(deltas.items(), key=lambda item: -item[1])[:10]
        return {
            "max_abs_diff": max(deltas.values()),
            "mean_abs_diff": sum(deltas.values()) / len(deltas),
            "top": [{"file_name": name, "abs_diff": value} for name, value in worst],
        }

    label_diffs = {
        candidate_id: sum(
            1 for name in reference
            if label_of(bounded[name], threshold_value(candidate_id)) != label_of(reference[name], threshold_value(candidate_id))
        )
        for candidate_id in ("N3_LOW", "N3_BASE", "N3_HIGH")
    }

    receipt = {
        "schema_version": 1,
        "scope": f"{SCOPE}_oof_replay",
        "created_at_utc": utc_now(),
        "fold": 1,
        "seed": 20260721,
        "fold_weight": str(fold_weight),
        "fold_weight_sha256": sha256_file(fold_weight),
        "registered_csv": str(registered_csv),
        "registered_csv_sha256": sha256_file(registered_csv),
        "members": len(members),
        "global_same_shapes": global_same_shapes,
        "reference_vs_registered": diff(reference, registered),
        "bounded_vs_registered": diff(bounded, registered),
        "bounded_vs_reference_on_this_platform": diff(bounded, reference),
        "three_threshold_label_diffs_bounded_vs_reference": label_diffs,
        "bounded_stats": bounded_stats,
        "notes": [
            "registered CSV was produced on a different platform; those differences are cross-platform and are reported, not tolerance-widened.",
            "bounded_vs_reference is the engineering check on THIS platform (<=1e-6 required; label diffs must be 0).",
        ],
    }
    receipt["pass"] = bool(
        receipt["bounded_vs_reference_on_this_platform"]["max_abs_diff"] <= 1e-6
        and all(value == 0 for value in label_diffs.values())
    )
    receipt["receipt_sha256"] = object_sha(receipt)
    write_json(engineering_root / "oof_replay_20261016.json", receipt)

    # historical tool invocation as an additional recorded receipt (application order preserved)
    from .common import PYTHON_EXE, PROJECT_ROOT, run_logged

    tool_receipt = engineering / "replay_tool_receipt_20261016.json"
    tool_run = run_logged(
        [
            str(PYTHON_EXE), "-m", "scripts.school_selection.diagnose_yolo_replay",
            "--manifest", str(FOLDS_CSV_PATH),
            "--image-dir", str(TRAIN_IMAGES_FLAT_DIR),
            "--prediction-csv", str(registered_csv),
            "--weight", str(fold_weight),
            "--fold", "1",
            "--output", str(tool_receipt),
            "--device", device,
        ],
        cwd=PROJECT_ROOT,
        log_path=engineering / "replay_tool_run.log",
    )
    receipt["historical_tool"] = {
        "exit_code": tool_run["exit_code"],
        "log": tool_run["log"],
        "log_sha256": tool_run["log_sha256"],
        "receipt": str(tool_receipt),
        "receipt_sha256": sha256_file(tool_receipt) if tool_receipt.is_file() else None,
    }
    write_json(engineering_root / "oof_replay_20261016.json", receipt)
    return receipt
