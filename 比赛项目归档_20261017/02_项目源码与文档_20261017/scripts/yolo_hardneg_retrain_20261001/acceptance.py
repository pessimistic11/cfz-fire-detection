"""Independent recomputation for the YOLO hard-negative retrain round.

Re-derives ensemble scores, the pooled threshold (independently coded plateau
scan with the frozen tie-break chain), all metrics, gates, per-source results,
error migration and sensitivity from the prediction CSVs alone.  No model is
retrained.  Refuses to overwrite an existing verification record.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

from . import protocol as P
from .protocol import (
    ALL_NEGATIVE_FOLD,
    DISPUTED,
    FOLDS,
    FROZEN_THRESHOLD,
    SEEDS,
    load_authoritative_oof,
    load_fold_rows,
    sha256_file,
)


def _count(labels: list[int], scores: list[float], threshold: float) -> dict:
    tp = fp = fn = tn = 0
    for label, score in zip(labels, scores):
        pred = score >= threshold
        if pred and label:
            tp += 1
        elif pred:
            fp += 1
        elif label:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1}


def _independent_threshold(labels: list[int], scores: list[float]) -> dict:
    """Separately coded plateau scan; spec identical to scripts/n3_calibrate_oof.py."""
    unique = sorted(set(scores))
    intervals = [(0.0, unique[0])]
    intervals.extend((left, right) for left, right in zip(unique, unique[1:]))
    intervals.append((unique[-1], 1.0))
    best = None
    best_key = None
    for lower, upper in intervals:
        threshold = (lower + upper) / 2.0 if upper > lower else upper
        counts = _count(labels, scores, threshold)
        key = (counts["f1"], counts["recall"], upper - lower,
               -abs(threshold - 0.11), -threshold)
        if best_key is None or key > best_key:
            best_key = key
            best = {"threshold": threshold, "plateau_lower_exclusive": lower,
                    "plateau_upper_inclusive": upper, "plateau_width": upper - lower,
                    **counts}
    return best


def _read_prediction_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["true_label"] = int(row["true_label"])
        row["fold"] = int(row["fold"])
        row["max_conf"] = float(row["max_conf"])
    return rows


def _state(pred: int, label: int) -> str:
    if pred and label:
        return "TP"
    if pred:
        return "FP"
    if label:
        return "FN"
    return "TN"


def verify(root: Path) -> dict:
    root = Path(root)
    verdict = json.loads((root / "evaluation" / "verdict.json").read_text(encoding="utf-8"))
    outer = list(csv.DictReader((root / "evaluation" / "outer_predictions.csv").open(newline="", encoding="utf-8-sig")))
    if len(outer) != 1100:
        raise ValueError(f"outer predictions must cover 1100 rows, got {len(outer)}")
    fold_info = {row["file_name"]: row for row in load_fold_rows()}

    rebuilt: dict[str, dict] = {}
    for fold in FOLDS:
        per_seed: dict[str, dict[str, float]] = defaultdict(dict)
        for seed in SEEDS:
            for row in _read_prediction_csv(root / "predictions" / f"candidate_fold{fold}_seed{seed}.csv"):
                per_seed[row["file_name"]][str(seed)] = row["max_conf"]
        if len(per_seed) != sum(1 for r in fold_info.values() if int(r["fold"]) == fold):
            raise ValueError(f"fold {fold} member count mismatch")
        for name, scores in per_seed.items():
            if len(scores) != len(SEEDS):
                raise ValueError(f"missing seeds for {name}")
            rebuilt[name] = {
                "ensemble_score": sum(scores[str(s)] for s in SEEDS) / len(SEEDS),
                "seeds": scores,
            }

    checks: dict[str, bool] = {}
    checks["ensemble_rebuild"] = all(
        abs(rebuilt[row["file_name"]]["ensemble_score"] - float(row["ensemble_score"])) <= 1e-12
        for row in outer
    )

    labels = [int(row["true_label"]) for row in outer]
    scores = [rebuilt[row["file_name"]]["ensemble_score"] for row in outer]
    independent = _independent_threshold(labels, scores)
    checks["threshold_match"] = independent["threshold"] == verdict["threshold"]
    cand = _count(labels, scores, independent["threshold"])
    checks["overall_counts"] = all(
        cand[key] == verdict["candidate_metrics"][key] for key in ("tp", "fp", "fn", "tn")
    )
    checks["overall_f1"] = abs(cand["f1"] - verdict["candidate_metrics"]["f1"]) <= 1e-12

    n3_rows = load_authoritative_oof()
    n3_by_name = {row["file_name"]: row for row in n3_rows}
    n3_scores = [n3_by_name[row["file_name"]]["ensemble_score"] for row in outer]
    n3_counts = _count(labels, n3_scores, FROZEN_THRESHOLD)
    checks["n3_counts"] = all(
        n3_counts[key] == verdict["n3_metrics"][key] for key in ("tp", "fp", "fn", "tn")
    )

    n3_local_by_name: dict[str, dict[str, float]] = defaultdict(dict)
    for fold in FOLDS:
        for seed in SEEDS:
            for row in _read_prediction_csv(root / "predictions" / f"control_fold{fold}_seed{seed}.csv"):
                n3_local_by_name[row["file_name"]][str(seed)] = row["max_conf"]
    if len(n3_local_by_name) != 1100 or any(len(v) != len(SEEDS) for v in n3_local_by_name.values()):
        raise ValueError("control arm must cover 1100 images with exactly 3 seeds each")
    n3_local_scores = [sum(n3_local_by_name[row["file_name"]][str(s)] for s in SEEDS) / len(SEEDS) for row in outer]
    n3_local_counts = _count(labels, n3_local_scores, FROZEN_THRESHOLD)
    checks["n3_local_counts"] = all(
        n3_local_counts[key] == verdict["n3_local_metrics"][key] for key in ("tp", "fp", "fn", "tn")
    ) if "n3_local_metrics" in verdict else False

    grouped: dict[str, list[int]] = defaultdict(list)
    grouped_n3: dict[str, list[float]] = defaultdict(list)
    grouped_n3_local: dict[str, list[float]] = defaultdict(list)
    grouped_cand: dict[str, list[float]] = defaultdict(list)
    for idx, row in enumerate(outer):
        name = row["file_name"]
        source = fold_info[name]["source_family"]
        grouped[source].append(int(row["true_label"]))
        grouped_n3[source].append(n3_by_name[name]["ensemble_score"])
        grouped_n3_local[source].append(n3_local_scores[idx])
        grouped_cand[source].append(rebuilt[name]["ensemble_score"])
    per_source_match = True
    for source, member_labels in grouped.items():
        v = verdict["per_source_candidate"][source]
        n3v = verdict["per_source_n3"][source]
        c = _count(member_labels, grouped_cand[source], independent["threshold"])
        n3c = _count(member_labels, grouped_n3[source], FROZEN_THRESHOLD)
        for key in ("tp", "fp", "fn", "tn"):
            per_source_match &= c[key] == v[key]
            per_source_match &= n3c[key] == n3v[key]
        if "per_source_n3_local" in verdict:
            lv = verdict["per_source_n3_local"][source]
            lc = _count(member_labels, grouped_n3_local[source], FROZEN_THRESHOLD)
            for key in ("tp", "fp", "fn", "tn"):
                per_source_match &= lc[key] == lv[key]
        if all(label == 0 for label in member_labels):
            per_source_match &= v["f1"] is None and n3v["f1"] is None
    checks["per_source"] = bool(per_source_match)

    migration: dict[str, int] = defaultdict(int)
    migration_local: dict[str, int] = defaultdict(int)
    for row in outer:
        name = row["file_name"]
        cand_pred = int(rebuilt[name]["ensemble_score"] >= independent["threshold"])
        label = int(row["true_label"])
        migration[f"{_state(n3_by_name[name]['pred'], label)}_to_{_state(cand_pred, label)}"] += 1
        local_pred = int((sum(n3_local_by_name[name][str(s)] for s in SEEDS) / len(SEEDS)) >= FROZEN_THRESHOLD)
        migration_local[f"{_state(local_pred, label)}_to_{_state(cand_pred, label)}"] += 1
    checks["migration"] = dict(migration) == verdict["migration"] and sum(migration.values()) == 1100
    checks["migration_local"] = (
        "migration_local" not in verdict or
        (dict(migration_local) == verdict["migration_local"] and sum(migration_local.values()) == 1100)
    )

    kept_names = [row["file_name"] for row in outer if row["file_name"] not in DISPUTED]
    kept_labels = [int(fold_info[name]["label"]) for name in kept_names]
    cand_sens = _count(kept_labels, [rebuilt[name]["ensemble_score"] for name in kept_names], independent["threshold"])
    n3_sens = _count(kept_labels, [n3_by_name[name]["ensemble_score"] for name in kept_names], FROZEN_THRESHOLD)
    n3_local_sens = _count(kept_labels, [sum(n3_local_by_name[name][str(s)] for s in SEEDS) / len(SEEDS) for name in kept_names], FROZEN_THRESHOLD)
    checks["sensitivity"] = (
        abs(cand_sens["f1"] - verdict["sensitivity"]["candidate"]["f1"]) <= 1e-12
        and abs(n3_sens["f1"] - verdict["sensitivity"]["n3"]["f1"]) <= 1e-12
        and ("n3_local" not in verdict["sensitivity"]
             or abs(n3_local_sens["f1"] - verdict["sensitivity"]["n3_local"]["f1"]) <= 1e-12)
    )

    mixed_names = sorted({
        fold_info[row["file_name"]]["source_family"] for row in outer
        if int(fold_info[row["file_name"]]["fold"]) != ALL_NEGATIVE_FOLD
    })
    eps = P.SOURCE_F1_EPS
    not_below_local = sum(
        1 for name in mixed_names
        if verdict["per_source_candidate"][name]["f1"] is not None
        and verdict["per_source_candidate"][name]["f1"] + eps >= verdict["per_source_n3_local"][name]["f1"]
    ) if "per_source_n3_local" in verdict else -1
    checks["gates_consistent"] = verdict["gates"] == {
        "f1": verdict["candidate_metrics"]["f1"] >= P.GATE_F1,
        "recall": verdict["candidate_metrics"]["recall"] >= P.GATE_RECALL,
        "fewer_fp": verdict["candidate_metrics"]["fp"] < P.GATE_FP_STRICTLY_BELOW,
        "families": not_below_local >= 3,
    } and ("mixed_sources_not_below_n3_local" not in verdict
           or verdict["mixed_sources_not_below_n3_local"] == not_below_local)

    seals = {}
    for stage in ("prepare", "control", "baseline", "evaluate"):
        seal_path = root / "seals" / f"{stage}_seal.json"
        if not seal_path.is_file():
            seals[stage] = "missing"
            continue
        payload = json.loads(seal_path.read_text(encoding="utf-8"))
        seals[stage] = all(
            sha256_file(root / record["path"]) == record["sha256"]
            for record in payload["files"]
        )
    checks["seals"] = all(v is True for v in seals.values())

    payload = {
        "round": "yolo_hardneg_retrain_20261001",
        "verified_at": time.time(),
        "independent_threshold": independent["threshold"],
        "checks": checks,
        "seals": seals,
        "all_pass": all(bool(v) for v in checks.values()),
        "note": "no model retraining; threshold scan, counts, gates, migration and seals recomputed independently",
    }
    out = root / "verification" / "verification.json"
    if out.exists():
        raise FileExistsError(f"refuse overwrite: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=P.RUN_ROOT)
    args = parser.parse_args(argv)
    payload = verify(args.run_root)
    print(json.dumps({"all_pass": payload["all_pass"], "checks": payload["checks"]}, ensure_ascii=False))
    return 0 if payload["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
