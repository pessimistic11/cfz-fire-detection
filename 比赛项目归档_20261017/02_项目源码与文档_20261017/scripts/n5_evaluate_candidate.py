"""Evaluate one N5 single-seed source-isolated OOF candidate."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Sequence


EXPECTED_MEMBERS = 1100
LEGACY_THRESHOLD = 0.11
SMALL_DISTANT = {"极小火焰", "远景火焰"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def metrics(labels: Sequence[int], predictions: Sequence[int]) -> dict[str, float | int]:
    tp = fp = fn = tn = 0
    for label, pred in zip(labels, predictions):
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
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": len(labels), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "specificity": specificity, "f1": f1,
    }


def choose_threshold(labels: Sequence[int], scores: Sequence[float]) -> dict[str, float | int]:
    unique = sorted(set(scores))
    if not unique:
        raise ValueError("no scores")
    intervals = [(0.0, unique[0])]
    intervals.extend(zip(unique, unique[1:]))
    intervals.append((unique[-1], 1.0))
    candidates = []
    for lower, upper in intervals:
        threshold = upper if lower == upper else (lower + upper) / 2.0
        predictions = [int(score >= threshold) for score in scores]
        current = metrics(labels, predictions)
        candidates.append(
            {
                **current,
                "threshold": threshold,
                "plateau_lower_exclusive": lower,
                "plateau_upper_inclusive": upper,
                "plateau_width": upper - lower,
            }
        )
    return max(
        candidates,
        key=lambda row: (
            row["f1"], row["recall"], row["plateau_width"],
            -abs(row["threshold"] - LEGACY_THRESHOLD), -row["threshold"],
        ),
    )


def flow_counts(labels: Sequence[int], baseline: Sequence[int], candidate: Sequence[int]) -> dict[str, int]:
    flows = Counter()
    for label, before, after in zip(labels, baseline, candidate):
        before_state = "TP" if label and before else "FN" if label else "FP" if before else "TN"
        after_state = "TP" if label and after else "FN" if label else "FP" if after else "TN"
        flows[f"{before_state}->{after_state}"] += 1
    return dict(sorted(flows.items()))


def paired_bootstrap_delta(
    labels: Sequence[int], baseline: Sequence[int], candidate: Sequence[int],
    *, samples: int = 2000, seed: int = 20260827,
) -> dict[str, float | int | str]:
    rng = random.Random(seed)
    n = len(labels)
    deltas = []
    for _ in range(samples):
        indices = [rng.randrange(n) for _ in range(n)]
        sampled_labels = [labels[index] for index in indices]
        before = [baseline[index] for index in indices]
        after = [candidate[index] for index in indices]
        deltas.append(float(metrics(sampled_labels, after)["f1"]) - float(metrics(sampled_labels, before)["f1"]))
    deltas.sort()
    return {
        "method": "paired image bootstrap of F1 delta; each model uses its frozen calibrated threshold",
        "seed": seed,
        "resamples": samples,
        "delta_f1_p2_5": deltas[int(samples * 0.025)],
        "delta_f1_p97_5": deltas[min(samples - 1, int(samples * 0.975))],
    }


def evaluate(
    *, candidate: str, prediction_dir: Path, manifest_path: Path, reference_path: Path,
    review_path: Path, config_path: Path, output_dir: Path,
) -> dict[str, object]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    seeds = [int(seed) for seed in config["seeds"]]
    if len(seeds) != 1:
        raise ValueError(f"single-seed evaluator expected one seed, got {seeds}")
    seed = seeds[0]
    manifest_rows = read_csv(manifest_path)
    reference_rows = read_csv(reference_path)
    review_rows = read_csv(review_path)
    if len(manifest_rows) != EXPECTED_MEMBERS or len(reference_rows) != EXPECTED_MEMBERS:
        raise ValueError("manifest and N3 reference must both contain 1100 rows")
    manifest_by_name = {row["file_name"]: row for row in manifest_rows}
    reference_by_name = {row["file_name"]: row for row in reference_rows}
    if set(manifest_by_name) != set(reference_by_name):
        raise ValueError("manifest/reference member mismatch")

    candidate_by_name: dict[str, dict[str, str]] = {}
    prediction_inputs = []
    for fold in range(5):
        path = prediction_dir / f"fold{fold}_seed{seed}.csv"
        rows = read_csv(path)
        expected = {name for name, row in manifest_by_name.items() if int(row["fold"]) == fold}
        actual = {row["file_name"] for row in rows}
        if actual != expected or len(rows) != len(actual):
            raise ValueError(f"fold {fold} prediction member mismatch")
        candidate_by_name.update({row["file_name"]: row for row in rows})
        prediction_inputs.append({"path": str(path), "sha256": sha256_file(path), "fold": fold, "seed": seed})
    if set(candidate_by_name) != set(manifest_by_name):
        raise ValueError("pooled candidate predictions do not cover 1100 members")

    ordered_names = [row["file_name"] for row in manifest_rows]
    labels = [int(manifest_by_name[name]["label"]) for name in ordered_names]
    candidate_scores = [float(candidate_by_name[name]["score"]) for name in ordered_names]
    baseline_scores = [float(reference_by_name[name][f"seed{seed}"]) for name in ordered_names]
    ensemble_scores = [float(reference_by_name[name]["ensemble_score"]) for name in ordered_names]
    candidate_selected = choose_threshold(labels, candidate_scores)
    baseline_selected = choose_threshold(labels, baseline_scores)
    ensemble_threshold = 0.03267567345
    candidate_preds = [int(score >= float(candidate_selected["threshold"])) for score in candidate_scores]
    baseline_preds = [int(score >= float(baseline_selected["threshold"])) for score in baseline_scores]
    ensemble_preds = [int(score >= ensemble_threshold) for score in ensemble_scores]
    candidate_metrics = metrics(labels, candidate_preds)
    baseline_metrics = metrics(labels, baseline_preds)
    ensemble_metrics = metrics(labels, ensemble_preds)

    review_by_name = {row["file_name"]: row for row in review_rows}
    category_stats: dict[str, Counter] = defaultdict(Counter)
    small_distant_net = 0
    for index, name in enumerate(ordered_names):
        review = review_by_name.get(name)
        if not review:
            continue
        category = review["user_final_category"].strip() or review["semantic_category"].strip()
        key = f"{review['error_type']}::{category}"
        category_stats[key]["members"] += 1
        if baseline_preds[index] == labels[index]:
            category_stats[key]["baseline_correct"] += 1
        if candidate_preds[index] == labels[index]:
            category_stats[key]["candidate_correct"] += 1
        if baseline_preds[index] != labels[index] and candidate_preds[index] == labels[index]:
            category_stats[key]["corrected"] += 1
            if category in SMALL_DISTANT:
                small_distant_net += 1
        if baseline_preds[index] == labels[index] and candidate_preds[index] != labels[index]:
            category_stats[key]["regressed"] += 1
            if category in SMALL_DISTANT:
                small_distant_net -= 1

    f1_delta = float(candidate_metrics["f1"]) - float(baseline_metrics["f1"])
    tp_loss = int(baseline_metrics["tp"]) - int(candidate_metrics["tp"])
    screening_checks = {
        "delta_f1_at_least_0_003": f1_delta >= 0.003,
        "recall_at_least_0_94": float(candidate_metrics["recall"]) >= 0.94,
    }
    if candidate == "N5.H":
        screening_checks.update(
            {
                "fp_reduction_at_least_8": int(candidate_metrics["fp"]) <= int(baseline_metrics["fp"]) - 8,
                "tp_loss_at_most_3": tp_loss <= 3,
            }
        )
    elif candidate == "N5.R":
        screening_checks.update(
            {
                "small_distant_net_recovery_at_least_2": small_distant_net >= 2,
                "total_fn_not_worse_than_baseline": int(candidate_metrics["fn"]) <= int(baseline_metrics["fn"]),
            }
        )

    max_abs_score_difference = max(abs(a - b) for a, b in zip(candidate_scores, baseline_scores))
    if candidate == "N5.0":
        screening_checks = {
            "maximum_absolute_score_difference_at_most_1e_8": max_abs_score_difference <= 1e-8,
            "calibrated_predictions_identical": candidate_preds == baseline_preds,
        }
        decision = "PASS_REPLAY" if all(screening_checks.values()) else "FAIL_REPLAY_STOP"
    else:
        decision = "ELIGIBLE_FOR_THREE_SEED_EXPANSION" if all(screening_checks.values()) else "STOP_AFTER_SINGLE_SEED"

    pooled_rows = []
    for index, name in enumerate(ordered_names):
        pooled_rows.append(
            {
                "file_name": name,
                "true_label": labels[index],
                "fold": manifest_by_name[name]["fold"],
                "source_family": manifest_by_name[name]["source_family"],
                f"seed{seed}": f"{candidate_scores[index]:.12g}",
                "candidate_score": f"{candidate_scores[index]:.12g}",
                "candidate_pred": candidate_preds[index],
                "baseline_score": f"{baseline_scores[index]:.12g}",
                "baseline_pred": baseline_preds[index],
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    pooled_path = output_dir / "pooled_oof_predictions.csv"
    with pooled_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pooled_rows[0]))
        writer.writeheader()
        writer.writerows(pooled_rows)

    report = {
        "schema_version": 1,
        "candidate_id": candidate,
        "seed": seed,
        "decision": decision,
        "screening_is_not_formal_promotion": True,
        "screening_checks": screening_checks,
        "candidate_result": {"threshold": candidate_selected, "metrics": candidate_metrics},
        "n3_same_seed_reference": {"threshold": baseline_selected, "metrics": baseline_metrics},
        "n3_three_seed_reference": {"threshold": ensemble_threshold, "metrics": ensemble_metrics},
        "delta_vs_same_seed": {
            "f1": f1_delta,
            "recall": float(candidate_metrics["recall"]) - float(baseline_metrics["recall"]),
            "precision": float(candidate_metrics["precision"]) - float(baseline_metrics["precision"]),
            "specificity": float(candidate_metrics["specificity"]) - float(baseline_metrics["specificity"]),
        },
        "flows_vs_same_seed": flow_counts(labels, baseline_preds, candidate_preds),
        "small_distant_net_recovery_vs_same_seed": small_distant_net,
        "semantic_error_atlas_diagnostics": {key: dict(value) for key, value in sorted(category_stats.items())},
        "paired_bootstrap": paired_bootstrap_delta(labels, baseline_preds, candidate_preds),
        "maximum_absolute_score_difference_vs_same_seed": max_abs_score_difference,
        "inputs": {
            "manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
            "reference": {"path": str(reference_path), "sha256": sha256_file(reference_path)},
            "review": {"path": str(review_path), "sha256": sha256_file(review_path)},
            "config": {"path": str(config_path), "sha256": sha256_file(config_path)},
            "predictions": prediction_inputs,
        },
        "pooled_predictions": {"path": str(pooled_path), "sha256": sha256_file(pooled_path)},
        "warning": (
            "The same official 1100 images informed the N3 error taxonomy. This is a source-isolated "
            "development comparison, not an independent hidden-test estimate."
        ),
    }
    report_path = output_dir / "single_seed_evaluation.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=("N5.0", "N5.H", "N5.R"), required=True)
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(
        candidate=args.candidate,
        prediction_dir=args.prediction_dir,
        manifest_path=args.manifest,
        reference_path=args.reference,
        review_path=args.review,
        config_path=args.config,
        output_dir=args.output_dir,
    )
    print(json.dumps({"candidate": args.candidate, "decision": report["decision"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
