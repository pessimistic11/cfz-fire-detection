"""Pool N3 OOF scores and freeze the image-level ensemble threshold.

Primary selection is maximum pooled image-level F1.  Ties are broken by
Recall (the competition rule), then by the widest score-free threshold
plateau (stability), and finally by proximity to the historical 0.11 value.
No ensemble weights are searched: all three seeds remain exactly 1/3.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

SEEDS = (20260721, 20260722, 20260723)
EXPECTED_MEMBERS = 1100
LEGACY_THRESHOLD = 0.11


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metrics(labels: list[int], scores: list[float], threshold: float) -> dict:
    tp = fp = fn = tn = 0
    for label, score in zip(labels, scores):
        pred = int(score >= threshold)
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
    return {
        "n": len(labels), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1,
        "positive_rate": (tp + fp) / len(labels) if labels else 0.0,
    }


def threshold_plateaus(scores: list[float]) -> list[dict]:
    unique = sorted(set(scores))
    if not unique:
        raise ValueError("no scores")
    intervals: list[tuple[float, float]] = []
    # threshold is inclusive (score >= threshold).  These representatives cover
    # every distinct classification obtainable inside [0, 1].
    intervals.append((0.0, unique[0]))
    intervals.extend((left, right) for left, right in zip(unique, unique[1:]))
    intervals.append((unique[-1], 1.0))
    result = []
    for lower, upper in intervals:
        threshold = (lower + upper) / 2.0
        # For a zero-width boundary (possible only at 0/1), retain the boundary.
        if upper == lower:
            threshold = upper
        result.append({
            "threshold": threshold,
            "plateau_lower_exclusive": lower,
            "plateau_upper_inclusive": upper,
            "plateau_width": upper - lower,
        })
    return result


def choose_threshold(labels: list[int], scores: list[float]) -> dict:
    candidates = []
    for plateau in threshold_plateaus(scores):
        current = metrics(labels, scores, plateau["threshold"])
        candidates.append({**plateau, **current})
    best = max(
        candidates,
        key=lambda row: (
            row["f1"], row["recall"], row["plateau_width"],
            -abs(row["threshold"] - LEGACY_THRESHOLD), -row["threshold"],
        ),
    )
    return {"selected": best, "candidate_count": len(candidates)}


def bootstrap_ci(labels: list[int], scores: list[float], threshold: float, *, samples: int = 2000, seed: int = 20260820) -> dict:
    rng = random.Random(seed)
    n = len(labels)
    values = []
    for _ in range(samples):
        indices = [rng.randrange(n) for _ in range(n)]
        values.append(metrics([labels[i] for i in indices], [scores[i] for i in indices], threshold)["f1"])
    values.sort()
    return {
        "method": "paired image bootstrap with frozen threshold",
        "seed": seed,
        "resamples": samples,
        "f1_p2_5": values[int(samples * 0.025)],
        "f1_p97_5": values[min(samples - 1, int(samples * 0.975))],
    }


def load_manifest(path: Path) -> dict[str, dict]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != EXPECTED_MEMBERS:
        raise ValueError(f"fold manifest must have {EXPECTED_MEMBERS} rows, got {len(rows)}")
    result = {}
    for row in rows:
        name = row["file_name"]
        if name in result:
            raise ValueError(f"duplicate manifest member: {name}")
        result[name] = {
            "label": int(row["label"]), "fold": int(row["fold"]),
            "source_family": row["source_family"],
        }
    return result


def load_predictions(prediction_dir: Path, manifest: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    inputs = []
    by_image: dict[str, dict[int, float]] = defaultdict(dict)
    for fold in sorted({row["fold"] for row in manifest.values()}):
        expected_names = {name for name, row in manifest.items() if row["fold"] == fold}
        for seed in SEEDS:
            path = prediction_dir / f"fold{fold}_seed{seed}.csv"
            if not path.is_file():
                raise FileNotFoundError(f"missing OOF prediction: {path}")
            with path.open(newline="", encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            names = [row["file_name"] for row in rows]
            if len(names) != len(set(names)):
                raise ValueError(f"duplicate prediction member in {path}")
            if set(names) != expected_names:
                raise ValueError(f"prediction members do not equal fold {fold}: {path}")
            for row in rows:
                name = row["file_name"]
                if int(row["true_label"]) != manifest[name]["label"]:
                    raise ValueError(f"label mismatch for {name} in {path}")
                score = float(row["max_conf"])
                if not 0.0 <= score <= 1.0:
                    raise ValueError(f"score outside [0,1] for {name}: {score}")
                by_image[name][seed] = score
            inputs.append({"path": str(path), "sha256": sha256_file(path), "fold": fold, "seed": seed})
    if set(by_image) != set(manifest):
        raise ValueError("pooled prediction members differ from manifest")
    pooled = []
    for name in sorted(manifest, key=str.casefold):
        seed_scores = by_image[name]
        if set(seed_scores) != set(SEEDS):
            raise ValueError(f"image lacks all three seed predictions: {name}")
        pooled.append({
            "file_name": name,
            "true_label": manifest[name]["label"],
            "fold": manifest[name]["fold"],
            "source_family": manifest[name]["source_family"],
            "seed20260721": seed_scores[20260721],
            "seed20260722": seed_scores[20260722],
            "seed20260723": seed_scores[20260723],
            "ensemble_score": sum(seed_scores.values()) / 3.0,
        })
    return pooled, inputs


def calibrate(manifest_path: Path, prediction_dir: Path, *, bootstrap_samples: int = 2000) -> tuple[dict, list[dict]]:
    manifest = load_manifest(manifest_path)
    pooled, inputs = load_predictions(prediction_dir, manifest)
    labels = [row["true_label"] for row in pooled]
    scores = [row["ensemble_score"] for row in pooled]
    selection = choose_threshold(labels, scores)
    threshold = selection["selected"]["threshold"]
    for row in pooled:
        row["pred"] = int(row["ensemble_score"] >= threshold)
    fold_metrics = {}
    for fold in sorted({row["fold"] for row in pooled}):
        subset = [row for row in pooled if row["fold"] == fold]
        fold_metrics[str(fold)] = metrics(
            [row["true_label"] for row in subset], [row["ensemble_score"] for row in subset], threshold
        )
    seed_metrics = {}
    for seed in SEEDS:
        key = f"seed{seed}"
        seed_metrics[str(seed)] = metrics(labels, [row[key] for row in pooled], threshold)
    payload = {
        "schema_version": 1,
        "protocol": "n3_frozen_equal_seed_oof_calibration",
        "manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
        "prediction_inputs": inputs,
        "seeds": list(SEEDS),
        "weights": [1 / 3, 1 / 3, 1 / 3],
        "selection_rule": ["maximum pooled image-level F1", "maximum Recall", "widest score-free plateau", "closest to legacy 0.11"],
        "threshold": threshold,
        "threshold_plateau": {
            "lower_exclusive": selection["selected"]["plateau_lower_exclusive"],
            "upper_inclusive": selection["selected"]["plateau_upper_inclusive"],
            "width": selection["selected"]["plateau_width"],
        },
        "candidate_count": selection["candidate_count"],
        "pooled_oof_metrics": metrics(labels, scores, threshold),
        "per_fold_metrics": fold_metrics,
        "per_seed_metrics_at_frozen_threshold": seed_metrics,
        "bootstrap_95_ci": bootstrap_ci(labels, scores, threshold, samples=bootstrap_samples),
        "important_boundary": "OOF metrics estimate the protocol; final 1100-image models must not be scored on their own training data as a generalization claim.",
    }
    return payload, pooled


def write_outputs(payload: dict, pooled: list[dict], output_dir: Path) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refuse non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "pooled_oof_predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pooled[0]))
        writer.writeheader()
        writer.writerows(pooled)
    payload["pooled_predictions"] = {"path": str(csv_path), "sha256": sha256_file(csv_path)}
    (output_dir / "frozen_calibration.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    args = parser.parse_args(argv)
    payload, pooled = calibrate(args.manifest, args.prediction_dir, bootstrap_samples=args.bootstrap_samples)
    write_outputs(payload, pooled, args.output_dir)
    print(json.dumps({"threshold": payload["threshold"], **payload["pooled_oof_metrics"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
