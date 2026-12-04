"""Independent CPU review of sealed rev2 scores; never trains or changes inputs.

Updated 2026-10-07. PR-AUC is non-interpolated sklearn average precision.
This module does not import the experiment's evaluator or threshold scanner.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import platform
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score

N3_SHA = "dcecd4abb0adf8ea61d521d63317dc43d5824665a6a1baa65d5d0c2943bf88d0"
OFFICIAL_SHA = "30b9510b4b0f81cf6a1bcdbf41cdc71374090a78d6965c4cbc24c0c7e6b3a55d"
BRANCHES = {("adapted", "main"): "main", ("adapted", "visual_only"): "visual_only",
            ("adapted", "yn_only"): "yn_only", ("frozen", "control"): "control",
            ("frozen", "yn_only"): "frozen_yn_only"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def load_json(path: Path):
    def reject(value):
        raise ValueError(f"Non-finite JSON constant: {value}")
    return json.loads(path.read_text(encoding="utf-8-sig"),
                      object_pairs_hook=_unique_pairs, parse_constant=reject)


def load_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError("Missing or duplicate CSV columns")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError("Ragged CSV")
    return rows


def bit(value):
    if type(value) is int and value in (0, 1):
        return value
    if type(value) is str and value in ("0", "1"):
        return int(value)
    raise ValueError(f"Expected integer 0/1, got {value!r}")


def probability(value):
    if type(value) not in (int, float, str):
        raise ValueError("Probability must be a number, not bool or container")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid probability") from exc
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError("Probability outside finite [0,1]")
    return result


def confusion(labels, scores, thresholds):
    if len(labels) != len(scores) or len(labels) != len(thresholds):
        raise ValueError("Mismatched scoring members")
    result = dict(tp=0, fp=0, fn=0, tn=0)
    for y, s, t in zip(labels, scores, thresholds):
        y = bit(y)
        pred = int(probability(s) >= probability(t))
        result[("tp" if pred else "fn") if y else ("fp" if pred else "tn")] += 1
    return result


def basic_metrics(c):
    tp, fp, fn, tn = (c[k] for k in ("tp", "fp", "fn", "tn"))
    positives = tp + fn
    return dict(n=tp + fp + fn + tn, **c,
                f1=2 * tp / (2 * tp + fp + fn) if positives else None,
                recall=tp / positives if positives else None,
                precision=tp / (tp + fp) if tp + fp else None,
                specificity=tn / (tn + fp) if tn + fp else None)


def metrics(rows):
    labels = [bit(r["label"]) for r in rows]
    scores = [probability(r["score"]) for r in rows]
    result = basic_metrics(confusion(labels, scores, [r["threshold"] for r in rows]))
    both = len(set(labels)) == 2
    result["roc_auc"] = float(roc_auc_score(labels, scores)) if both else None
    result["pr_auc_average_precision"] = float(average_precision_score(labels, scores)) if both else None
    result["positive_rate"] = sum(labels) / len(rows) if rows else None
    result["predicted_positive_rate"] = (result["tp"] + result["fp"]) / len(rows) if rows else None
    result["score_quantiles_by_label"] = {
        str(label): np.quantile([s for y, s in zip(labels, scores) if y == label],
                               [0, .25, .5, .75, 1], method="linear").tolist()
        if label in labels else None for label in (0, 1)}
    return result


def choose_threshold(labels, scores):
    """Exact rational F1/recall; widest empty interval, lower midpoint.

    Probability-domain boundary intervals are bounded by 0 and 1. Equal
    scores are indivisible and prediction is always score >= threshold.
    """
    labels = [bit(v) for v in labels]
    scores = [probability(v) for v in scores]
    if not labels or len(labels) != len(scores):
        raise ValueError("Empty or mismatched threshold members")
    groups = {}
    for y, s in zip(labels, scores):
        pos, neg = groups.get(s, (0, 0))
        groups[s] = pos + y, neg + 1 - y
    values = sorted(groups)
    total_pos = sum(labels)
    tp, fp, removed = total_pos, len(labels) - total_pos, 0
    best, chosen = None, None
    for index, (low, high) in enumerate(zip([0.0] + values, values + [1.0])):
        representative = (low + high) / 2
        # Consecutive representable floats may have no representable midpoint.
        # With >=, using low would include that sample and change the plateau.
        # Its upper endpoint still represents the intended (low, high] rule.
        if high > low and representative <= low:
            representative = high
        # Remove all scores strictly below this interval's representative.
        while removed < len(values) and values[removed] < representative:
            p, n = groups[values[removed]]
            tp -= p
            fp -= n
            removed += 1
        fn = total_pos - tp
        denominator = 2 * tp + fp + fn
        rank = (Fraction(2 * tp, denominator) if denominator else Fraction(0),
                Fraction(tp, total_pos) if total_pos else Fraction(0),
                high - low, -representative)
        if best is None or rank > best:
            best, chosen = rank, representative
    # Score=1 terminal interval cannot exclude score=1. Recompute rather
    # than interpreting a degenerate interval as an all-negative rule.
    c = confusion(labels, scores, [chosen] * len(scores))
    return chosen, c


def unique_members(rows, key="file_name"):
    names = [r[key] for r in rows]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate image member")
    return {r[key]: r for r in rows}


def construct_inner_pool(outer, arm, branch, role_scores, official, label_map):
    """Build a fresh training-side pool from real role maps and global labels."""
    pool = {}
    for inner in range(5):
        if inner == outer:
            continue
        role = f"inner_o{outer}_i{inner}"
        ys, vs = role_scores["yn"][role], role_scores["visual"][arm][role]
        expected = {n for n, m in official.items() if m["fold"] == inner}
        if set(ys) != expected or set(vs) != expected:
            raise ValueError("Inner role member/source mismatch")
        for n, value in ys.items():
            if n in pool:
                raise ValueError("Duplicate threshold pool member")
            y, v = probability(value), probability(vs[n])
            pool[n] = (y + v) / 2 if branch in ("main", "control") else v if branch == "visual_only" else y
    if set(pool) != {n for n, m in official.items() if m["fold"] != outer}:
        raise ValueError("Outer member entered threshold pool")
    names = sorted(pool)
    return names, [bit(label_map[n]) for n in names], [pool[n] for n in names]


def check_equal(value, expected, description, tolerance=1e-12):
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if value is None or not math.isfinite(float(value)) or abs(value - expected) > tolerance:
            raise ValueError(f"Mismatch: {description}: {value!r} versus {expected!r}")
    elif value != expected:
        raise ValueError(f"Mismatch: {description}")


def paired_migration(reference, candidate, official):
    if set(reference) != set(candidate) or set(candidate) != set(official):
        raise ValueError("Pairing member mismatch")
    overall, sources, rows = Counter(), {}, []
    for name in sorted(official):
        ref, new = reference[name], candidate[name]
        label = official[name]["label"]
        old_wrong = int(ref["score"] >= ref["threshold"]) != label
        new_wrong = int(new["score"] >= new["threshold"]) != label
        category = "FN" if label else "FP"
        transition = ("repaired" if old_wrong and not new_wrong else "introduced" if new_wrong and not old_wrong
                      else "both_wrong" if old_wrong else "both_right")
        key = category + "_" + transition
        overall[key] += 1
        sources.setdefault(str(official[name]["fold"]), Counter())[key] += 1
        rows.append(dict(file_name=name, label=label, fold=official[name]["fold"],
                         source_family=official[name]["source_family"], reference_score=ref["score"],
                         reference_threshold=ref["threshold"], candidate_score=new["score"],
                         candidate_threshold=new["threshold"], error_category=category, transition=transition))
    return dict(overall=dict(overall), sources={k: dict(v) for k, v in sources.items()}), rows


def bootstrap(groups, official):
    counts = {name: [metrics([row for key, row in values.items() if official[key]["fold"] == fold])
                     for fold in range(5)] for name, values in groups.items()}
    records = []
    for sequence in itertools.product(range(5), repeat=5):
        row = {"sources": "".join(map(str, sequence))}
        for name, by_fold in counts.items():
            c = {field: sum(by_fold[f][field] for f in sequence) for field in ("tp", "fp", "fn", "tn")}
            m = basic_metrics(c)
            row[name + "_f1"], row[name + "_recall"] = m["f1"], m["recall"]
        for other in groups:
            if other == "main":
                continue
            for measure in ("f1", "recall"):
                a, b = row["main_" + measure], row[other + "_" + measure]
                row["main_minus_" + other + "_" + measure] = a - b if a is not None and b is not None else None
        records.append(row)
    summary = {}
    for field in records[0]:
        if field == "sources":
            continue
        values = [r[field] for r in records if r[field] is not None]
        summary[field] = dict(valid=len(values), na=3125 - len(values),
                              q025_q50_q975=np.quantile(values, [.025, .5, .975], method="linear").tolist())
    return records, summary


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(eval_dir: Path, official_path: Path, n3_config: Path, output: Path):
    if output.exists():
        raise FileExistsError("Output attempt already exists; no overwrite or resume")
    config = load_json(n3_config)
    n3_path = Path(config["authoritative_oof"]["path"])
    if config["authoritative_oof"]["sha256"] != N3_SHA or sha(n3_path) != N3_SHA:
        raise ValueError("N3 authoritative OOF SHA mismatch")
    if sha(official_path) != OFFICIAL_SHA:
        raise ValueError("Official manifest SHA mismatch")
    paths = [eval_dir / x for x in ("eval_20261007.json", "predictions_20261007.csv",
                                   "role_scores_20261007.json", "acceptance_eval_20261007.json")]
    inputs = paths + [official_path, n3_config, n3_path]
    input_hashes = {str(p): sha(p) for p in inputs}
    evaluation, role_scores, accepted = load_json(paths[0]), load_json(paths[2]), load_json(paths[3])
    if accepted.get("pass") is not True or accepted.get("pilot") is not False:
        raise ValueError("Missing passing full acceptance")
    if evaluation.get("pilot") is not False or evaluation.get("evaluated_outers") != list(range(5)):
        raise ValueError("Evaluation incomplete or pilot")
    if sha(paths[0]) != accepted["eval_sha256"] or sha(paths[1]) != accepted["predictions_sha256"]:
        raise ValueError("Accepted evaluation/prediction hashes differ")
    official = unique_members(load_csv(official_path))
    if len(official) != 1100:
        raise ValueError("Official count not 1100")
    for row in official.values():
        row["label"], row["fold"] = bit(row["label"]), int(row["fold"])
    if Counter(r["label"] for r in official.values()) != {1: 864, 0: 236}:
        raise ValueError("Official class counts changed")
    family_folds = {}
    for r in official.values():
        if r["fold"] not in range(5):
            raise ValueError("Invalid fold")
        family_folds.setdefault(r["source_family"], set()).add(r["fold"])
    if len(family_folds) != 5 or any(len(v) != 1 for v in family_folds.values()):
        raise ValueError("Source family isolation is not five disjoint folds")
    groups = {name: {} for name in BRANCHES.values()}
    for row in load_csv(paths[1]):
        key = (row["arm"], row["candidate"])
        if key not in BRANCHES:
            raise ValueError("Unexpected prediction branch")
        name, file_name = BRANCHES[key], row["file_name"]
        if file_name in groups[name] or file_name not in official:
            raise ValueError("Duplicate or unknown prediction member")
        source = official[file_name]
        label, fold = bit(row["true_label"]), int(row["outer"])
        if label != source["label"] or fold != source["fold"]:
            raise ValueError("Official label/source mismatch")
        score, threshold = probability(row["score"]), probability(row["threshold"])
        check_equal(threshold, evaluation["outs"][str(fold)]["arms"][key[0]][key[1]]["threshold"], "outer threshold")
        role = f"outer_o{fold}"
        y = probability(role_scores["yn"][role][file_name])
        v = probability(role_scores["visual"][key[0]][role][file_name])
        expected = (y + v) / 2 if name in ("main", "control") else v if name == "visual_only" else y
        check_equal(score, expected, "score fusion")
        groups[name][file_name] = dict(file_name=file_name, label=label, fold=fold,
                                      source_family=source["source_family"], score=score, threshold=threshold)
    if any(set(g) != set(official) for g in groups.values()):
        raise ValueError("Incomplete prediction branch")
    n3 = unique_members(load_csv(n3_path))
    if set(n3) != set(official):
        raise ValueError("N3 member mismatch")
    threshold_n3 = probability(config["architecture"]["frozen_threshold"])
    groups["n3"] = {}
    for name, r in n3.items():
        m = official[name]
        if bit(r["true_label"]) != m["label"] or int(r["fold"]) != m["fold"] or r["source_family"] != m["source_family"]:
            raise ValueError("N3 official label/source mismatch")
        score = probability(r["ensemble_score"])
        seeds = [probability(r[f"seed{seed}"]) for seed in (20260721, 20260722, 20260723)]
        check_equal(score, sum(seeds) / 3, "N3 seed mean", 1e-9)
        if bit(r["pred"]) != int(score >= threshold_n3):
            raise ValueError("N3 frozen prediction mismatch")
        groups["n3"][name] = dict(file_name=name, label=m["label"], fold=m["fold"],
                                  source_family=m["source_family"], score=score, threshold=threshold_n3)
    role_keys = {f"outer_o{o}" for o in range(5)} | {f"inner_o{o}_i{i}" for o in range(5) for i in range(5) if o != i}
    for role_map in [role_scores["yn"], *role_scores["visual"].values()]:
        if set(role_map) != role_keys:
            raise ValueError("Role set differs from 25 prescribed roles")
        for key, values in role_map.items():
            f = int(key[-1])
            if set(values) != {n for n, r in official.items() if r["fold"] == f}:
                raise ValueError("Role contains incorrect source members")
            for value in values.values():
                probability(value)
    thresholds = []
    for outer in range(5):
        original_labels = {n: m["label"] for n, m in official.items()}
        perturbed = {n: 1 - m["label"] if m["fold"] == outer else m["label"] for n, m in official.items()}
        for (arm, candidate), name in BRANCHES.items():
            names, labels, scores = construct_inner_pool(outer, arm, name, role_scores, official, original_labels)
            selected, c = choose_threshold(labels, scores)
            entry = evaluation["outs"][str(outer)]["arms"][arm][candidate]
            check_equal(selected, entry["threshold"], "independent threshold", 1e-12)
            check_equal(c, entry["pool_confusion"], "independent pool confusion")
            perturbed_names, perturbed_labels, perturbed_scores = construct_inner_pool(outer, arm, name, role_scores, official, perturbed)
            perturbed_selection = choose_threshold(perturbed_labels, perturbed_scores)
            if names != perturbed_names or scores != perturbed_scores or perturbed_selection != (selected, c):
                raise ValueError("Outer label perturbation changed training-side selection")
            thresholds.append(dict(outer=outer, branch=name, pool_size=len(names), threshold=selected,
                                   pool_names_sha256=hashlib.sha256("\n".join(names).encode()).hexdigest(),
                                   pool_confusion=c, outer_label_perturbation_unchanged=True))
    all_metrics, na_notes = {}, []
    for name, group in groups.items():
        all_metrics[name] = dict(overall=metrics(list(group.values())), sources={})
        for fold in range(5):
            values = [r for r in group.values() if r["fold"] == fold]
            all_metrics[name]["sources"][str(fold)] = dict(source_family=values[0]["source_family"], **metrics(values))
        if name != "n3":
            branch = next(k for k, v in BRANCHES.items() if v == name)
            original = evaluation["overall"][branch[0]][branch[1]]
            check_equal({k: all_metrics[name]["overall"][k] for k in ("tp", "fp", "fn", "tn")}, original["confusion"], "overall confusion")
            for field in ("f1", "recall", "precision", "specificity"):
                check_equal(all_metrics[name]["overall"][field], original["metrics"][field], "overall " + field)
            for fold in range(5):
                computed = all_metrics[name]["sources"][str(fold)]
                saved = evaluation["outs"][str(fold)]["arms"][branch[0]][branch[1]]
                check_equal({k: computed[k] for k in ("tp", "fp", "fn", "tn")}, saved["outer_confusion"], "source confusion")
                if computed["f1"] is None and saved["outer_metrics"]["f1"] is not None:
                    na_notes.append(dict(branch=name, fold=fold, original_f1=saved["outer_metrics"]["f1"], report_f1=None))
                if computed["roc_auc"] is not None:
                    check_equal(computed["roc_auc"], saved["outer_roc_auc"], "source ROC-AUC")
    migrations, migration_rows = {}, []
    for other in ("n3", "control", "visual_only", "yn_only"):
        migrations[other], records = paired_migration(groups[other], groups["main"], official)
        for record in records:
            record["reference_branch"] = other
        migration_rows.extend(records)
    sampling_rows, sampling_summary = bootstrap(groups, official)
    gate = all_metrics["main"]["overall"]["f1"] >= .894130
    summary = dict(schema_version=1, scope="Independent local CPU statistical review; source-isolated internal validation, not official or blind",
                   candidate="main = (YN_3seed_mean + adapted_visual) / 2", main_gate_f1=.894130,
                   statistical_gate_pass=gate, production_model_ready=False,
                   conclusion="STATISTICAL_SCREENING_PASS_PENDING_PRODUCTION_AND_FULL_ASSET_REVIEW" if gate else "KEEP_N3",
                   official_members=1100, prediction_rows=5500, prediction_branches=5, independent_thresholds=25,
                   outer_label_perturbation_checks=25,
                   isolation_limit="Perturbation proves the fixed-score threshold computation excludes outer labels; training isolation is separately checked by fit/seal receipts",
                   pr_auc_definition="sklearn average_precision_score, non-interpolated average precision",
                   bootstrap=dict(ordered_resamples=3125, source_families=5, quantile_method="numpy linear",
                                  all_negative_resample="F1 and Recall NA; excluded from quantiles", summary=sampling_summary,
                                  limit="Five source families; auxiliary uncertainty evidence only, no external-generalization or significance claim"),
                   original_negative_only_f1_report_corrections=na_notes,
                   n3_comparison="Historical pooled OOF calibration differs from rev2 nested calibration",
                   metrics=all_metrics, paired_migration=migrations,
                   environment=dict(python=sys.version, platform=platform.platform(), numpy=np.__version__, sklearn=sklearn.__version__))
    for p, expected in ((Path(k), v) for k, v in input_hashes.items()):
        if sha(p) != expected:
            raise ValueError("Input changed during review")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "statistics_summary_20261007.json", summary)
    write_json(output / "independent_thresholds_20261007.json", thresholds)
    write_csv(output / "paired_migration_20261007.csv", migration_rows)
    write_csv(output / "source_bootstrap_3125_20261007.csv", sampling_rows)
    inventory = [dict(path=str(p), size_bytes=p.stat().st_size, sha256=sha(p)) for p in sorted(output.iterdir())]
    receipt = dict(schema_version=1, pass_=True, scope=summary["scope"], input_hashes=input_hashes,
                   code_sha256=sha(Path(__file__)), outputs=inventory, no_input_changes=True,
                   source_label_coverage_pass=True, score_and_threshold_recomputation_pass=True,
                   gate_pass=gate, no_training_or_gpu=True, output_attempt=str(output))
    write_json(output / "statistics_receipt_20261007.json", receipt)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--official", type=Path, default=Path("data/n3_20260820/official1100_grouped_folds.csv"))
    parser.add_argument("--n3-config", type=Path, default=Path("configs/frozen_candidates/20260830_n3_submission_baseline.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = run(args.eval_dir, args.official, args.n3_config, args.output)
    print(json.dumps(dict(statistical_gate_pass=summary["statistical_gate_pass"], main=summary["metrics"]["main"]["overall"],
                          output=str(args.output)), ensure_ascii=False))


if __name__ == "__main__":
    main()
