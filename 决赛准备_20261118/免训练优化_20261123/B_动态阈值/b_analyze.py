"""CPU-only D group tuning and source-isolated official training analysis."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
from fractions import Fraction
import math
from pathlib import Path
import sys
import time

import b_features
from b_features import index, read_json, read_jsonl, sha256, write_json
import b_threshold
from b_threshold import CHROMA, DELTAS, T0, label, raised_threshold


HERE = Path(__file__).resolve().parent
AI = b_features.AI
PACKAGE = AI / "决赛准备_20261118/提交材料_20261118"
HISTORICAL = AI / "比赛项目归档_20261017/02_项目源码与文档_20261017"
B0_CONFUSION = (788, 55, 76, 181)
SCHEMES = ("BU", "H1")
CELLS = ("tp", "fp", "fn", "tn")


def exact_confusion(rows, predictions, truth="label", weight=None):
    n = 0
    counts = {key: Fraction(0) if weight else 0 for key in CELLS}
    for row, prediction in zip(rows, predictions, strict=True):
        expected = row[truth]
        if type(expected) is not int or expected not in (0, 1):
            continue
        key = ("tp" if prediction else "fn") if expected else ("fp" if prediction else "tn")
        n += 1
        counts[key] += row[weight] if weight else 1
    return counts, n


def exact_ratios(counts):
    tp, fp, fn, _ = (counts[key] for key in CELLS)
    return (Fraction(2 * tp, 2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            Fraction(tp, tp + fn) if tp + fn else None,
            Fraction(tp, tp + fp) if tp + fp else None)


def metrics(counts, n):
    f1, recall, precision = exact_ratios(counts)
    result = {key: int(value) if int(value) == value else float(value) for key, value in counts.items()}
    result.update(n=n, f1=None if f1 is None else float(f1), recall=None if recall is None else float(recall),
                  precision=None if precision is None else float(precision))
    if any(isinstance(value, Fraction) for value in counts.values()):
        result["weighted_counts_exact"] = {key: str(value) for key, value in counts.items()}
    return result


def predictions(rows, base, delta, scheme):
    return [label(row["score"], base, delta, row["clearly_colorful"], scheme) for row in rows]


def metric_key(value):
    return value if value is not None else Fraction(0)


def fit(rows, base, scheme, research=False):
    details = []
    for delta in DELTAS:
        predicted = predictions(rows, base, delta, scheme)
        if research:
            views, key = research_metrics(rows, predicted, base)
        else:
            counts, n = exact_confusion(rows, predicted)
            views = metrics(counts, n)
            key = exact_ratios(counts)[:2]
        record = {"delta": delta, "raised_threshold": raised_threshold(base, delta), "metrics": views}
        details.append((tuple(map(metric_key, key)) + (-delta,), record))
    return max(details, key=lambda entry: entry[0])[1]["delta"], [record for _, record in details]


def research_metrics(rows, predicted, base=T0):
    human = [(row, pred) for row, pred in zip(rows, predicted, strict=True) if row["label_source"] == "human"]
    human_rows, human_predictions = zip(*human)
    weighted, human_n = exact_confusion(human_rows, human_predictions, "fire_label", "weight")
    unweighted, _ = exact_confusion(human_rows, human_predictions, "fire_label")
    mixed, mixed_n = exact_confusion(rows, predicted, "fire_label")
    ai_predictions = [pred for row, pred in zip(rows, predicted, strict=True) if row["label_source"] == "ai_only"]
    small = [pred for row, pred in human if row["small_fire_label"] == 1]
    uncertain_size = [pred for row, pred in human if row["small_fire_label"] == "uncertain"]
    result = {
        "human_weighted": metrics(weighted, human_n),
        "human_unweighted": metrics(unweighted, human_n),
        "mixed": metrics(mixed, mixed_n),
        "ai_only_fire": sum(ai_predictions), "ai_only_n": len(ai_predictions),
        "ai_only_1_to_0_vs_h0": sum(row["label_source"] == "ai_only" and row["score"] >= base
                                     for row in rows) - sum(ai_predictions),
        "human_small_fire": {"hits": sum(small), "n": len(small)},
        "human_uncertain_size": {"predicted_fire": sum(uncertain_size), "n": len(uncertain_size)},
        "uncertain_fire_excluded": len(human) - human_n,
    }
    return result, (*exact_ratios(weighted)[:2], exact_ratios(mixed)[0])


def metric_by_source(rows, predicted):
    counts = defaultdict(list)
    for row, value in zip(rows, predicted, strict=True):
        counts[row["source_family"]].append((row, value))
    result = {}
    for source, group in sorted(counts.items()):
        members, labels = zip(*group)
        confusion, n = exact_confusion(members, labels)
        result[source] = metrics(confusion, n) if confusion["tp"] or confusion["fn"] else {
            "fp": confusion["fp"], "tn": confusion["tn"], "n": n,
        }
    return result


def compare(rows, groups, baseline, truth):
    changed = []
    summary = Counter()
    by_source = defaultdict(Counter)
    for k, row in enumerate(rows):
        original, bu, h1 = (groups[name][k] for name in (baseline, "BU", "H1"))
        colorful = row["clearly_colorful"]
        if bu > original or h1 > original or (h1 != original and not colorful):
            raise AssertionError(f"Illegal flip: {row['path']}")
        if original == bu == h1:
            continue
        expected = row[truth]
        source = row.get("label_source", row.get("source_family"))
        affected = []
        if h1 != original and expected == 0:
            affected.append("h1_false_positives_removed")
        if h1 != original and expected == 1:
            affected.append("h1_true_positives_lost")
        if expected == 1 and not colorful:
            if h1 != original:
                affected.append("h1_non_colorful_true_positives_lost")
            if bu != original:
                affected.append("bu_non_colorful_true_positives_lost")
        if h1 > bu and expected == 1:
            affected.append("h1_true_positives_recovered_vs_bu")
        if h1 < bu and expected == 1:
            affected.append("h1_true_positives_lost_vs_bu")
        summary.update(affected)
        by_source[source].update(affected)
        by_source[source].update({f"{scheme}_1_to_0": 1 for scheme, pred in (("BU", bu), ("H1", h1))
                                  if pred != original})
        changed.append({**{key: row[key] for key in (
            "id", "file_name", "path", "image_sha256", truth, "score", "fold", "source_family",
            "label_source", "small_fire_label", "human_sampling_weight_ratio", "color_fraction",
            "clearly_colorful", "base_threshold", "BU_threshold", "H1_threshold",
        ) if key in row}, baseline: original, "BU": bu, "H1": h1})
    for key in ("h1_false_positives_removed", "h1_true_positives_lost",
                "h1_non_colorful_true_positives_lost", "bu_non_colorful_true_positives_lost",
                "h1_true_positives_recovered_vs_bu", "h1_true_positives_lost_vs_bu"):
        summary.setdefault(key, 0)
    return {"summary": dict(summary), "by_source": {key: dict(value) for key, value in by_source.items()}}, changed


def any_field(row, *names):
    for name in names:
        if name in row:
            return row[name]
    raise ValueError(f"Missing field: {' or '.join(names)}")


def load_rows(path):
    if path.suffix.lower() == ".jsonl":
        return read_jsonl(path)
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))
    data = read_json(path)
    if isinstance(data, list):
        return data
    for key in ("per_image", "rows", "images", "records", "scores"):
        rows = data.get(key)
        if isinstance(rows, list):
            return rows
    raise ValueError(f"No row list in {path}")


def verify_identity(row, feature):
    if any_field(row, "image_sha256", "sha256") != feature["image_sha256"]:
        raise ValueError(f"Image SHA-256 mismatch: {feature['path']}")
    if "path" in row and str(row["path"]).replace("\\", "/") != feature["path"]:
        raise ValueError(f"Image path mismatch: {feature['path']}")


def valid_score(value):
    if isinstance(value, bool):
        raise ValueError("A binary label cannot stand in for a score")
    score = float(value)
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError(f"Invalid sigmoid score: {value}")
    return score


def research_rows(feature_path, label_path, score_path):
    features = index(read_jsonl(feature_path), "id")
    labels = index(load_rows(label_path), "id")
    scores = index(load_rows(score_path), "id")
    tuning = {key for key, row in features.items() if row["split"] == "D"}
    if len(features) != 1200 or len(tuning) != 800 or set(labels) != tuning or scores.keys() != features.keys():
        raise ValueError("Expected exactly D's 800 labels and full unlabeled scores for 1,200 images")
    for key, row in scores.items():
        if set(row) & {"label", "fire_label", "small_fire_label", "human_sampling_weight_ratio", "label_source"}:
            raise ValueError("A's shared score rows must have no truth labels")
        feature = features[key]
        verify_identity(row, feature)
        score = valid_score(any_field(row, "score", "h0_score", "image_score", "probability"))
        if "prediction_at_t0" in row and row["prediction_at_t0"] != int(score >= T0):
            raise ValueError(f"H0 cached label mismatch: {key}")
        if "max_logit" in row:
            logit = float(row["max_logit"])
            if not math.isfinite(logit):
                raise ValueError(f"Nonfinite maximum logit: {key}")
            sigmoid = 1 / (1 + math.exp(-logit)) if logit >= 0 else math.exp(logit) / (1 + math.exp(logit))
            if sigmoid != score:
                raise ValueError(f"H0 cached sigmoid mismatch: {key}")
        if any(key in row and int(row[key]) != feature[key] for key in ("width", "height")):
            raise ValueError(f"Oriented image dimensions mismatch: {feature['path']}")
    rows = []
    for key in sorted(tuning):
        feature, truth = features[key], labels[key]
        verify_identity(truth, feature)
        fire = truth["fire_label"]
        source = truth["label_source"]
        small = truth["small_fire_label"]
        ratio = truth["human_sampling_weight_ratio"]
        if (source not in ("human", "ai_only") or
                not (type(fire) is int and fire in (0, 1) or fire == "uncertain") or
                (source == "ai_only" and (fire != 0 or ratio is not None or small is not None))):
            raise ValueError(f"Invalid provenance or fire label for {key}")
        weight = None
        if source == "human":
            if fire == "uncertain":
                if ratio is not None:
                    raise ValueError(f"Unexpected weight on uncertain fire label for {key}")
            else:
                if isinstance(ratio, dict):
                    ratio = ratio["numerator"], ratio["denominator"]
                weight = Fraction(*ratio)
                if weight not in (Fraction(1), Fraction(577, 66)):
                    raise ValueError(f"Unexpected D sampling weight for {key}")
        rows.append({**feature, "fire_label": fire, "label_source": source, "small_fire_label": small,
                     "human_sampling_weight_ratio": truth["human_sampling_weight_ratio"], "weight": weight,
                     "score": valid_score(any_field(scores[key], "score", "h0_score", "image_score", "probability"))})
    expected = {("human", 1): 57, ("human", 0): 227, ("human", "uncertain"): 5, ("ai_only", 0): 511}
    if Counter((row["label_source"], row["fire_label"]) for row in rows) != expected:
        raise ValueError("D label counts differ from task book")
    if sum(row["weight"] == Fraction(577, 66) for row in rows) != 66 or sum(
            row["small_fire_label"] == 1 for row in rows) != 27:
        raise ValueError("D sampling stratum or small-fire counts differ from task book")
    return rows


def bind(path):
    return {"path": str(path.resolve()), "sha256": sha256(path)}


def provenance():
    code = PACKAGE / "01-代码"
    weights = PACKAGE / "02-权重"
    return {
        "model": "V_official", "views": 21, "autocast": "bfloat16", "t0": T0,
        "forward": bind(code / "visual_inference_20261118.py"),
        "original_entrypoint": bind(code / "predict_20261118.py"),
        "original_config": bind(weights / "pack_config.json"),
        "weights": [bind(weights / "models/FINAL_VISUAL/last.pt"),
                    bind(weights / "vision_weights/model.safetensors")],
        "vision_config": bind(weights / "vision_weights/config.json"),
        "threshold_code": bind(Path(b_threshold.__file__)),
        "feature_code": bind(Path(b_features.__file__)),
        "analysis_code": bind(Path(__file__)),
    }


def verify_research_receipt(path, score_path, identity):
    receipt = read_json(path)
    paths = set()

    def collect_values(node):
        if isinstance(node, str):
            paths.add(node.lower())
        elif isinstance(node, dict):
            for value in node.values():
                collect_values(value)
        elif isinstance(node, list):
            for value in node:
                collect_values(value)

    collect_values(receipt)
    expected = [identity["forward"]["sha256"]] + [item["sha256"] for item in identity["weights"]]
    if path.resolve() == score_path.resolve():
        if receipt.get("threshold") != T0 or receipt.get("images") != 1200:
            raise ValueError("A's self-describing H0 cache must use production t0 and score 1,200 originals")
        expected.extend(identity[key]["sha256"] for key in ("original_config", "vision_config"))
    else:
        expected.append(sha256(score_path))
    if not set(expected) <= paths:
        raise ValueError("A's receipt must bind the exact score file, original forward and both frozen weights")


def run_research(args):
    started = time.perf_counter()
    rows = research_rows(args.features, args.labels, args.scores)
    identity = provenance()
    args.receipt = args.receipt or args.scores
    verify_research_receipt(args.receipt, args.scores, identity)
    groups = {"H0": predictions(rows, T0, 0, "H0")}
    metrics_h0, key_h0 = research_metrics(rows, groups["H0"])
    fit_records = {}
    for scheme in SCHEMES:
        delta, grid = fit(rows, T0, scheme, research=True)
        raised = raised_threshold(T0, delta)
        groups[scheme] = predictions(rows, T0, delta, scheme)
        fit_records[scheme] = {"delta": delta, "raised_threshold": raised, "grid": grid}
        for row in rows:
            row[f"{scheme}_threshold"] = raised if scheme == "BU" or row["clearly_colorful"] else T0
    for row in rows:
        row["base_threshold"] = T0
    metrics_bu, _ = research_metrics(rows, groups["BU"])
    metrics_h1, key_h1 = research_metrics(rows, groups["H1"])
    compare_summary, flips = compare(rows, groups, "H0", "fire_label")
    eligible = key_h1[0] > key_h0[0]
    inputs = {key: bind(getattr(args, key)) for key in ("features", "labels", "scores", "receipt")}
    output = args.output / "B_打榜D组对照_20261123.json"
    pairs = args.output / "B_打榜D组逐图_20261123.jsonl"
    flips_path = args.output / "B_打榜D组翻转_20261123.jsonl"
    freeze_path = args.output / "B_打榜参数冻结_20261123.json"
    if freeze_path.exists():
        raise FileExistsError(f"{freeze_path} already exists; the original freeze must be preserved")
    write_json(flips_path, flips, lines=True)
    write_json(pairs, [{**{key: value for key, value in row.items() if key != "weight"},
                       **{name: group[i] for name, group in groups.items()}}
                      for i, row in enumerate(rows)], lines=True)
    write_json(output, {"scope": "D only", "eligible_on_D": eligible, "model": identity,
                        "chroma": CHROMA, "inputs": inputs, "selection": fit_records,
                        "metrics": {"H0": metrics_h0, "BU": metrics_bu, "H1": metrics_h1},
                        "h1_minus_h0_human_weighted_f1": float(key_h1[0] - key_h0[0]),
                        "flips": compare_summary, "seconds": round(time.perf_counter() - started, 3)})
    policy = {name: {key: record[key] for key in ("delta", "raised_threshold")}
              for name, record in fit_records.items()}
    write_json(freeze_path, {
        "scope": "D only", "state": "READY_FOR_ROUTE_SELECTION" if eligible else "H1_INELIGIBLE_ON_D",
        "frozen_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "model": identity, "chroma": CHROMA, "policy": policy, "inputs": inputs,
        "d_group_summary": bind(output), "d_group_pairs": bind(pairs), "d_group_flips": bind(flips_path),
    })
    print(f"{'H1 eligible' if eligible else 'H1 ineligible'} on D. {output}")


def official_roles(features, role_path, evidence_path):
    evidence = read_json(evidence_path)
    if evidence.get("status") != "SCORES_READY" or evidence.get("role_scores_sha256") != sha256(role_path):
        raise ValueError("A must attest SCORES_READY and bind the exact role file")
    data = read_json(role_path)
    roles = defaultdict(dict)
    if isinstance(data, dict) and "visual" in data:
        for name, rows in data["visual"]["adapted"].items():
            roles[name] = {key: valid_score(score) for key, score in rows.items()}
    else:
        for row in load_rows(role_path):
            outer = int(row["outer_fold"])
            held = int(row["held_fold"])
            if outer not in range(5) or held not in range(5):
                raise ValueError(f"Invalid fold: {outer}, {held}")
            name = f"outer_o{outer}" if outer == held else f"inner_o{outer}_i{held}"
            task = f"E{outer}_adapted" if outer == held else f"D{min(outer, held)}{max(outer, held)}_adapted"
            key = row["file_name"]
            feature = features[key]
            if row["model_task"] != task or held != feature["fold"] or int(row["label"]) != feature["label"]:
                raise ValueError(f"Wrong model, fold or label for {name}/{key}")
            if any_field(row, "image_sha256", "sha256") != feature["image_sha256"] or key in roles[name]:
                raise ValueError(f"Bad hash or duplicate: {name}/{key}")
            roles[name][key] = valid_score(row["score"])
    names_by_fold = defaultdict(set)
    for name, feature in features.items():
        names_by_fold[feature["fold"]].add(name)
    expected = {f"outer_o{o}": names_by_fold[o] for o in range(5)}
    expected.update({f"inner_o{o}_i{i}": names_by_fold[i] for o in range(5) for i in range(5) if i != o})
    if set(expected) != set(roles) or any(roles[name].keys() != keys for name, keys in expected.items()):
        raise ValueError("Role membership differs from the complete 5 outer and 20 directed inner roles")
    return roles


def official_metrics(rows, predicted):
    counts, n = exact_confusion(rows, predicted)
    small = [value for row, value in zip(rows, predicted, strict=True) if row["small_fire_label"] == 1]
    unknown = [value for row, value in zip(rows, predicted, strict=True)
               if row["label"] == 1 and row["small_fire_label"] is None]
    return {**metrics(counts, n), "small_fire": {"hits": sum(small), "n": len(small)},
            "unknown_size": {"hits": sum(unknown), "n": len(unknown)},
            "by_source": metric_by_source(rows, predicted)}


def run_official(args):
    started = time.perf_counter()
    features = index(read_jsonl(args.features), "file_name")
    if len(features) != 1100:
        raise ValueError("Expected features for exactly 1,100 official training images")
    roles = official_roles(features, args.roles, args.evidence)
    sys.path.insert(0, str(args.historical_root))
    from scripts.local_visual_adaptation_rev2_20261007 import evaluate

    def rows_for(role):
        return [{**features[key], "score": score} for key, score in sorted(roles[role].items())]

    # Reproduce the historical baseline before fitting any offset.
    folds = {}
    baseline_total = Counter()
    for o in range(5):
        pool = [row for i in range(5) if i != o for row in rows_for(f"inner_o{o}_i{i}")]
        held = rows_for(f"outer_o{o}")
        selected = evaluate.select_threshold([r["score"] for r in pool], [r["label"] for r in pool])
        threshold = selected["threshold"]
        baseline = predictions(held, threshold, 0, "B0")
        baseline_total.update(exact_confusion(held, baseline)[0])
        folds[o] = (pool, held, selected, baseline)
    if tuple(baseline_total[cell] for cell in CELLS) != B0_CONFUSION:
        raise ValueError(f"Historical visual_only confusion mismatch: {dict(baseline_total)}")

    per_fold, all_rows = {}, []
    totals = {"B0": [], "BU": [], "H1": []}
    for o, (pool, held, baseline_select, baseline) in folds.items():
        base = baseline_select["threshold"]
        groups = {"B0": baseline}
        fit_records = {}
        for scheme in SCHEMES:
            delta, grid = fit(pool, base, scheme)
            groups[scheme] = predictions(held, base, delta, scheme)
            raised = raised_threshold(base, delta)
            fit_records[scheme] = {"delta": delta, "raised_threshold": raised, "grid": grid}
            for row in held:
                row[f"{scheme}_threshold"] = raised if scheme == "BU" or row["clearly_colorful"] else base
        for row in held:
            row["base_threshold"] = base
        per_fold[o] = {
            "pool_n": len(pool), "outer_n": len(held), "B0_selection": baseline_select,
            "offset_selection": fit_records,
            "outer_metrics": {name: official_metrics(held, pred) for name, pred in groups.items()},
            "outer_flips": compare(held, groups, "B0", "label")[0],
        }
        all_rows.extend(held)
        for name, pred in groups.items():
            totals[name].extend(pred)
    compare_summary, flips = compare(all_rows, totals, "B0", "label")
    summaries = {name: official_metrics(all_rows, pred) for name, pred in totals.items()}
    baseline, uniform, h1 = (exact_confusion(all_rows, totals[name])[0] for name in ("B0", "BU", "H1"))
    base_f1, base_recall, _ = exact_ratios(baseline)
    uniform_f1 = exact_ratios(uniform)[0]
    h1_f1, h1_recall, _ = exact_ratios(h1)
    supported_sources = [source for source, value in summaries["H1"]["by_source"].items()
                         if value.get("f1") is not None and value["f1"] > summaries["B0"]["by_source"][source]["f1"]]
    gates = {
        "f1_gain_at_least_0_005": h1_f1 - base_f1 >= Fraction(5, 1000),
        "recall_loss_at_most_1_point": base_recall - h1_recall <= Fraction(1, 100),
        "beats_bu": h1_f1 > uniform_f1 or (h1_f1 == uniform_f1 and h1["fn"] < uniform["fn"]),
        "multiple_positive_sources": len(supported_sources) >= 2,
    }
    result = args.output / "B_官方训练侧5折_20261123.json"
    report = {"scope": "official 1100 source-isolated internal validation",
              "inputs": {name: bind(getattr(args, name)) for name in ("features", "roles", "evidence")},
              "historical_threshold_code": bind(Path(evaluate.__file__)),
              "threshold_code": bind(Path(b_threshold.__file__)), "chroma": CHROMA,
              "per_fold": per_fold, "overall": summaries, "flips": compare_summary,
              "h1_f1_delta": float(h1_f1 - base_f1), "h1_recall_delta": float(h1_recall - base_recall),
              "supporting_positive_sources": supported_sources, "gates": gates,
              "seconds": round(time.perf_counter() - started, 3)}
    write_json(result, report)
    write_json(args.output / "B_官方训练侧逐图翻转_20261123.jsonl", flips, lines=True)
    if args.selected_h1:
        if not all(gates.values()):
            raise ValueError("Official training-side H1 failed the replacement gates")
        delta, grid = fit(all_rows, T0, "H1")
        write_json(args.output / "B_官方训练侧标定配置_20261123.json", {
            "scope": "Eo pooled production parameter calibration", "model": provenance(), "chroma": CHROMA,
            "delta": delta, "raised_threshold": raised_threshold(T0, delta), "grid": grid,
            "source_isolated_comparison": bind(result),
        })
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="scope", required=True)
    research = modes.add_parser("research")
    research.add_argument("--labels", type=Path, required=True, help="A's 800 D truth labels only")
    research.add_argument("--scores", type=Path, required=True, help="A's 1,200 unlabeled H0 scores")
    research.add_argument("--receipt", type=Path, help="A's separate H0 provenance receipt, if provided")
    research.set_defaults(features=HERE / b_features.RESEARCH_FEATURES, run=run_research)
    official = modes.add_parser("official")
    official.add_argument("--roles", type=Path, required=True)
    official.add_argument("--evidence", type=Path, required=True)
    official.add_argument("--historical-root", type=Path, default=HISTORICAL)
    official.add_argument("--selected-h1", action="store_true", help="Calibrate only after team selection")
    official.set_defaults(features=HERE / b_features.TRAIN_FEATURES, run=run_official)
    for mode in (research, official):
        mode.add_argument("--features", type=Path, default=argparse.SUPPRESS)
        mode.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.run(args)


if __name__ == "__main__":
    main()

