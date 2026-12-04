"""Plan, audit and fit the D-only multiscale experiment on CPU."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from hashlib import file_digest, sha256
import importlib.util
import json
from pathlib import Path
import tempfile
import time

import multiscale_rule as rule


HERE = Path(__file__).resolve().parent
FINAL = HERE.parent.parent
OLD_A = FINAL / "免训练优化_20261123/A_证据恢复/out"
SEALED = FINAL / "免训练优化_20261123/D_复核交付/H0_封存技术包"
INPUT_LABELS = OLD_A / "A_共享输入_D组标签_20261123.json"
OLD_H0 = OLD_A / "A_H0基础分数_1200张_20261123.json"
FORWARD = SEALED / "01-代码/visual_inference_20261118.py"
PROTOCOL = HERE / "B_D组五折与协议_20261124.json"
RESULT = HERE / "B_D组选参与折外结果_20261124.json"
FLIPS = HERE / "B_D组折外翻转_20261124.jsonl"
FROZEN_FLIPS = HERE / "B_D组冻结参数翻转_20261124.jsonl"
CONFIG = HERE / "B_入围配置冻结_20261124.json"
SEED = "CFZ-multiscale-20261124-D5"
N_FOLDS = 5
CELLS = ("tp", "fp", "fn", "tn")
H0 = (rule.T0, None)
GRID = {
    "fixed": [(t, None) for t in rule.T_GRID],
    "multiscale": [(u, g) for u in rule.T_GRID for g in rule.G_GRID],
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def bind(path):
    return {"path": str(path.resolve()), "sha256": sha(path)}


def write(path, data, *, jsonl=False):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", newline="\n",
                                     delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            if jsonl:
                for row in data:
                    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            else:
                json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
                handle.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def index(rows):
    indexed = {}
    for row in rows:
        if row["id"] in indexed:
            raise ValueError(f"Duplicate sample id {row['id']}")
        indexed[row["id"]] = row
    return indexed


def image_hash(row):
    return row.get("image_sha256", row.get("sha256"))


def labels_d(path):
    document = read_json(path)
    entries = document.get("records", document.get("images")) if isinstance(document, dict) else document
    if not isinstance(entries, list):
        raise ValueError("Expected a D label row list")
    rows = index(entries)
    expected_ids = {f"D{i:03d}" for i in range(1, 801)}
    if rows.keys() != expected_ids or any(r.get("split", "D") not in ("调参", "D") for r in rows.values()):
        raise ValueError("Provide the dedicated 800-row D label file")
    weights = Counter()
    for row in rows.values():
        fire = row["fire_label"]
        source = row["label_source"]
        ratio = row["human_sampling_weight_ratio"]
        if source == "human" and fire != "uncertain":
            if isinstance(ratio, dict):
                ratio = ratio["numerator"], ratio["denominator"]
            weight = Fraction(*ratio)
            if weight not in (Fraction(1), Fraction(577, 66)):
                raise ValueError(f"Bad D sampling weight: {row['id']}")
            if type(fire) is not int or fire not in (0, 1):
                raise ValueError(f"Bad human fire label: {row['id']}")
            weights[weight] += 1
        else:
            if ratio is not None or (source == "ai_only" and (fire != 0 or row["small_fire_label"] is not None)):
                raise ValueError(f"Unexpected AI or uncertain label: {row['id']}")
    observed = Counter((r["label_source"], r["fire_label"]) for r in rows.values())
    if observed != {("human", 1): 57, ("human", 0): 227, ("human", "uncertain"): 5, ("ai_only", 0): 511}:
        raise ValueError("D counts differ from the frozen task protocol")
    if weights != {Fraction(1): 218, Fraction(577, 66): 66} or sum(
            row["small_fire_label"] == 1 for row in rows.values()) != 27:
        raise ValueError("Wrong D sampling strata or small-fire count")
    return rows


def make_folds(labels):
    strata = defaultdict(list)
    for key, row in labels.items():
        group = (row["label_source"], row["fire_label"], row["small_fire_label"])
        strata[json.dumps(group, ensure_ascii=True)].append(key)
    members, counts = {}, {}
    start = 0
    for stratum, keys in sorted(strata.items()):
        ordered = sorted(keys, key=lambda key: (sha256(
            f"{SEED}|{key}|{image_hash(labels[key])}".encode("utf-8")).hexdigest(), key))
        fold_counts = [0] * N_FOLDS
        for step, key in enumerate(ordered):
            fold = (start + step) % N_FOLDS
            members[key] = fold
            fold_counts[fold] += 1
        counts[stratum] = fold_counts
        start = (start + len(keys)) % N_FOLDS
    return dict(sorted(members.items())), counts


def make_protocol(label_path, labels):
    members, strata = make_folds(labels)
    return {
        "scope": "D-only 5-fold internal stability; R reserved for retrospective replication",
        "seed": SEED, "folds": members, "stratum_counts_by_fold": strata,
        "fold_order": "sorted (source, fire, small) JSON; sha256(seed|id|image_sha256); round-robin across folds",
        "t0": rule.T0, "threshold_grid": list(rule.T_GRID), "gap_grid": list(rule.G_GRID),
        "geometry": "M area > S area; S center in half-open M; 5 * overlap >= 4 * S area",
        "fit_guards": "human unweighted recall loss <= 1 percentage point; no new human small-fire miss",
        "ranking": "human weighted F1, human unweighted recall, small-fire hits, lower threshold, then wider gap",
        "sources": {"labels_d": bind(label_path), "analysis": bind(Path(__file__)),
                    "candidate_rule": bind(Path(rule.__file__)), "sealed_h0_forward": bind(FORWARD)},
    }


def ensure_protocol(label_path, labels):
    expected = make_protocol(label_path, labels)
    if not PROTOCOL.exists() or read_json(PROTOCOL) != expected:
        raise ValueError(f"Missing or changed pre-cache D protocol: {PROTOCOL}")
    return expected["folds"]


def h0_view_boxes():
    spec = importlib.util.spec_from_file_location("sealed_h0_view_boxes", FORWARD)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.view_boxes


def view_receipt(path, scores):
    receipt = read_json(path)
    expected = [sha(scores), sha(FORWARD)]
    weights = SEALED / "02-权重"
    expected.extend(sha(weights / name) for name in ("models/FINAL_VISUAL/last.pt", "vision_weights/model.safetensors"))

    def strings(value):
        if isinstance(value, str):
            yield value.lower()
        elif isinstance(value, list):
            for item in value:
                yield from strings(item)
        elif isinstance(value, dict):
            for item in value.values():
                yield from strings(item)

    if not set(expected) <= set(strings(receipt)):
        raise ValueError("View receipt must bind the full score cache, sealed H0 forward and both weights")


def field(row, names):
    for key in names:
        if key in row:
            return row[key]
    raise ValueError(f"No {names} in cache row {row['id']}")


def audit_view_cache(path, baseline_path, labels):
    baseline = read_json(baseline_path)
    old = index(baseline["per_image"])
    records = index(read_jsonl(path))
    expected_ids = {f"D{i:03d}" for i in range(1, 801)} | {f"R{i:03d}" for i in range(1, 401)}
    if old.keys() != expected_ids or records.keys() != expected_ids or baseline["threshold"] != rule.T0:
        raise ValueError("Require all 1,200 distinct original-image IDs and the frozen H0 threshold")
    expected_boxes = h0_view_boxes()
    views_d = {}
    for key, ref in old.items():
        row = records[key]
        if set(row) & {"label", "fire_label", "small_fire_label", "label_source"}:
            raise ValueError(f"Shared view cache is not unlabeled: {key}")
        if (image_hash(row) != image_hash(ref) or row["width"] != ref["width"] or
                row["height"] != ref["height"] or ("path" in row and row["path"] != ref["path"])):
            raise ValueError(f"Bad image identity or oriented size: {key}")
        boxes = field(row, ("boxes", "view_boxes"))
        logits = field(row, ("logits", "view_logits"))
        if [tuple(box) for box in boxes] != expected_boxes(ref["width"], ref["height"]):
            raise ValueError(f"H0 view boxes/order differ: {key}")
        evidence = rule.summarize_views(boxes, logits)
        score = field(row, ("max_score", "score", "max_probability"))
        if (evidence.score != score or score != ref["score"] or evidence.max_logit != ref["max_logit"]
                or int(evidence.score >= rule.T0) != ref["prediction_at_t0"]):
            raise ValueError(f"H0 maximum probability, logit or label differs: {key}")
        if key in labels:
            if image_hash(labels[key]) != image_hash(row) or labels[key]["path"] != ref["path"]:
                raise ValueError(f"D label identity differs: {key}")
            views_d[key] = evidence
    return views_d


def as_weight(value):
    if isinstance(value, dict):
        value = (value["numerator"], value["denominator"])
    return Fraction(*value)


def measure(labels, predicted, baseline, keys):
    weighted = [Fraction(0) for _ in CELLS]
    human = [0] * len(CELLS)
    mixed = [0] * len(CELLS)
    ai_fire = ai_total = ai_flips = uncertain_fire = 0
    small_hits = small_total = small_lost = uncertain_size_n = uncertain_size_hits = human_lost = 0
    for key in keys:
        row = labels[key]
        pred = predicted[key]
        y = row["fire_label"]
        is_human = row["label_source"] == "human"
        if type(y) is not int:
            uncertain_fire += 1
            continue
        cell = (0 if y else 1) if pred else (2 if y else 3)
        mixed[cell] += 1
        if is_human:
            weighted[cell] += as_weight(row["human_sampling_weight_ratio"])
            human[cell] += 1
            lost = int(y == 1 and baseline[key] and not pred)
            human_lost += lost
            if row["small_fire_label"] == 1:
                small_hits += pred
                small_total += 1
                small_lost += lost
            if row["small_fire_label"] == "uncertain":
                uncertain_size_hits += pred
                uncertain_size_n += 1
        else:
            ai_total += 1
            ai_fire += pred
            ai_flips += int(baseline[key] != pred)

    def metrics(counts, n):
        tp, fp, fn, tn = counts
        f1 = Fraction(2 * tp, 2 * tp + fp + fn) if 2 * tp + fp + fn else Fraction(0)
        recall = Fraction(tp, tp + fn) if tp + fn else Fraction(0)
        values = {key: int(value) if int(value) == value else float(value) for key, value in zip(CELLS, counts)}
        values.update(n=n, f1=float(f1), recall=float(recall),
                      precision=float(Fraction(tp, tp + fp)) if tp + fp else None)
        return values, f1, recall

    wm, weighted_f1, _ = metrics(weighted, sum(human))
    wm["weighted_counts_exact"] = dict(zip(CELLS, map(str, weighted)))
    human_m, _, recall = metrics(human, sum(human))
    m, _, _ = metrics(mixed, sum(mixed))
    gates = {"recall_loss_at_most_1pp": 100 * human_lost <= human[0] + human[2],
             "no_new_small_fire_miss": small_lost == 0}
    return {
        "human_weighted": wm, "human_unweighted": human_m, "mixed": m,
        "human_small_fire": {"hits": small_hits, "n": small_total, "new_misses": small_lost},
        "human_uncertain_size": {"hits": uncertain_size_hits, "n": uncertain_size_n},
        "human_new_misses": human_lost, "uncertain_fire_excluded": uncertain_fire,
        "ai_only": {"fire": ai_fire, "n": ai_total, "flips": ai_flips}, "gates": gates,
    }, (weighted_f1, recall, small_hits)


def decisions(views, scheme, config):
    upper, gap = config
    if scheme == "multiscale":
        return {key: rule.decide(evidence, upper, gap)[0] for key, evidence in views.items()}
    return {key: int(evidence.score >= upper) for key, evidence in views.items()}


def pack_config(scheme, config):
    threshold, gap = config
    if scheme == "multiscale":
        return {"upper": threshold, "gap": gap}
    return {"threshold": threshold}


def select(labels, baseline, grid_predictions, scheme, keys):
    ranking, report = [], []
    for config, predicted in grid_predictions[scheme].items():
        summary, key = measure(labels, predicted, baseline, keys)
        report.append({"config": pack_config(scheme, config), "metrics": summary})
        if all(summary["gates"].values()):
            upper, gap = config
            ranking.append(((*key, -upper, gap or 0), config))
    return max(ranking)[1], report


def flip_rows(labels, views, baseline, outputs, settings, folds):
    for key, ref in baseline.items():
        preds = {scheme: outputs[scheme][key] for scheme in GRID}
        if any(type(pred) is not int or not 0 <= pred <= ref for pred in preds.values()):
            raise AssertionError(f"An invalid flip was produced for {key}")
        if all(pred == ref for pred in preds.values()):
            continue
        evidence = views[key]
        configs = settings[key]
        _, reason = rule.decide(evidence, *configs["multiscale"])
        source = labels[key]
        yield {"id": key, "path": source["path"], "sha256": image_hash(source), "fold": folds[key],
               "label_source": source["label_source"], "fire_label": source["fire_label"],
               "small_fire_label": source["small_fire_label"],
               "human_sampling_weight_ratio": source["human_sampling_weight_ratio"],
               "view_evidence": asdict(evidence), "support_score": evidence.support_score,
               "logit_gap": evidence.logit_gap, "multiscale_reason": reason,
               "configs": {scheme: pack_config(scheme, configs[scheme]) for scheme in GRID},
               "h0": ref, **preds}


def delta_report(measures, target):
    def effect(baseline):
        a, b = measures[target], measures[baseline]
        return {
            "human_weighted_f1": a["human_weighted"]["f1"] - b["human_weighted"]["f1"],
            "human_unweighted_f1": a["human_unweighted"]["f1"] - b["human_unweighted"]["f1"],
            "human_true_positives": a["human_unweighted"]["tp"] - b["human_unweighted"]["tp"],
            "human_false_positives": a["human_unweighted"]["fp"] - b["human_unweighted"]["fp"],
            "human_small_fire_hits": a["human_small_fire"]["hits"] - b["human_small_fire"]["hits"],
            "ai_only_predict_fire": a["ai_only"]["fire"] - b["ai_only"]["fire"],
        }
    baselines = ("h0", "fixed") if target == "multiscale" else ("h0",)
    return {baseline: effect(baseline) for baseline in baselines}


def evaluate_d(labels, views, folds):
    keys = sorted(labels)
    baseline = decisions(views, "h0", H0)
    predictions_grid = {scheme: {config: decisions(views, scheme, config) for config in configs}
                        for scheme, configs in GRID.items()}
    oof = {scheme: {} for scheme in GRID}
    settings = {}
    per_fold = []
    for fold in range(N_FOLDS):
        pool = [key for key in keys if folds[key] != fold]
        held = [key for key in keys if folds[key] == fold]
        configs, tuning, metrics = {}, {}, {}
        metrics["h0"] = measure(labels, baseline, baseline, held)[0]
        for scheme in GRID:
            config, tuning[scheme] = select(labels, baseline, predictions_grid, scheme, pool)
            configs[scheme] = config
            chosen = predictions_grid[scheme][config]
            oof[scheme].update({key: chosen[key] for key in held})
            metrics[scheme] = measure(labels, chosen, baseline, held)[0]
        settings.update({key: configs for key in held})
        per_fold.append({
            "fold": fold, "fit_n": len(pool), "held_n": len(held),
            "chosen": {scheme: pack_config(scheme, configs[scheme]) for scheme in GRID},
            "four_fold_fit_grid": tuning, "held_metrics": metrics,
        })
    overview, ranks = {}, {}
    for scheme, pred in {"h0": baseline, **oof}.items():
        overview[scheme], ranks[scheme] = measure(labels, pred, baseline, keys)
    multiscale = ranks["multiscale"]
    fixed = ranks["fixed"]
    gates = {
        **overview["multiscale"]["gates"],
        "beats_h0_weighted_f1": multiscale[0] > ranks["h0"][0],
        "avoids_lower_fixed_f1_without_small_fire_gain": multiscale[0] >= fixed[0] or multiscale[2] > fixed[2],
    }
    result = {
        "per_fold": per_fold, "oof_metrics": overview, "gates": gates,
        "oof_deltas": {scheme: delta_report(overview, scheme) for scheme in GRID},
        "decision": "ADVANCE_TO_D_RETROSPECTIVE_R" if all(gates.values()) else "STOP",
    }
    flips = list(flip_rows(labels, views, baseline, oof, settings, folds))
    if result["decision"] == "STOP":
        return result, flips, None
    chosen, grids, frozen = {}, {}, {}
    measures = {"h0": overview["h0"]}
    for scheme in GRID:
        config, grids[scheme] = select(labels, baseline, predictions_grid, scheme, keys)
        chosen[scheme] = config
        frozen[scheme] = predictions_grid[scheme][config]
        measures[scheme] = measure(labels, frozen[scheme], baseline, keys)[0]
    packed = {scheme: pack_config(scheme, config) for scheme, config in chosen.items()}
    result["full_d_fit"] = {"configs": packed, "grid": grids, "metrics": measures,
                           "deltas": {scheme: delta_report(measures, scheme) for scheme in GRID}}
    final_flips = list(flip_rows(labels, views, baseline, frozen, dict.fromkeys(keys, chosen), folds))
    return result, flips, final_flips


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("plan")
    analyze = modes.add_parser("analyze")
    analyze.add_argument("--scores", required=True, type=Path)
    analyze.add_argument("--receipt", required=True, type=Path)
    analyze.add_argument("--old-h0", type=Path, default=OLD_H0)
    for mode in modes.choices.values():
        mode.add_argument("--labels-d", type=Path, default=INPUT_LABELS)
    args = parser.parse_args()
    labels = labels_d(args.labels_d)
    if args.mode == "plan":
        protocol = make_protocol(args.labels_d, labels)
        if PROTOCOL.exists():
            if read_json(PROTOCOL) != protocol:
                raise FileExistsError("The recorded pre-cache protocol differs")
        else:
            write(PROTOCOL, protocol)
        print(json.dumps(bind(PROTOCOL), ensure_ascii=False))
        return
    started = time.perf_counter()
    folds = ensure_protocol(args.labels_d, labels)
    if RESULT.exists() or CONFIG.exists():
        raise FileExistsError("Preserve the original result and any frozen configuration")
    view_receipt(args.receipt, args.scores)
    views = audit_view_cache(args.scores, args.old_h0, labels)
    result, flips, final_flips = evaluate_d(labels, views, folds)
    inputs = {"protocol": bind(PROTOCOL), "labels_d": bind(args.labels_d), "views": bind(args.scores),
              "view_receipt": bind(args.receipt), "old_h0": bind(args.old_h0),
              "analysis": bind(Path(__file__)), "candidate_rule": bind(Path(rule.__file__))}
    write(FLIPS, flips, jsonl=True)
    result.update(inputs=inputs, audit={"h0_exact_matches": 1200, "cache_rows": 1200, "d_label_rows": 800},
                  oof_flips=bind(FLIPS), seconds=round(time.perf_counter() - started, 3))
    if final_flips is not None:
        write(FROZEN_FLIPS, final_flips, jsonl=True)
        result["full_d_fit"]["flips"] = bind(FROZEN_FLIPS)
    write(RESULT, result)
    if final_flips is not None:
        write(CONFIG, {
            "scope": "frozen on D before retrospective R evaluation", "t0": rule.T0,
            "frozen_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
            "configs": result["full_d_fit"]["configs"], "inputs": inputs,
            "d_result": bind(RESULT), "d_fit_flips": bind(FROZEN_FLIPS),
        })
    print(json.dumps({"decision": result["decision"], "comparison": str(RESULT),
                      "flips": len(flips), "seconds": result["seconds"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

