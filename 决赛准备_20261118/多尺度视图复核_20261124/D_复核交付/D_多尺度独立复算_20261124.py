"""Independent check of the five-fold multiscale benchmark, with no R-label input."""
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
A = HERE.parent / "A_视图分数"
B = HERE.parent / "B_规则与指标"
PRIOR = HERE.parents[1] / "免训练优化_20261123"
SEALED = PRIOR / "D_复核交付/H0_封存技术包"
A_OUT = A / "out"
CACHE = A_OUT / "A_21视图分数_20261124.jsonl"
RECEIPT = A_OUT / "A_21视图分数回执_20261124.json"
PROTOCOL = B / "B_D组五折与协议_20261124.json"
B_RESULT = B / "B_D组选参与折外结果_20261124.json"
B_FLIPS = B / "B_D组折外翻转_20261124.jsonl"
OLD = PRIOR / "A_证据恢复/out/A_H0基础分数_1200张_20261123.json"
D_LABELS = PRIOR / "A_证据恢复/out/A_共享输入_D组标签_20261123.json"
T0 = 0.014730332884937525
THRESHOLDS = (T0, .05, .10, .25, .50, .75, .90, .97, .99)
GAPS = (1, 2)
SCHEMES = ("h0", "fixed", "multiscale")
CELLS = ("tp", "fp", "fn", "tn")


def require(condition, key):
    if not condition:
        raise ValueError(str(key))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def bind(path):
    return {"path": str(path), "sha256": sha(path)}


def verify_binding(record):
    require(sha(record["path"]) == record["sha256"], record["path"])


def audit_sources(protocol, original):
    a_sums = (A_OUT / "A_B视图分数交接_20261124.sha256.txt").read_text(encoding="utf-8").splitlines()
    require(len(a_sums) == 6, "A handoff manifest count")
    for line in a_sums:
        expected, name = line.split("  ", 1)
        require(sha(A_OUT / name) == expected, name)
    for ref in [*protocol["sources"].values(), *original["inputs"].values(), original["oof_flips"]]:
        verify_binding(ref)
    require(sha(B_RESULT) == "a67fc9069e0db87f84657a5e91fd01e0f3c68babc48ae487693b74ffa81db4e1", B_RESULT)
    require(sha(B_FLIPS) == "ef73762fa4ac80f5cfa3903f032dc121ea4f63b93cb0974a44a3b8199cdd8e92", B_FLIPS)
    b_binding = load(Path(original["inputs"]["view_receipt"]["path"]))
    for key in ("cache", "a_journal", "binding_script"):
        verify_binding(b_binding[key])
    a_receipt = load(RECEIPT)
    earlier = b_binding["a_runtime_metadata"]
    restored = json.dumps(earlier, ensure_ascii=False, indent=2) + "\n"
    old_digest = b_binding["a_runtime_receipt"]["sha256"]
    trial_hashes = {hashlib.sha256(text.encode("utf-8")).hexdigest()
                    for text in (restored, restored.replace("\n", "\r\n"))}
    require(old_digest in trial_hashes, "B's embedded snapshot does not hash to the bound original")
    require(set(a_receipt) - set(earlier) == {"extraction_run", "receipt_regeneration"}
            and all(value == a_receipt[key] for key, value in earlier.items()), "A receipt changed old fields")
    for name, checksum in (a_receipt["code"] | a_receipt["weights"]).items():
        location = A / "scripts" / name if "/" not in name else SEALED / name
        require(sha(location) == checksum, name)
    capture = a_receipt["extraction_run"]
    raw_log = Path(capture["source"])
    last_log = json.loads(raw_log.read_text(encoding="utf-8").splitlines()[-1])
    require(last_log == {key: value for key, value in capture.items() if key != "source"}, "A extraction runtime")
    require(protocol["t0"] == a_receipt["threshold"] == T0 and
            a_receipt["views_per_image"] == 21 and a_receipt["images"] == 1200, "H0 recipe")
    require(protocol["threshold_grid"] == list(THRESHOLDS) and protocol["gap_grid"] == list(GAPS), "search grid")
    require(sha(CACHE) == a_receipt["score_cache_sha256"]
            and CACHE.stat().st_size == a_receipt["score_cache_bytes"], "A cache")
    return {"A_handoff_hashes_checked": len(a_sums),
            "cache": bind(CACHE), "A_current_receipt": bind(RECEIPT),
            "A_receipt_before_runtime_append_sha256": old_digest,
            "A_receipt_append_fields": ["extraction_run", "receipt_regeneration"], "A_gpu_run": capture,
            "protocol": bind(PROTOCOL), "old_baseline": bind(OLD), "D_labels": bind(D_LABELS),
            "B_result": bind(B_RESULT), "B_flips": bind(B_FLIPS), "D_checker": bind(Path(__file__))}


def lookup(records, size):
    result = {row["id"]: row for row in records}
    require(len(records) == len(result) == size, "duplicate or missing ID")
    return result


def build_folds(labels, protocol):
    strata = defaultdict(list)
    for image_id, row in labels.items():
        tag = json.dumps([row["label_source"], row["fire_label"], row["small_fire_label"]])
        token = "|".join((protocol["seed"], image_id, row["sha256"])).encode()
        strata[tag].append((hashlib.sha256(token).digest(), image_id))
    sequence = [image_id for _, members in sorted(strata.items()) for _, image_id in sorted(members)]
    return {image_id: step % 5 for step, image_id in enumerate(sequence)}


def view_order(width, height):
    boxes = [(0, 0, width, height)]
    for fraction, steps in ((0.6, 2), (0.3, 4)):
        w, h = math.ceil(fraction * width), math.ceil(fraction * height)
        xs = [math.floor(i * (width - w) / (steps - 1) + .5) for i in range(steps)]
        ys = [math.floor(i * (height - h) / (steps - 1) + .5) for i in range(steps)]
        boxes.extend((x, y, x + w, y + h) for y in ys for x in xs)
    return boxes


def qualifies(m, s):
    sw, sh = s[2] - s[0], s[3] - s[1]
    mw, mh = m[2] - m[0], m[3] - m[1]
    cx, cy = Fraction(s[0] + s[2], 2), Fraction(s[1] + s[3], 2)
    side_x = min(m[2], s[2]) - max(m[0], s[0])
    side_y = min(m[3], s[3]) - max(m[1], s[1])
    return (mw * mh > sw * sh and m[0] <= cx < m[2] and m[1] <= cy < m[3]
            and side_x > 0 and side_y > 0 and Fraction(side_x * side_y, sw * sh) >= Fraction(4, 5))


def sigmoid(x):
    if x < 0:
        value = math.exp(x)
        return value / (1 + value)
    return 1 / (1 + math.exp(-x))


def view_evidence(boxes, logits):
    require(len(boxes) == len(logits) == 21 and all(type(x) in (int, float) and math.isfinite(x) for x in logits),
            "malformed logits or view count")
    small_to_medium = {s: [m for m in range(1, 5) if qualifies(boxes[m], boxes[s])] for s in range(5, 21)}
    peak = max(logits)
    best = logits.index(peak)
    if best >= 5:
        neighbors = small_to_medium[best]
    elif best:
        neighbors = [s for s, parents in small_to_medium.items() if best in parents]
    else:
        neighbors = []
    support = min(neighbors, key=lambda i: (-logits[i], i), default=None)
    response = {"score": sigmoid(peak), "max_logit": peak, "winner": best, "neighbor_indices": neighbors,
                "support_index": support, "support_logit": None if support is None else logits[support]}
    return response, Counter(map(len, small_to_medium.values()))


def threshold_decision(view, upper, gap=None):
    p = view["score"]
    if gap is None:
        return int(p >= upper), "fixed"
    if p < T0:
        return 0, "below_h0"
    if p >= upper:
        return 1, "high_score"
    if view["winner"] == 0:
        return 1, "full_image"
    support = view["support_logit"]
    if support is None:
        return 1, "no_adjacent_match"
    if sigmoid(support) < T0:
        return 0, "support_below_h0"
    if view["max_logit"] - support > gap:
        return 0, "gap_too_large"
    return 1, "adjacent_support"


def audit_cache(labels):
    cache = lookup(load_lines(CACHE), 1200)
    prior = load(OLD)
    old = lookup(prior["per_image"], 1200)
    require(cache.keys() == old.keys() and prior["threshold"] == T0, "baseline cohort")
    views, counts = {}, Counter()
    wins, tied = Counter(), 0
    for image_id, item in sorted(cache.items()):
        ref = old[image_id]
        require(not {"label", "label_source", "fire_label", "small_fire_label"} & item.keys(), image_id)
        require(all(ref[key] == item[key] for key in ("split", "sha256", "width", "height")), image_id)
        boxes, logits = item["boxes"], item["logits"]
        require([tuple(box) for box in boxes] == view_order(item["width"], item["height"]), image_id)
        view, histogram = view_evidence(boxes, logits)
        counts.update(histogram)
        wins["full" if not view["winner"] else "medium" if view["winner"] < 5 else "small"] += 1
        tied += logits.count(view["max_logit"]) > 1
        require(item["argmax_index"] == view["winner"] and type(item["prediction_at_t0"]) is int, image_id)
        require(all(ref[key] == item[key] for key in ("max_logit", "score", "prediction_at_t0"))
                and view["max_logit"] == item["max_logit"] and view["score"] == item["score"]
                and int(view["score"] >= T0) == item["prediction_at_t0"], image_id)
        if image_id in labels:
            label = labels[image_id]
            require(label["sha256"] == item["sha256"] and label["path"] == ref["path"] and item["split"] == "调参",
                    image_id)
            views[image_id] = view
    require(counts == {1: 19200} and len(views) == 800, "geometry or D cohort")
    return views, {"rows": len(cache), "view_logits": len(cache) * 21, "H0_exact_matches": len(cache),
                   "small_views_by_num_medium_matches": counts, "winning_scale_counts": wins,
                   "first_index_ties_checked": tied,
                   "h0_fire": sum(item["prediction_at_t0"] for item in cache.values())}


def stats(subset, predictions, base, labels, weights):
    known = [k for k in subset if type(labels[k]["fire_label"]) is int]
    humans = [k for k in known if weights[k] is not None]
    ai = set(known) - set(humans)
    small = {k for k in humans if labels[k]["small_fire_label"] == 1}
    unknown_size = {k for k in humans if labels[k]["small_fire_label"] == "uncertain"}

    def confusion(cohort, weighted=False):
        acc = Counter()
        for k in cohort:
            acc[labels[k]["fire_label"], predictions[k]] += weights[k] if weighted else 1
        tp, fp, fn, tn = (Fraction(acc[pair]) for pair in ((1, 1), (0, 1), (1, 0), (0, 0)))
        recall = tp / (tp + fn) if tp + fn else Fraction(0)
        precision = tp / (tp + fp) if tp + fp else None
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else Fraction(0)
        output = {key: float(value) for key, value in zip(CELLS, (tp, fp, fn, tn))}
        if weighted:
            output["weighted_counts_exact"] = dict(zip(CELLS, map(str, (tp, fp, fn, tn))))
        output.update(n=len(cohort), f1=float(f1), recall=float(recall),
                      precision=None if precision is None else float(precision))
        return output, f1, recall

    weighted, f1, _ = confusion(humans, True)
    unweighted, _, recall = confusion(humans)
    mixed, _, _ = confusion(known)
    candidates = set(humans)
    positives = {k for k in candidates if labels[k]["fire_label"] == 1}
    lost = {k for k in positives if base[k] and not predictions[k]}
    small_hits = sum(predictions[k] for k in small)
    result = {
        "human_weighted": weighted, "human_unweighted": unweighted, "mixed": mixed,
        "human_small_fire": {"hits": small_hits, "n": len(small), "new_misses": len(lost & small)},
        "human_uncertain_size": {"hits": sum(predictions[k] for k in unknown_size), "n": len(unknown_size)},
        "human_new_misses": len(lost), "uncertain_fire_excluded": len(subset) - len(known),
        "ai_only": {"fire": sum(predictions[k] for k in ai), "n": len(ai),
                    "flips": sum(predictions[k] != base[k] for k in ai)},
        "gates": {"recall_loss_at_most_1pp": len(lost) * 100 <= len(positives),
                  "no_new_small_fire_miss": not (lost & small)},
    }
    return result, (f1, recall, small_hits)


def pack_config(threshold, gap):
    return {"threshold": threshold} if gap is None else {"upper": threshold, "gap": gap}


def compare(labels, folds, views, previous):
    weights = {k: None if r["human_sampling_weight_ratio"] is None else Fraction(*r["human_sampling_weight_ratio"])
               for k, r in labels.items()}
    require(Counter(weights.values()) == {None: 516, Fraction(1): 218, Fraction(577, 66): 66}, "D weights")
    keys = sorted(labels)
    base = {k: int(views[k]["score"] >= T0) for k in keys}
    grid = {"fixed": [(u, None) for u in THRESHOLDS],
            "multiscale": [(u, g) for u in THRESHOLDS for g in GAPS]}
    predictions = {scheme: {config: {k: threshold_decision(views[k], *config)[0] for k in keys}
                            for config in configs} for scheme, configs in grid.items()}
    require(all(type(pred) is int and 0 <= pred <= base[k] for scheme in predictions.values()
                for column in scheme.values() for k, pred in column.items()), "label flip direction")
    evaluated, chosen_by_fold, per_fold = {scheme: {} for scheme in SCHEMES[1:]}, {}, []
    for i, prior_fold in enumerate(previous["per_fold"]):
        test_keys = [k for k in keys if folds[k] == i]
        fit_keys = [k for k in keys if folds[k] != i]
        require((i, len(fit_keys), len(test_keys)) == (prior_fold["fold"], 640, 160), i)
        held = {"h0": stats(test_keys, base, base, labels, weights)[0]}
        chosen_by_fold[i] = {}
        fit_grids = {}
        for scheme, columns in predictions.items():
            ranked = []
            table = []
            for config, column in columns.items():
                metrics, rank = stats(fit_keys, column, base, labels, weights)
                packed = pack_config(*config)
                table.append({"config": packed, "metrics": metrics})
                if all(metrics["gates"].values()):
                    ranked.append(((*rank, -config[0], config[1] or 0), config))
            require(table == prior_fold["four_fold_fit_grid"][scheme], f"{scheme} fit-grid metrics on fold {i}")
            fit_grids[scheme] = table
            winner = max(ranked)[1]
            require(pack_config(*winner) == prior_fold["chosen"][scheme], f"{i}-{scheme} selected parameters")
            chosen_by_fold[i][scheme] = winner
            evaluated[scheme].update({k: columns[winner][k] for k in test_keys})
            held[scheme] = stats(test_keys, columns[winner], base, labels, weights)[0]
        require(held == prior_fold["held_metrics"], f"fold {i} held metrics")
        per_fold.append({"fold": i, "fit_n": len(fit_keys), "held_n": len(test_keys),
                         "chosen": {scheme: pack_config(*c) for scheme, c in chosen_by_fold[i].items()},
                         "four_fold_fit_grid": fit_grids, "held_metrics": held})
    results = {scheme: stats(keys, column, base, labels, weights)
               for scheme, column in {"h0": base, **evaluated}.items()}
    metrics = {scheme: outcome[0] for scheme, outcome in results.items()}
    require(metrics == previous["oof_metrics"], "pooled OOF metrics")
    ms_rank, fixed_rank, h0_rank = (results[s][1] for s in ("multiscale", "fixed", "h0"))
    gates = {**metrics["multiscale"]["gates"], "beats_h0_weighted_f1": ms_rank[0] > h0_rank[0],
             "avoids_lower_fixed_f1_without_small_fire_gain": ms_rank[0] >= fixed_rank[0] or ms_rank[2] > fixed_rank[2]}
    require(gates == previous["gates"], "OOF gates")
    rows = []
    for k in keys:
        view = views[k]
        configs = chosen_by_fold[folds[k]]
        support = view["support_logit"]
        rows.append({**labels[k], "fold": folds[k], "view_evidence": view,
                     "support_score": None if support is None else sigmoid(support),
                     "logit_gap": None if support is None else view["max_logit"] - support,
                     "multiscale_reason": threshold_decision(view, *configs["multiscale"])[1],
                     "configs": {scheme: pack_config(*c) for scheme, c in configs.items()},
                     "h0": base[k], **{scheme: column[k] for scheme, column in evaluated.items()}})
    flips = [r for r in rows if any(r[s] != r["h0"] for s in SCHEMES[1:])]
    b_flips = load_lines(B_FLIPS)
    require(len(flips) == len(b_flips) and all(all(x[key] == y[key] for key in y)
            for x, y in zip(flips, b_flips, strict=True)), "OOF flip evidence")
    decision = "ADVANCE_TO_D_RETROSPECTIVE_R" if all(gates.values()) else "STOP"
    require(decision == previous["decision"], "candidate gate")
    return per_fold, metrics, gates, decision, rows, flips


def main():
    start = perf_counter()
    protocol, previous = load(PROTOCOL), load(B_RESULT)
    sources = audit_sources(protocol, previous)
    labels = lookup(load(D_LABELS)["records"], 800)
    require(Counter((row["label_source"], row["fire_label"]) for row in labels.values()) ==
            {("human", 1): 57, ("human", 0): 227, ("human", "uncertain"): 5, ("ai_only", 0): 511}, "D labels")
    folds = build_folds(labels, protocol)
    require(folds == protocol["folds"] and Counter(folds.values()) == dict.fromkeys(range(5), 160), "fold members")
    strata = {}
    for k, row in labels.items():
        tag = json.dumps([row["label_source"], row["fire_label"], row["small_fire_label"]])
        strata.setdefault(tag, [0] * 5)[folds[k]] += 1
    require(strata == protocol["stratum_counts_by_fold"], "fold strata")
    require(PROTOCOL.stat().st_mtime < Path(sources["A_gpu_run"]["source"]).stat().st_mtime <
            B_RESULT.stat().st_mtime, "recorded protocol, forward and result ordering")
    views, cache_audit = audit_cache(labels)
    per_fold, metrics, gates, decision, rows, flips = compare(labels, folds, views, previous)
    pairs_path = HERE / "D_五折逐图配对_20261124.jsonl"
    flips_path = HERE / "D_五折翻转_20261124.jsonl"
    write_rows(pairs_path, rows)
    write_rows(flips_path, flips)
    write_json(HERE / "D_多尺度独立复算_20261124.json", {
        "reviewed_at_bjt": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "protocol_and_input_hashes": sources, "cache_audit": cache_audit,
        "fold_sizes": Counter(folds.values()), "fold_strata": strata, "folds": folds,
        "per_fold": per_fold, "oof_metrics": metrics, "oof_gates": gates, "decision": decision,
        "r_label_rows_used": 0, "candidate_frozen_for_r": False,
        "oof_pairs": bind(pairs_path), "oof_flips": bind(flips_path),
        "seconds": round(perf_counter() - start, 3),
    })
    print(json.dumps({"decision": decision, "gates": gates, "flips": len(flips), **cache_audit}, ensure_ascii=False))


if __name__ == "__main__":
    main()
