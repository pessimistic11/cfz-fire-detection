from __future__ import annotations

import json
import random
import warnings
from pathlib import Path

from .common import check_rows, complete_stage, new_stage, protocol_hash, read_csv, read_json, sha256, verified_stage, write_csv, write_json
from .metrics import choose_threshold, summarize


def fit_head(features, labels, config):
    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    if len(set(map(int, labels))) != 2:
        raise ValueError("head training requires both classes")
    model = Pipeline([("scaler", StandardScaler()), ("classifier", LogisticRegression(**config))])
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(np.asarray(features, dtype=np.float64), labels)
    return model


def head_record(model):
    scale, classifier = model.named_steps["scaler"], model.named_steps["classifier"]
    return {"mean": scale.mean_.tolist(), "scale": scale.scale_.tolist(), "coef": classifier.coef_[0].tolist(),
            "intercept": float(classifier.intercept_[0]), "classes": classifier.classes_.tolist(), "iterations": classifier.n_iter_.tolist()}


def record_scores(features, record):
    import numpy as np
    from scipy.special import expit
    if record["classes"] != [0, 1]:
        raise ValueError("classification head class order must be [0,1]")
    features = np.asarray(features, dtype=np.float64)
    mean, scale, coefficients = (np.asarray(record[name], dtype=np.float64) for name in ["mean", "scale", "coef"])
    if features.ndim != 2 or features.shape[1] != len(coefficients) or not np.isfinite(features).all() or (scale <= 0).any():
        raise ValueError("invalid feature matrix or head")
    return expit(((features-mean)/scale) @ coefficients + record["intercept"])


def fold_indices(rows, held_out):
    train = [i for i, r in enumerate(rows) if int(r["fold"]) not in held_out]
    validation = [i for i, r in enumerate(rows) if int(r["fold"]) in held_out]
    if {rows[i]["source_family"] for i in train} & {rows[i]["source_family"] for i in validation}:
        raise ValueError("source leakage")
    return train, validation


def nested_oof(features, rows, config, output=None):
    import numpy as np
    check_rows(rows, expected=len(rows))
    features = np.asarray(features)
    if features.shape != (len(rows), config["feature_dim"]) or not np.isfinite(features).all():
        raise ValueError("feature/member matrix mismatch")
    labels = np.asarray([int(r["label"]) for r in rows])
    predictions, fit_records = [], []
    for outer in range(5):
        train, held = fold_indices(rows, {outer})
        inner_scores = {}
        for inner in range(5):
            if inner == outer:
                continue
            inner_train = [i for i in train if int(rows[i]["fold"]) != inner]
            inner_val = [i for i in train if int(rows[i]["fold"]) == inner]
            model = fit_head(features[inner_train], labels[inner_train], config["head"])
            scores = model.predict_proba(features[inner_val].astype(np.float64))[:, 1]
            inner_scores.update(zip(inner_val, map(float, scores)))
            fit_records.append({"outer": outer, "inner": inner, "train_names": [rows[i]["file_name"] for i in inner_train],
                                "validation_names": [rows[i]["file_name"] for i in inner_val], "head": head_record(model)})
        if set(inner_scores) != set(train):
            raise ValueError("inner OOF missing or duplicate members")
        calibration = choose_threshold(labels[train].tolist(), [inner_scores[i] for i in train], config["recall_floor"])
        model = fit_head(features[train], labels[train], config["head"])
        record = head_record(model)
        scores = model.predict_proba(features[held].astype(np.float64))[:, 1]
        if not np.allclose(scores, record_scores(features[held], record), rtol=0, atol=1e-12):
            raise ValueError("reloaded head scores disagree")
        fit_records.append({"outer": outer, "inner": None, "train_names": [rows[i]["file_name"] for i in train],
                            "validation_names": [rows[i]["file_name"] for i in held], "head": record})
        fold_rows = [{"file_name": rows[i]["file_name"], "true_label": int(labels[i]), "fold": outer,
                      "source_family": rows[i]["source_family"], "score": float(score), "threshold": calibration["threshold"],
                      "pred": int(score >= calibration["threshold"])} for i, score in zip(held, scores)]
        predictions.extend(fold_rows)
        if output is not None:
            folder = Path(output)/f"fold{outer}"
            folder.mkdir()
            write_json(folder/"head.json", record)
            write_json(folder/"calibration.json", {**calibration, "member_names": [rows[i]["file_name"] for i in train],
                                                   "inner_predictions": [{"file_name": rows[i]["file_name"], "label": int(labels[i]), "score": inner_scores[i]} for i in train]})
            write_csv(folder/"predictions.csv", fold_rows)
            print(f"EVALUATE outer={outer} train={len(train)} held={len(held)}", flush=True)
    if len(predictions) != len(rows) or len({r["file_name"] for r in predictions}) != len(rows):
        raise ValueError("outer coverage invalid")
    return sorted(predictions, key=lambda r: r["file_name"]), fit_records


def comparison(predictions, baseline, config, resamples=2000):
    by_name = {r["file_name"]: r for r in baseline}
    if len(by_name) != len(baseline) or set(by_name) != {r["file_name"] for r in predictions}:
        raise ValueError("baseline member mismatch")
    for r in predictions:
        b = by_name[r["file_name"]]
        if int(b["true_label"]) != int(r["true_label"]) or int(b["fold"]) != int(r["fold"]) or b["source_family"] != r["source_family"]:
            raise ValueError("baseline label/source mismatch")
    def metric(part, base=False):
        return summarize([int(r["true_label"]) for r in part], [float(by_name[r["file_name"]]["ensemble_score"] if base else r["score"]) for r in part],
                         predictions=[int(by_name[r["file_name"]]["pred"] if base else r["pred"]) for r in part])
    overall, reference = metric(predictions), metric(predictions, True)
    if len(predictions) == 1100 and (reference["tp"], reference["fp"], reference["fn"], reference["tn"]) != (818, 158, 46, 78):
        raise ValueError("N3 frozen confusion anchor failed")
    families, nonworse = [], 0
    for fold in range(5):
        part = [r for r in predictions if int(r["fold"]) == fold]
        current, old = metric(part), metric(part, True)
        applicable = bool(current["positive"] and current["negative"])
        nonworse += applicable and current["f1"] >= old["f1"]
        families.append({"fold": fold, "source_family": part[0]["source_family"], "candidate": current, "n3": old, "gate_applicable": applicable})
    transitions = {"FP_to_TN": 0, "TN_to_FP": 0, "FN_to_TP": 0, "TP_to_FN": 0}
    for r in predictions:
        y, before, after = int(r["true_label"]), int(by_name[r["file_name"]]["pred"]), int(r["pred"])
        if not y and before and not after: transitions["FP_to_TN"] += 1
        if not y and not before and after: transitions["TN_to_FP"] += 1
        if y and not before and after: transitions["FN_to_TP"] += 1
        if y and before and not after: transitions["TP_to_FN"] += 1
    rng = random.Random(20261001)
    values = []
    for _ in range(resamples):
        indices = [rng.randrange(5) for _ in range(5)]
        sampled = [r for fold in indices for r in predictions if int(r["fold"]) == fold]
        a, b = metric(sampled), metric(sampled, True)
        # The all-negative bootstrap replicate has undefined F1; omit it explicitly.
        if a["f1"] is not None and b["f1"] is not None:
            values.append(a["f1"] - b["f1"])
    values.sort()
    gates = {"f1": overall["f1"] >= config["gate_f1"], "recall": overall["recall"] >= config["recall_floor"],
             "fewer_fp": overall["fp"] < config["gate_fp_exclusive"], "families": nonworse >= config["gate_nonworse_families"]}
    sensitivity = [r for r in predictions if r["file_name"] not in config["label_disputes"]]
    return {"candidate": overall, "n3_reference": reference, "families": families, "nonworse_mixed_families": int(nonworse),
            "gates": gates, "metric_gates_pass": all(gates.values()), "transitions": transitions,
            "excluding_label_disputes": {"candidate": metric(sensitivity), "n3": metric(sensitivity, True)},
            "source_bootstrap": {"resamples": resamples, "valid": len(values), "seed": 20261001,
                                 "delta_f1_95_ci": [values[int(len(values)*.025)], values[min(len(values)-1, int(len(values)*.975))]] if values else None,
                                 "caution": "Five sources only; descriptive interval, different N3 threshold selection protocol."},
            "comparison_disclosure": "N3 uses historic pooled-OOF global threshold; candidate uses nested source calibration. Previously studied internal data, not independent test."}


def load_features(bundle, feature_dir):
    import numpy as np
    config = read_json(Path(bundle)/"protocol.json")
    members = read_json(Path(bundle)/"image_manifest.json")
    inputs = {"protocol": protocol_hash(config), "manifest": sha256(Path(bundle)/"image_manifest.json"), "model": sha256(Path(bundle)/"model/model.safetensors")}
    verified_stage(feature_dir, inputs)
    cached = read_json(Path(feature_dir)/"members.json")
    if cached != [{"file_name": r["file_name"], "sha256": r["sha256"]} for r in members]:
        raise ValueError("cached feature member order/hash mismatch")
    features = np.load(Path(feature_dir)/"features.npy", allow_pickle=False)
    if features.shape != (len(members), config["feature_dim"]) or not np.isfinite(features).all():
        raise ValueError("invalid feature cache")
    return features, members, config


def evaluate(bundle, feature_dir, output):
    from .bundle import verify_bundle
    verify_bundle(bundle)
    features, rows, config = load_features(bundle, feature_dir)
    inputs = {"protocol": protocol_hash(config), "features": sha256(Path(feature_dir)/"features.npy"), "baseline": sha256(Path(bundle)/"baseline.csv")}
    if (Path(output)/"complete.json").exists():
        verified_stage(output, inputs)
        return read_json(Path(output)/"verdict.json")
    stage = new_stage(output)
    try:
        predictions, fits = nested_oof(features, rows, config, stage)
        result = comparison(predictions, read_csv(Path(bundle)/"baseline.csv"), config)
        result.update(verdict="CANDIDATE_METRIC_PASS_PENDING_INFERENCE" if result["metric_gates_pass"] else "KEEP_N3",
                      decision_authority="N3 remains the default submission model", fit_count=len(fits), inference_checks_pass=False)
        write_csv(stage/"outer_predictions.csv", predictions)
        baseline = {r["file_name"]: r for r in read_csv(Path(bundle)/"baseline.csv")}
        migrations = []
        for row in predictions:
            old, label = int(baseline[row["file_name"]]["pred"]), row["true_label"]
            before = ("TP" if label else "FP") if old else ("FN" if label else "TN")
            after = ("TP" if label else "FP") if row["pred"] else ("FN" if label else "TN")
            migrations.append({**row, "n3_score": baseline[row["file_name"]]["ensemble_score"], "n3_pred": old,
                               "transition": before+"_to_"+after})
        write_csv(stage/"error_migration.csv", migrations)
        write_json(stage/"fit_audit.json", fits)
        write_json(stage/"verdict.json", result)
        complete_stage(stage, inputs)
        return result
    except Exception as exc:
        write_json(stage/"failed.json", {"type": type(exc).__name__, "message": str(exc)})
        raise


def fit_final(bundle, feature_dir, evaluation_dir, output):
    import numpy as np
    from .bundle import verify_bundle
    verify_bundle(bundle)
    verdict = read_json(Path(evaluation_dir)/"verdict.json")
    if not verdict["metric_gates_pass"]:
        raise ValueError("final fit forbidden: candidate failed metric gates")
    features, rows, config = load_features(bundle, feature_dir)
    verified_stage(evaluation_dir, {"protocol": protocol_hash(config), "features": sha256(Path(feature_dir)/"features.npy"),
                                    "baseline": sha256(Path(bundle)/"baseline.csv")})
    inputs = {"protocol": protocol_hash(config), "features": sha256(Path(feature_dir)/"features.npy"), "verdict": sha256(Path(evaluation_dir)/"verdict.json")}
    if (Path(output)/"complete.json").exists():
        verified_stage(output, inputs)
        return read_json(Path(output)/"head.json")
    stage = new_stage(output)
    labels = np.asarray([int(r["label"]) for r in rows])
    scores = np.empty(len(rows), dtype=np.float64)
    for fold in range(5):
        train, held = fold_indices(rows, {fold})
        model = fit_head(features[train], labels[train], config["head"])
        scores[held] = model.predict_proba(features[held].astype(np.float64))[:, 1]
        write_json(stage/f"calibration_fold{fold}.json", {"head": head_record(model), "train_names": [rows[i]["file_name"] for i in train], "held_names": [rows[i]["file_name"] for i in held]})
    calibration = choose_threshold(labels.tolist(), scores.tolist(), config["recall_floor"])
    model = fit_head(features, labels, config["head"])
    record = head_record(model)
    if not np.allclose(model.predict_proba(features.astype(np.float64))[:, 1], record_scores(features, record), rtol=0, atol=1e-12):
        raise ValueError("final head serialization mismatch")
    record.update(threshold=calibration["threshold"], feature_dim=768, protocol_hash=protocol_hash(config), model_id=config["model_id"], revision=config["revision"],
                  encoder_sha256=sha256(Path(bundle)/"model/model.safetensors"), calibration_claim="production calibration only; not a generalization metric")
    write_json(stage/"head.json", record)
    write_json(stage/"production_calibration.json", {**calibration, "predictions": [{"file_name": r["file_name"], "score": float(s)} for r, s in zip(rows, scores)], "claim": "Not a generalization score"})
    complete_stage(stage, inputs)
    return record
