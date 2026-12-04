"""Independent local reconstruction from sealed cloud artifacts; no GPU needed."""
from __future__ import annotations

from pathlib import Path

from .common import complete_stage, new_stage, protocol_hash, read_csv, read_json, sha256, verified_stage, write_json


def verify_results(bundle, results, output):
    import numpy as np
    from .bundle import verify_bundle
    from .evaluation import comparison, load_features, record_scores
    from .metrics import choose_threshold
    from scripts.school_selection.official_json import read_submission, validate_submission
    bundle, results = Path(bundle), Path(results)
    verify_bundle(bundle)
    features, members, config = load_features(bundle, results/"features")
    evaluation = results/"evaluation"
    verified_stage(evaluation, {"protocol": protocol_hash(config), "features": sha256(results/"features/features.npy"),
                                "baseline": sha256(bundle/"baseline.csv")})
    predictions, audit = read_csv(evaluation/"outer_predictions.csv"), read_json(evaluation/"fit_audit.json")
    by_name = {r["file_name"]: i for i, r in enumerate(members)}
    if len(predictions) != len(members) or len({r["file_name"] for r in predictions}) != len(members) or {r["file_name"] for r in predictions} != set(by_name):
        raise ValueError("outer coverage must be exactly once per image")
    if len(audit) != 25 or len({(r["outer"], r["inner"]) for r in audit}) != 25:
        raise ValueError("expected 25 unique fit records")
    outer = {int(r["fold"]): [] for r in predictions}
    for row in predictions:
        outer[int(row["fold"])].append(row)
    for fold in range(5):
        train = {r["file_name"] for r in members if int(r["fold"]) != fold}
        held = set(by_name)-train
        calibration = read_json(evaluation/f"fold{fold}/calibration.json")
        if set(calibration["member_names"]) != train:
            raise ValueError("outer threshold used wrong members")
        inner = calibration["inner_predictions"]
        if len(inner) != len(train) or {r["file_name"] for r in inner} != train:
            raise ValueError("inner OOF coverage mismatch")
        for row in inner:
            if int(row["label"]) != int(members[by_name[row["file_name"]]]["label"]):
                raise ValueError("inner OOF label mismatch")
        reproduced = choose_threshold([r["label"] for r in inner], [r["score"] for r in inner], config["recall_floor"])
        if reproduced["threshold"] != calibration["threshold"]:
            raise ValueError("local inner threshold differs")
        inner_scores = {r["file_name"]: r["score"] for r in inner}
        for fit in [r for r in audit if r["outer"] == fold]:
            excluded = {fold} if fit["inner"] is None else {fold, fit["inner"]}
            expected_train = {r["file_name"] for r in members if int(r["fold"]) not in excluded}
            expected_val = held if fit["inner"] is None else {r["file_name"] for r in members if int(r["fold"]) == fit["inner"]}
            if set(fit["train_names"]) != expected_train or set(fit["validation_names"]) != expected_val:
                raise ValueError("fit member isolation failed")
            x = features[[by_name[n] for n in fit["train_names"]]].astype(np.float64)
            np.testing.assert_allclose(x.mean(axis=0), fit["head"]["mean"], rtol=0, atol=1e-12)
            variance = x.var(axis=0)
            scale = np.sqrt(variance)
            # Match sklearn's constant-feature guard.
            bound = len(x)*np.finfo(float).eps*variance+(len(x)*x.mean(axis=0)*np.finfo(float).eps)**2
            scale[variance <= bound] = 1
            np.testing.assert_allclose(scale, fit["head"]["scale"], rtol=0, atol=1e-12)
            scores = record_scores(features[[by_name[n] for n in fit["validation_names"]]], fit["head"])
            expected = ({r["file_name"]: float(r["score"]) for r in outer[fold]} if fit["inner"] is None else inner_scores)
            np.testing.assert_allclose(scores, [expected[n] for n in fit["validation_names"]], rtol=0, atol=1e-12)
        for row in outer[fold]:
            if float(row["threshold"]) != reproduced["threshold"] or int(row["pred"]) != int(float(row["score"]) >= reproduced["threshold"]):
                raise ValueError("outer decision mismatch")
    reconstructed = comparison(predictions, read_csv(bundle/"baseline.csv"), config)
    cloud = read_json(evaluation/"verdict.json")
    for key, value in reconstructed.items():
        if cloud[key] != value:
            raise ValueError("local/cloud report differs: "+key)
    y = np.asarray([int(r["true_label"]) for r in predictions])
    p = np.asarray([int(r["pred"]) for r in predictions])
    counts = {"tp": int(((y == 1)&(p == 1)).sum()), "fp": int(((y == 0)&(p == 1)).sum()),
              "fn": int(((y == 1)&(p == 0)).sum()), "tn": int(((y == 0)&(p == 0)).sum())}
    if any(counts[k] != reconstructed["candidate"][k] for k in counts):
        raise ValueError("independent confusion calculation differs")
    inference = False
    if reconstructed["metric_gates_pass"]:
        verified_stage(results/"final")
        verified_stage(results/"candidate_package")
        verified_stage(results/"final_inference")
        checks = read_json(results/"final_inference/inference_checks.json")
        labels = read_submission(results/"final_inference/submission.json")
        validate_submission(labels, list(by_name))
        inference = bool(checks["passed"] and checks["labels_identical"] and checks["model_reloaded"])
        if not inference:
            raise ValueError("cloud single/batch/reload inference check failed")
    stage = new_stage(output)
    report = {"verified": True, "images": len(predictions), "fits": len(audit), "independent_counts": counts,
              "candidate": reconstructed["candidate"], "gates": reconstructed["gates"], "inference_checks_pass": inference,
              "verdict": "FREEZE_INDEPENDENT_CANDIDATE_KEEP_N3_DEFAULT" if reconstructed["metric_gates_pass"] and inference else "KEEP_N3",
              "default_submission": "N3", "comparison_disclosure": reconstructed["comparison_disclosure"]}
    write_json(stage/"local_verification.json", report)
    complete_stage(stage, {"evaluation": sha256(evaluation/"complete.json"), "features": sha256(results/"features/complete.json")})
    return report
