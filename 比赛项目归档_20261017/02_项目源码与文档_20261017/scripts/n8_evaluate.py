#!/usr/bin/env python3
"""N8 second-stage veto evaluation: anchor reproduction, rule table, formal verdict.

Protocol (frozen): docs/coordination/N8二阶段否决器任务书.md §2/§4/§8.
Local-only module (stdlib). Subcommands:
  anchors   --csv ... --frozen-calibration ... --out ...
            Reproduce every N8.0 anchor from the authoritative pooled OOF CSV.
  evaluate  --csv ... --frozen-calibration ... --verifier-jsonl ... --out-dir ...
            Recompute anchors, build the 5-config rule table (no-veto + R0-R3)
            at the T* working point, per-family table, deployment-point
            sensitivity table, and n8_formal_verdict.json.

Task-book discrepancy handled here (recorded, never hidden):
  The task book §1.3 states "全阈值扫描最大 F1 = 0.894130". The authoritative
  CSV's true sweep maximum is 0.889130 at T* = 0.03267567345 (identical to the
  frozen calibration threshold in frozen_calibration.json). 0.894130 is the
  standing promotion gate (0.889130 + 0.005) used unchanged by
  B5/N5/N6/N6F/N7. Anchors therefore check the sweep against the frozen
  calibration artifact, and gate values stay 0.894130 / 0.940000.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

R3_EVIDENCE_TYPES = {"artificial_light", "reflection", "sunset_or_sunlight", "red_object"}
DEPLOYMENT_THRESHOLD = 0.03267567345
TASKBOOK_GATE_F1 = 0.894130
TASKBOOK_GATE_RECALL = 0.940000
SEED_COLUMNS = ("seed20260721", "seed20260722", "seed20260723")
EVIDENCE_TYPES = {
    "visible_flame", "smoke_or_steam", "artificial_light", "reflection",
    "sunset_or_sunlight", "red_object", "welding_spark", "uncertain", "none",
}
LEGACY_THRESHOLD = 0.11


def load_pooled_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"file_name", "true_label", "fold", "source_family", *SEED_COLUMNS, "ensemble_score", "pred"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"pooled CSV missing columns: {sorted(missing)}")
    if len({row["file_name"] for row in rows}) != len(rows):
        raise ValueError("pooled CSV has duplicate file_name")
    return rows


def confusion(rows: list[dict], threshold: float) -> dict:
    tp = fp = fn = tn = 0
    for row in rows:
        pred = 1 if float(row["ensemble_score"]) >= threshold else 0
        label = int(row["true_label"])
        if pred == 1 and label == 1:
            tp += 1
        elif pred == 1 and label == 0:
            fp += 1
        elif pred == 0 and label == 1:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1}


def sweep_champion(rows: list[dict]) -> dict:
    """Re-derive the champion threshold under the frozen calibration chain.

    Chain (configs/n3_yolo_final_20260820.json): max pooled F1 -> max Recall ->
    widest score-free plateau -> closest to legacy 0.11. Achievable confusion
    states are exactly {score >= s_j} for each unique score s_j (ties at the
    boundary included), plus the empty state; each state's score-free plateau
    is (s_{j-1}, s_j] and the reported threshold is its midpoint.
    """
    scores = sorted({float(row["ensemble_score"]) for row in rows})
    candidates = []
    for index, upper in enumerate(scores):
        lower = scores[index - 1] if index > 0 else None
        threshold = upper if lower is None else (lower + upper) / 2.0
        metrics = confusion(rows, upper)
        width = math.inf if lower is None else upper - lower
        distance = abs(threshold - LEGACY_THRESHOLD)
        candidates.append({
            "include_from_score": upper,
            "threshold": threshold,
            "plateau_lower_exclusive": lower,
            "plateau_upper_inclusive": upper,
            "plateau_width": width,
            "distance_to_legacy": distance,
            **metrics,
        })
    best_f1 = max(item["f1"] for item in candidates)
    stage = [item for item in candidates if item["f1"] == best_f1]
    best_recall = max(item["recall"] for item in stage)
    stage = [item for item in stage if item["recall"] == best_recall]
    best_width = max(item["plateau_width"] for item in stage)
    stage = [item for item in stage if item["plateau_width"] == best_width]
    champion = min(stage, key=lambda item: item["distance_to_legacy"])
    return {
        "threshold": champion["threshold"],
        "plateau": {
            "lower_exclusive": champion["plateau_lower_exclusive"],
            "upper_inclusive": champion["plateau_upper_inclusive"],
            "width": champion["plateau_width"],
        },
        "metrics": {key: champion[key] for key in ("tp", "fp", "fn", "tn", "precision", "recall", "f1")},
        "unique_max_f1": len(stage) == 1,
        "candidate_count": len(candidates),
    }


def all_positive_metrics(rows: list[dict]) -> dict:
    return confusion(rows, -1.0)


def seed_mean_spot_check(rows: list[dict], sample_size: int = 20, seed: int = 20260830) -> dict:
    rng = random.Random(seed)
    sample = rng.sample(rows, min(sample_size, len(rows)))
    worst = 0.0
    for row in sample:
        mean = sum(float(row[column]) for column in SEED_COLUMNS) / len(SEED_COLUMNS)
        worst = max(worst, abs(mean - float(row["ensemble_score"])))
    return {"sample_size": len(sample), "seed": seed, "max_abs_diff": worst, "tolerance": 1e-9}


def pred_column_consistency(rows: list[dict], threshold: float) -> dict:
    mismatch = [
        row["file_name"]
        for row in rows
        if int(row["pred"]) != (1 if float(row["ensemble_score"]) >= threshold else 0)
    ]
    return {"threshold": threshold, "mismatches": len(mismatch), "examples": mismatch[:5]}


def label_counts(rows: list[dict]) -> dict:
    positive = sum(int(row["true_label"]) for row in rows)
    return {"positive": positive, "negative": len(rows) - positive, "total": len(rows)}


def band_composition(rows: list[dict], threshold: float) -> dict:
    band = [row for row in rows if float(row["ensemble_score"]) >= threshold]
    sub = [row for row in band if float(row["ensemble_score"]) <= 0.2]
    tp = sum(1 for row in sub if int(row["true_label"]) == 1)
    fp = sum(1 for row in sub if int(row["true_label"]) == 0)
    return {
        "band_size": len(band),
        "band_tp": sum(1 for row in band if int(row["true_label"]) == 1),
        "band_fp": sum(1 for row in band if int(row["true_label"]) == 0),
        "vetoable_sub_band": len(sub),
        "sub_band_tp": tp,
        "sub_band_fp": fp,
        "trigger_rate": len(sub) / len(rows),
    }


def run_anchors(csv_path: Path, frozen_calibration_path: Path) -> dict:
    rows = load_pooled_csv(csv_path)
    frozen = json.loads(frozen_calibration_path.read_text(encoding="utf-8"))
    sweep = sweep_champion(rows)
    counts = label_counts(rows)
    all_positive = all_positive_metrics(rows)
    spot = seed_mean_spot_check(rows)
    consistency = pred_column_consistency(rows, DEPLOYMENT_THRESHOLD)
    at_deploy = confusion(rows, DEPLOYMENT_THRESHOLD)

    frozen_threshold = float(frozen["threshold"])
    frozen_metrics = frozen["pooled_oof_metrics"]
    frozen_plateau = frozen["threshold_plateau"]

    def close(actual: float, expected: float, tol: float) -> bool:
        return abs(actual - expected) <= tol

    anchors = {
        "csv_path": str(csv_path),
        "label_counts": {
            **counts,
            "expected": {"positive": 864, "negative": 236},
            "pass": counts == {"positive": 864, "negative": 236, "total": 1100},
        },
        "all_positive_f1": {
            "value": all_positive["f1"],
            "expected_taskbook": 0.8798,
            "tolerance": 1e-3,
            "pass": close(all_positive["f1"], 0.8798, 1e-3),
        },
        "sweep_max_f1": {
            "value": sweep["metrics"]["f1"],
            "expected_taskbook_as_written": TASKBOOK_GATE_F1,
            "expected_frozen_calibration": frozen_metrics["f1"],
            "tolerance": 1e-4,
            "pass_vs_frozen_calibration": close(sweep["metrics"]["f1"], frozen_metrics["f1"], 1e-4),
            "pass_vs_taskbook_as_written": close(sweep["metrics"]["f1"], TASKBOOK_GATE_F1, 1e-4),
            "pass": close(sweep["metrics"]["f1"], frozen_metrics["f1"], 1e-4),
            "taskbook_discrepancy_note": (
                "Task book §1.3 labels 0.894130 as the sweep maximum; the authoritative CSV's "
                "true maximum is the frozen calibration value 0.889130. 0.894130 is the standing "
                "promotion gate 0.889130+0.005 (N5/N6/N6F/N7 plans). Gate values are unchanged."
            ),
        },
        "champion_threshold": {
            "value": sweep["threshold"],
            "frozen_calibration_threshold": frozen_threshold,
            "deployment_b0_threshold": DEPLOYMENT_THRESHOLD,
            "identical": sweep["threshold"] == frozen_threshold == DEPLOYMENT_THRESHOLD,
            "pass": sweep["threshold"] == frozen_threshold,
        },
        "plateau_reproduction": {
            "value": sweep["plateau"],
            "expected": frozen_plateau,
            "pass": (
                abs(sweep["plateau"]["lower_exclusive"] - frozen_plateau["lower_exclusive"]) <= 1e-12
                and abs(sweep["plateau"]["upper_inclusive"] - frozen_plateau["upper_inclusive"]) <= 1e-12
            ),
        },
        "pooled_metrics_at_threshold": {
            "value": {key: sweep["metrics"][key] for key in ("tp", "fp", "fn", "tn", "precision", "recall", "f1")},
            "expected": {key: frozen_metrics[key] for key in ("tp", "fp", "fn", "tn", "precision", "recall", "f1")},
            "pass": all(
                close(sweep["metrics"][key], frozen_metrics[key], 1e-9)
                for key in ("tp", "fp", "fn", "tn", "precision", "recall", "f1")
            ),
        },
        "deployment_point_metrics": {
            "threshold": DEPLOYMENT_THRESHOLD,
            "value": at_deploy,
            "note": "T* and the B0 deployment working point coincide on this CSV; the two working points are one.",
        },
        "seed_mean_spot_check": {**spot, "pass": spot["max_abs_diff"] <= spot["tolerance"]},
        "pred_column_consistency": {**consistency, "pass": consistency["mismatches"] == 0},
        "band_composition": band_composition(rows, sweep["threshold"]),
        "b5_cross_check": {
            "expected_trigger": 333,
            "expected_trigger_rate_20260827_report": 0.3027,
            "value": band_composition(rows, sweep["threshold"])["vetoable_sub_band"],
            "pass": band_composition(rows, sweep["threshold"])["vetoable_sub_band"] == 333,
        },
    }
    hard_pass_keys = [
        "label_counts", "all_positive_f1", "sweep_max_f1", "champion_threshold",
        "plateau_reproduction", "pooled_metrics_at_threshold", "seed_mean_spot_check",
        "pred_column_consistency", "b5_cross_check",
    ]
    anchors["all_hard_anchors_pass_vs_frozen_calibration"] = all(anchors[key]["pass"] for key in hard_pass_keys)
    anchors["taskbook_as_written_sweep_expectation"] = anchors["sweep_max_f1"]["pass_vs_taskbook_as_written"]
    return anchors


def load_verifier_jsonl(path: Path) -> dict[str, dict]:
    results: dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            name = record["file_name"]
            if name in results:
                raise ValueError(f"duplicate verifier record for {name}")
            results[name] = record
    return results


def rule_verdicts(records: dict[str, dict]) -> dict[str, dict]:
    """Per-image rule decisions for R0-R3. Returns {rule: {file_name: vetoed}}."""
    rules: dict[str, dict[str, bool]] = {"R0": {}, "R1": {}, "R2": {}, "R3": {}}
    for name, record in records.items():
        full = record.get("full_parsed")
        crop = record.get("crop_parsed")
        crop_available = bool(record.get("crop_available")) and crop is not None
        full_ok = full is not None
        r1 = full_ok and int(full["visible_flame"]) == 0 and float(full["confidence"]) >= 0.9
        rules["R0"][name] = bool(
            r1 and crop_available
            and int(crop["visible_flame"]) == 0 and float(crop["confidence"]) >= 0.9
        )
        rules["R1"][name] = r1
        rules["R2"][name] = bool(full_ok and int(full["visible_flame"]) == 0 and float(full["confidence"]) >= 0.7)
        rules["R3"][name] = bool(r1 and full_ok and full["evidence_type"] in R3_EVIDENCE_TYPES)
    return rules


def apply_rule(rows: list[dict], records: dict[str, dict], veto_flags: dict[str, bool], threshold: float) -> dict:
    tp = fp = fn = tn = 0
    fp_to_tn = tp_to_fn = vetoed = 0
    veto_scores = []
    row_by_name = {row["file_name"]: row for row in rows}
    for name, flag in veto_flags.items():
        if flag and name in row_by_name:
            vetoed += 1
            veto_scores.append(float(row_by_name[name]["ensemble_score"]))
    for row in rows:
        name = row["file_name"]
        label = int(row["true_label"])
        base_pred = 1 if float(row["ensemble_score"]) >= threshold else 0
        pred = base_pred
        if base_pred == 1 and veto_flags.get(name) is True:
            pred = 0
        if pred == 1 and label == 1:
            tp += 1
        elif pred == 1 and label == 0:
            fp += 1
        elif pred == 0 and label == 1:
            fn += 1
        else:
            tn += 1
        if base_pred == 1 and label == 0 and pred == 0:
            fp_to_tn += 1
        if base_pred == 1 and label == 1 and pred == 0:
            tp_to_fn += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    parse_fail_full = sum(1 for record in records.values() if record.get("full_parsed") is None)
    parse_fail_crop = sum(
        1 for record in records.values()
        if record.get("crop_available") and record.get("crop_parsed") is None
    )
    crop_missing = sum(1 for record in records.values() if not record.get("crop_available"))
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1,
        "fp_to_tn": fp_to_tn, "tp_to_fn": tp_to_fn,
        "veto_count": vetoed,
        "exchange_ratio": (fp_to_tn / tp_to_fn) if tp_to_fn else None,
        "parse_failures_full_route": parse_fail_full,
        "parse_failures_crop_route": parse_fail_crop,
        "crop_route_missing": crop_missing,
    }


def family_breakdown(rows: list[dict], veto_flags: dict[str, bool], threshold: float) -> list[dict]:
    table = []
    families = sorted({row["source_family"] for row in rows}, key=lambda name: (len(name), name))
    for family in families:
        member_rows = [row for row in rows if row["source_family"] == family]
        metrics = apply_rule(member_rows, {}, veto_flags, threshold)
        table.append({
            "source_family": family,
            "n": len(member_rows),
            **{key: metrics[key] for key in ("tp", "fp", "fn", "tn", "precision", "recall", "f1", "fp_to_tn", "tp_to_fn", "veto_count")},
        })
    return table


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def cmd_anchors(args: argparse.Namespace) -> int:
    anchors = run_anchors(Path(args.csv), Path(args.frozen_calibration))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(anchors, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "written": str(out),
        "all_hard_anchors_pass_vs_frozen_calibration": anchors["all_hard_anchors_pass_vs_frozen_calibration"],
        "taskbook_as_written_sweep_expectation": anchors["taskbook_as_written_sweep_expectation"],
        "champion_threshold": anchors["champion_threshold"]["value"],
        "sweep_max_f1": anchors["sweep_max_f1"]["value"],
        "vetoable_sub_band": anchors["band_composition"]["vetoable_sub_band"],
    }, ensure_ascii=False, indent=2))
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    csv_path = Path(args.csv)
    rows = load_pooled_csv(csv_path)
    anchors = run_anchors(csv_path, Path(args.frozen_calibration))
    if not anchors["all_hard_anchors_pass_vs_frozen_calibration"]:
        print("ANCHOR FAILURE - refusing to evaluate", json.dumps(anchors, ensure_ascii=False)[:2000])
        return 5
    threshold = anchors["champion_threshold"]["value"]

    records = load_verifier_jsonl(Path(args.verifier_jsonl))
    band_rows = [row for row in rows if float(row["ensemble_score"]) >= threshold]
    missing_records = [row["file_name"] for row in band_rows if row["file_name"] not in records]
    if missing_records:
        print(f"INCOMPLETE RUN: {len(missing_records)} band images without verifier records, e.g. {missing_records[:3]}")
        return 6
    extra_records = sorted(set(records) - {row["file_name"] for row in band_rows})
    if extra_records:
        print(f"NOTE: {len(extra_records)} verifier records outside the band are ignored, e.g. {extra_records[:3]}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rules = rule_verdicts({name: records[name] for name in {row["file_name"] for row in band_rows}})

    configs: dict[str, dict[str, bool]] = {"no_veto": {}}
    for name in ("R0", "R1", "R2", "R3"):
        flags = {
            row["file_name"]: (
                rules[name].get(row["file_name"], False)
                and float(row["ensemble_score"]) <= 0.2
            )
            for row in band_rows
        }
        configs[name] = flags

    table = []
    for name, flags in configs.items():
        metrics = apply_rule(rows, records, flags, threshold)
        table.append({"rule": name, **metrics})
    baseline = next(item for item in table if item["rule"] == "no_veto")
    anchor_metrics = anchors["pooled_metrics_at_threshold"]["value"]
    for key in ("tp", "fp", "fn", "tn", "precision", "recall", "f1"):
        if abs(baseline[key] - anchor_metrics[key]) > 1e-9:
            raise AssertionError(
                f"no_veto baseline {key}={baseline[key]} diverges from frozen calibration "
                f"{anchor_metrics[key]} - evaluation must pool over all {len(rows)} images"
            )
    table.sort(key=lambda item: (-item["f1"], -item["recall"], item["veto_count"]))
    champion = table[0]

    rule_fieldnames = [
        "rule", "tp", "fp", "fn", "tn", "precision", "recall", "f1",
        "fp_to_tn", "tp_to_fn", "exchange_ratio", "veto_count",
        "parse_failures_full_route", "parse_failures_crop_route", "crop_route_missing",
    ]
    write_csv(out_dir / "n8_rule_table.csv", rule_fieldnames, table)

    family_rows = []
    for name, flags in configs.items():
        for entry in family_breakdown(rows, flags, threshold):
            family_rows.append({"rule": name, **entry})
    write_csv(
        out_dir / "n8_family_breakdown.csv",
        ["rule", "source_family", "n", "tp", "fp", "fn", "tn", "precision", "recall", "f1", "fp_to_tn", "tp_to_fn", "veto_count"],
        family_rows,
    )

    deploy_sensitivity = []
    for name, flags in configs.items():
        metrics = apply_rule(rows, records, flags, DEPLOYMENT_THRESHOLD)
        deploy_sensitivity.append({"rule": name, "threshold": DEPLOYMENT_THRESHOLD, **metrics})
    write_csv(out_dir / "n8_deployment_point_sensitivity.csv", ["rule", "threshold", *rule_fieldnames[1:]], deploy_sensitivity)

    per_image = []
    veto_columns = {name: configs[name] for name in configs}
    for row in band_rows:
        name = row["file_name"]
        record = records.get(name, {})
        full = record.get("full_parsed")
        entry = {
            "file_name": name,
            "true_label": row["true_label"],
            "fold": row["fold"],
            "source_family": row["source_family"],
            "ensemble_score": row["ensemble_score"],
            "b0_pred": row["pred"],
            "full_visible_flame": None if full is None else full["visible_flame"],
            "full_confidence": None if full is None else full["confidence"],
            "full_evidence_type": None if full is None else full["evidence_type"],
            "crop_available": record.get("crop_available", False),
        }
        crop = record.get("crop_parsed")
        entry["crop_visible_flame"] = None if crop is None else crop["visible_flame"]
        entry["crop_confidence"] = None if crop is None else crop["confidence"]
        for rule_name, flags in veto_columns.items():
            entry[f"veto_{rule_name}"] = 1 if flags.get(name) else 0
        per_image.append(entry)
    write_csv(
        out_dir / "n8_per_image_verifier_join.csv",
        list(per_image[0].keys()) if per_image else ["file_name"],
        per_image,
    )

    gates = {
        "f1_minimum": {
            "threshold": TASKBOOK_GATE_F1,
            "value": champion["f1"],
            "pass": champion["f1"] >= TASKBOOK_GATE_F1,
        },
        "recall_minimum": {
            "threshold": TASKBOOK_GATE_RECALL,
            "value": champion["recall"],
            "pass": champion["recall"] >= TASKBOOK_GATE_RECALL,
        },
    }
    decision = (
        "PROMOTE_N8_TWO_STAGE_CANDIDATE"
        if gates["f1_minimum"]["pass"] and gates["recall_minimum"]["pass"]
        else "KEEP_N3"
    )

    frozen_inputs = {}
    for label, path in (
        ("pooled_oof_predictions.csv", csv_path),
        ("frozen_calibration.json", Path(args.frozen_calibration)),
        ("verifier_raw.jsonl", Path(args.verifier_jsonl)),
        ("qwen_verifier.json", Path(args.verifier_config)) if args.verifier_config else None,
    ):
        if path is None or not Path(path).is_file():
            continue
        frozen_inputs[label] = {"path": str(path), "sha256": sha256_file(Path(path))}

    verdict = {
        "experiment": "N8_two_stage_base_qwen2vl_zero_shot_veto",
        "date": args.date,
        "protocol": "docs/coordination/N8二阶段否决器任务书.md (pre-registered, frozen §2)",
        "frozen_inputs": frozen_inputs,
        "anchors": anchors,
        "thresholds": {
            "T_star": threshold,
            "deployment_b0": DEPLOYMENT_THRESHOLD,
            "note": "T* equals the B0 deployment threshold on the authoritative CSV; the two working points coincide.",
        },
        "rules": table,
        "champion_rule": champion["rule"],
        "gate_results": gates,
        "family_breakdown": family_rows,
        "deployment_point_sensitivity": deploy_sensitivity,
        "everyday_measurement": None,
        "stress_one_shot": None,
        "decision": decision,
        "promotion_requires_user_approval": True,
        "taskbook_discrepancy": anchors["sweep_max_f1"]["taskbook_discrepancy_note"],
    }
    verdict_path = out_dir / "n8_formal_verdict.json"
    verdict_path.write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "verdict": str(verdict_path),
        "champion_rule": champion["rule"],
        "champion_f1": champion["f1"],
        "champion_recall": champion["recall"],
        "fp_to_tn": champion["fp_to_tn"],
        "tp_to_fn": champion["tp_to_fn"],
        "gates": {name: gate["pass"] for name, gate in gates.items()},
        "decision": decision,
    }, ensure_ascii=False, indent=2))
    return 0


def sha256_file(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cmd_everyday(args: argparse.Namespace) -> int:
    """N8.2 everyday false-alarm measurement (report-only, decoupled from gates)."""
    input_path = Path(args.input_csv)
    with input_path.open("r", encoding="utf-8-sig", newline="") as handle:
        band_frames = list(csv.DictReader(handle))
    records = load_verifier_jsonl(Path(args.verifier_jsonl))
    missing = [row["file_name"] for row in band_frames if row["file_name"] not in records]
    if missing:
        print(f"INCOMPLETE RUN: {len(missing)} frames without verifier records, e.g. {missing[:3]}")
        return 6

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    total_frames_all = int(args.total_frames_all)
    baseline_rate = args.baseline_rate

    rows_out = []
    per_rule_vetoes = {"R1": 0, "R2": 0, "R3": 0}
    veto_evidence = {"R1": {}, "R2": {}, "R3": {}}
    parse_failures = 0
    for frame in band_frames:
        record = records[frame["file_name"]]
        full = record.get("full_parsed")
        if full is None:
            parse_failures += 1
        vf = None if full is None else int(full["visible_flame"])
        conf = None if full is None else float(full["confidence"])
        evidence = None if full is None else full["evidence_type"]
        flags = {}
        flags["R1"] = bool(vf == 0 and conf is not None and conf >= 0.9)
        flags["R2"] = bool(vf == 0 and conf is not None and conf >= 0.7)
        flags["R3"] = bool(flags["R1"] and evidence in R3_EVIDENCE_TYPES)
        for rule in per_rule_vetoes:
            if flags[rule]:
                per_rule_vetoes[rule] += 1
                veto_evidence[rule][evidence] = veto_evidence[rule].get(evidence, 0) + 1
        champion_veto = flags.get(args.champion_rule, False) if args.champion_rule in flags else False
        rows_out.append({
            "file_name": frame["file_name"],
            "source": frame["source"],
            "frame_group": frame["frame_group"],
            "ensemble_score": frame["ensemble_score"],
            "full_visible_flame": vf,
            "full_confidence": conf,
            "full_evidence_type": evidence,
            "veto_R1": int(flags["R1"]),
            "veto_R2": int(flags["R2"]),
            "veto_R3": int(flags["R3"]),
            "veto_champion": int(champion_veto),
            "new_pred_champion": 0 if champion_veto else 1,
        })
    write_csv(
        out_dir / "n8_everyday_veto.csv",
        list(rows_out[0].keys()),
        rows_out,
    )
    champion_veto_count = sum(row["veto_champion"] for row in rows_out)
    baseline_alarms = len(band_frames)
    new_alarms = baseline_alarms - champion_veto_count
    by_group = {}
    for row in rows_out:
        group = row["frame_group"]
        entry = by_group.setdefault(group, {"frames": 0, "baseline_alarms": 0, "champion_vetoes": 0})
        entry["frames"] += 1
        entry["baseline_alarms"] += 1
        entry["champion_vetoes"] += row["veto_champion"]
    summary = {
        "protocol": "N8.2 everyday false-alarm measurement (report-only)",
        "band_frames": len(band_frames),
        "total_calibration_frames": total_frames_all,
        "baseline_alarm_rate": baseline_rate,
        "champion_rule": args.champion_rule,
        "champion_vetoes": champion_veto_count,
        "new_alarms": new_alarms,
        "new_alarm_rate": new_alarms / total_frames_all,
        "alarm_rate_delta_vs_baseline": new_alarms / total_frames_all - baseline_rate,
        "per_rule_vetoes": per_rule_vetoes,
        "vetoed_evidence_type_distribution": veto_evidence,
        "parse_failures_full_route": parse_failures,
        "by_frame_group": by_group,
        "degenerate_note": (
            "Base Qwen2-VL-2B with the frozen prompt v2 outputs the same canned JSON "
            "{visible_flame:0, confidence:0, evidence_type:none} for every input, so no rule "
            "can fire (confidence 0 < 0.7/0.9 thresholds)."
        ),
    }
    (out_dir / "n8_everyday_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    anchors_parser = sub.add_parser("anchors", help="N8.0 anchor reproduction")
    anchors_parser.add_argument("--csv", required=True)
    anchors_parser.add_argument("--frozen-calibration", required=True)
    anchors_parser.add_argument("--out", required=True)
    anchors_parser.set_defaults(func=cmd_anchors)

    evaluate_parser = sub.add_parser("evaluate", help="N8.1 rule table and formal verdict")
    evaluate_parser.add_argument("--csv", required=True)
    evaluate_parser.add_argument("--frozen-calibration", required=True)
    evaluate_parser.add_argument("--verifier-jsonl", required=True)
    evaluate_parser.add_argument("--verifier-config")
    evaluate_parser.add_argument("--out-dir", required=True)
    evaluate_parser.add_argument("--date", default="2026-08-30")
    evaluate_parser.set_defaults(func=cmd_evaluate)

    everyday_parser = sub.add_parser("everyday", help="N8.2 everyday alarm measurement")
    everyday_parser.add_argument("--input-csv", required=True)
    everyday_parser.add_argument("--verifier-jsonl", required=True)
    everyday_parser.add_argument("--out-dir", required=True)
    everyday_parser.add_argument("--champion-rule", default="no_veto")
    everyday_parser.add_argument("--total-frames-all", type=int, default=723)
    everyday_parser.add_argument("--baseline-rate", type=float, default=0.4993)
    everyday_parser.set_defaults(func=cmd_everyday)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
