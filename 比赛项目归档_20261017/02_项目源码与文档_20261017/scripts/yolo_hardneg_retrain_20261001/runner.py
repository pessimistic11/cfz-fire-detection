"""Stage runner for the YOLO training-side hard-negative retrain round.

Stages (each idempotent via hash-verified completion records):
  prepare   verify the frozen N3 bundle + authoritative OOF, build the local
            dataset copy and the 158 hard-negative duplicates
  smoke     one-epoch engineering smoke; never a score
  control   N3-protocol fold2 seed20260721 replica + environment equivalence
  oof       candidate 5 folds x 3 seeds training (resumable, refuses reuse of
            incomplete directories)
  evaluate  pooled calibration (reusing scripts.n3_calibrate_oof), gates,
            per-source results, error migration, verdict
  final     only on gate pass: 3 seed full-1100 trainings + candidate freeze
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import protocol as P
from .protocol import (
    ALL_NEGATIVE_FOLD,
    CONTROL,
    DISPUTED,
    FOLDS,
    FROZEN_THRESHOLD,
    GATE_F1,
    GATE_FP_STRICTLY_BELOW,
    GATE_RECALL,
    HARD_NEG_EXPECTED,
    N3_EXPECTED,
    N3_SOURCE_F1_EXPECTED,
    SEEDS,
    SOURCE_F1_CHECK_TOL,
    SOURCE_F1_EPS,
    hard_negative_names,
    load_authoritative_oof,
    load_fold_rows,
    sha256_file,
)
from .splits import split_train_val

from scripts.n3_calibrate_oof import choose_threshold, metrics as n3_metrics  # noqa: E402


def _worker_cmd(fold: int, seed: int, arm: str, *, smoke: bool = False, final: bool = False) -> list[str]:
    cmd = [sys.executable, "-m", "scripts.yolo_hardneg_retrain_20261001.worker",
           "--fold", str(fold), "--seed", str(seed), "--arm", arm]
    if smoke:
        cmd.append("--smoke")
    if final:
        cmd.append("--final")
    return cmd


def _spawn_worker(cmd: list[str]) -> None:
    result = subprocess.run(cmd, cwd=str(P.REPO))
    if result.returncode != 0:
        raise RuntimeError(f"worker failed ({result.returncode}): {' '.join(cmd)}")


def _seal(root: Path, stage: str, paths: list[Path]) -> None:
    seal_dir = root / "seals"
    seal_dir.mkdir(parents=True, exist_ok=True)
    payload = {"stage": stage, "sealed_at": time.time(),
               "files": [{"path": p.relative_to(root).as_posix(), "sha256": sha256_file(p)} for p in paths]}
    (seal_dir / f"{stage}_seal.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _seal_valid(root: Path, stage: str) -> bool:
    path = root / "seals" / f"{stage}_seal.json"
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        for record in payload["files"]:
            candidate = root / record["path"]
            if not candidate.is_file() or sha256_file(candidate) != record["sha256"]:
                return False
        return True
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return False


def _completed_run(run_dir: Path, weight_name: str, prediction_path: Path | None) -> bool:
    complete = run_dir / "train_complete.json"
    weight = run_dir / "weights" / weight_name
    if not complete.is_file() or not weight.is_file():
        return False
    try:
        payload = json.loads(complete.read_text(encoding="utf-8"))
        if payload.get("exit_code") != 0 or payload.get("weight_sha256") != sha256_file(weight):
            return False
        if prediction_path is not None:
            if not prediction_path.is_file() or payload.get("prediction_sha256") != sha256_file(prediction_path):
                return False
        return True
    except (OSError, ValueError, json.JSONDecodeError):
        return False


def _write_environment(root: Path) -> None:
    import torch
    import ultralytics

    payload = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "ultralytics": ultralytics.__version__,
        "captured_at": time.time(),
        "note": "local RTX4060 Laptop round; N3 was cloud RTX4090/torch2.13.0+cu130 (environment.json archived); "
                "comparability is handled by the pre-registered control stage, not assumed.",
    }
    (root / "environment.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _verify_and_copy_bundle(root: Path) -> None:
    manifest = json.loads((P.BUNDLE / "bundle_manifest.json").read_text(encoding="utf-8"))
    if manifest["pretrained_sha256"] != P.PRETRAINED_SHA256:
        raise ValueError("bundle manifest pretrained sha mismatch")
    dataset_members = [entry for entry in manifest["files"] if entry["path"].startswith("dataset/")]
    if len([e for e in dataset_members if "/images/" in e["path"]]) != 1100:
        raise ValueError("bundle dataset must contain exactly 1100 images")
    for entry in dataset_members:
        source = P.BUNDLE / entry["path"]
        if source.stat().st_size != entry["bytes"] or sha256_file(source) != entry["sha256"]:
            raise ValueError(f"bundle file changed: {entry['path']}")
    if sha256_file(P.PRETRAINED) != P.PRETRAINED_SHA256:
        raise ValueError("pretrained weights sha mismatch")
    for entry in dataset_members:
        target = root / entry["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(P.BUNDLE / entry["path"], target)
        if target.stat().st_size != entry["bytes"] or sha256_file(target) != entry["sha256"]:
            raise ValueError(f"copy verification failed: {entry['path']}")


def _verify_authoritative_oof() -> list[dict]:
    rows = load_authoritative_oof()
    labels = [row["true_label"] for row in rows]
    scores = [row["ensemble_score"] for row in rows]
    recomputed = n3_metrics(labels, scores, FROZEN_THRESHOLD)
    for key in ("tp", "fp", "fn", "tn"):
        if recomputed[key] != N3_EXPECTED[key]:
            raise ValueError(f"N3 frozen bookkeeping mismatch on {key}: {recomputed[key]} != {N3_EXPECTED[key]}")
    if abs(recomputed["f1"] - N3_EXPECTED["f1"]) > 5e-7:
        raise ValueError(f"N3 frozen F1 mismatch: {recomputed['f1']}")
    all_positive = n3_metrics(labels, [1.0] * len(labels), FROZEN_THRESHOLD)
    if abs(all_positive["f1"] - N3_EXPECTED["all_positive_f1"]) > 5e-7:
        raise ValueError(f"all-positive baseline mismatch: {all_positive['f1']}")
    for row in rows:
        if row["pred"] != int(row["ensemble_score"] >= FROZEN_THRESHOLD):
            raise ValueError(f"authoritative pred column inconsistent for {row['file_name']}")
    hard = hard_negative_names(rows)
    if len(hard) != HARD_NEG_EXPECTED:
        raise ValueError(f"hard-negative set must be {HARD_NEG_EXPECTED}, got {len(hard)}")
    return rows


def stage_prepare() -> None:
    root = P.RUN_ROOT
    if root.exists() and any(root.iterdir()):
        if _seal_valid(root, "prepare"):
            print("REUSE prepare (seal valid)")
            return
        raise FileExistsError(f"run root exists without valid preparation seal: {root}")
    root.mkdir(parents=True, exist_ok=True)
    _verify_and_copy_bundle(root)
    oof_rows = _verify_authoritative_oof()
    hard = hard_negative_names(oof_rows)
    hn_dir_images = root / "dataset" / "images" / "hn"
    hn_dir_labels = root / "dataset" / "labels" / "hn"
    hn_dir_images.mkdir(parents=True, exist_ok=True)
    hn_dir_labels.mkdir(parents=True, exist_ok=True)
    for name in hard:
        source_image = root / "dataset" / "images" / "all" / name
        source_label = root / "dataset" / "labels" / "all" / f"{Path(name).stem}.txt"
        copy_image = hn_dir_images / f"{Path(name).stem}{P.HN_SUFFIX}.jpg"
        copy_label = hn_dir_labels / f"{Path(name).stem}{P.HN_SUFFIX}.txt"
        shutil.copy2(source_image, copy_image)
        shutil.copy2(source_label, copy_label)
        if sha256_file(copy_image) != sha256_file(source_image) or sha256_file(copy_label) != sha256_file(source_label):
            raise ValueError(f"hard-negative copy verification failed: {name}")
    manifest = {
        "round": "yolo_hardneg_retrain_20261001",
        "plan": "docs/coordination/YOLO训练侧困难负样本加权重训计划_20261001.md",
        "bundle_manifest_sha256": sha256_file(P.BUNDLE / "bundle_manifest.json"),
        "config_sha256": sha256_file(P.BUNDLE_CONFIG),
        "pretrained_sha256": sha256_file(P.PRETRAINED),
        "folds_csv_sha256": sha256_file(P.FOLDS_CSV),
        "authoritative_oof_sha256": sha256_file(P.AUTH_OOF_CSV),
        "hard_negative_count": len(hard),
        "hard_negative_names": hard,
        "disputed_samples_kept": list(DISPUTED),
        "prepared_at": time.time(),
    }
    (root / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_environment(root)
    _seal(root, "prepare", [root / "run_manifest.json", root / "environment.json"])
    print(f"PREPARE ok: dataset copied, {len(hard)} hard-negative duplicates created")


def stage_smoke() -> None:
    root = P.RUN_ROOT
    if not _seal_valid(root, "prepare"):
        raise RuntimeError("run prepare first")
    _spawn_worker(_worker_cmd(CONTROL["fold"], CONTROL["seed"], "candidate", smoke=True))
    print("SMOKE ok (engineering only; not a score)")


def _control_equivalence(root: Path) -> dict:
    local_rows = _read_prediction_csv(root / "predictions" / f"control_fold{CONTROL['fold']}_seed{CONTROL['seed']}.csv")
    archived_path = P.N3_OOF_PREDICTIONS / f"fold{CONTROL['fold']}_seed{CONTROL['seed']}.csv"
    with archived_path.open(newline="", encoding="utf-8-sig") as handle:
        archived = {row["file_name"]: row for row in csv.DictReader(handle)}
    pairs = [(row["file_name"], float(row["max_conf"]), float(archived[row["file_name"]]["max_conf"]))
             for row in local_rows if row["file_name"] in archived]
    if len(pairs) != len(local_rows) or len(archived) != len(local_rows):
        raise ValueError("control/archived member mismatch")
    local_scores = np.array([p[1] for p in pairs])
    archived_scores = np.array([p[2] for p in pairs])
    agreement = int(np.sum((local_scores >= FROZEN_THRESHOLD) == (archived_scores >= FROZEN_THRESHOLD)))
    payload = {
        "fold": CONTROL["fold"], "seed": CONTROL["seed"], "n": len(pairs),
        "pearson": float(np.corrcoef(local_scores, archived_scores)[0, 1]),
        "spearman": _spearman(local_scores, archived_scores),
        "binary_agreement": agreement,
        "binary_agreement_rate": agreement / len(pairs),
        "threshold": FROZEN_THRESHOLD,
        "max_abs_score_diff": float(np.max(np.abs(local_scores - archived_scores))),
        "criteria": CONTROL,
    }
    passed = (
        payload["spearman"] >= CONTROL["min_spearman"]
        and payload["pearson"] >= CONTROL["min_pearson"]
        and len(pairs) - agreement <= CONTROL["max_disagreements"]
    )
    payload["pass"] = bool(passed)
    out = root / "control_equivalence.json"
    if out.exists():
        raise FileExistsError(f"refuse overwrite: {out}")
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _seal(root, "control", [out])
    return payload


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(_rankdata(a), _rankdata(b))[0, 1])


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=float)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def _read_prediction_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["true_label"] = int(row["true_label"])
        row["fold"] = int(row["fold"])
        row["max_conf"] = float(row["max_conf"])
    return rows


def stage_control() -> None:
    root = P.RUN_ROOT
    if not _seal_valid(root, "prepare"):
        raise RuntimeError("run prepare first")
    run_dir = root / "control" / f"fold{CONTROL['fold']}_seed{CONTROL['seed']}"
    prediction = root / "predictions" / f"control_fold{CONTROL['fold']}_seed{CONTROL['seed']}.csv"
    if not _completed_run(run_dir, "last.pt", prediction):
        if run_dir.exists():
            raise FileExistsError(f"incomplete control run exists: {run_dir}")
        _spawn_worker(_worker_cmd(CONTROL["fold"], CONTROL["seed"], "control"))
        if not _completed_run(run_dir, "last.pt", prediction):
            raise RuntimeError("control run did not complete")
    payload = _control_equivalence(root)
    if not payload["pass"]:
        raise RuntimeError(f"environment equivalence FAILED: {payload}")
    print("CONTROL ok:", json.dumps({k: payload[k] for k in ("pearson", "spearman", "binary_agreement", "max_abs_score_diff")}))


def stage_baseline() -> None:
    """Revision 1: full local N3-protocol control arm (5 folds x 3 seeds)."""
    root = P.RUN_ROOT
    if not _seal_valid(root, "prepare"):
        raise RuntimeError("run prepare first")
    for fold in FOLDS:
        for seed in SEEDS:
            run_dir = root / "control" / f"fold{fold}_seed{seed}"
            prediction = root / "predictions" / f"control_fold{fold}_seed{seed}.csv"
            if _completed_run(run_dir, "last.pt", prediction):
                print(f"REUSE control fold{fold}_seed{seed}")
                continue
            if run_dir.exists():
                raise FileExistsError(f"incomplete control run exists: {run_dir}")
            _spawn_worker(_worker_cmd(fold, seed, "control"))
            if not _completed_run(run_dir, "last.pt", prediction):
                raise RuntimeError(f"control run did not complete: fold{fold}_seed{seed}")
    _seal(root, "baseline", [root / "predictions" / f"control_fold{fold}_seed{seed}.csv"
                             for fold in FOLDS for seed in SEEDS] + [root / "control_equivalence.json"])
    print("BASELINE ok: 15 local control runs complete")


def stage_oof() -> None:
    root = P.RUN_ROOT
    if not _seal_valid(root, "baseline"):
        raise RuntimeError("baseline stage must complete before candidate training (revision 1)")
    for fold in FOLDS:
        for seed in SEEDS:
            run_dir = root / "candidate" / f"fold{fold}_seed{seed}"
            prediction = root / "predictions" / f"candidate_fold{fold}_seed{seed}.csv"
            if _completed_run(run_dir, "last.pt", prediction):
                print(f"REUSE fold{fold}_seed{seed}")
                continue
            if run_dir.exists():
                raise FileExistsError(f"incomplete candidate run exists: {run_dir}")
            _spawn_worker(_worker_cmd(fold, seed, "candidate"))
            if not _completed_run(run_dir, "last.pt", prediction):
                raise RuntimeError(f"candidate run did not complete: fold{fold}_seed{seed}")
    print("OOF ok: 15 runs complete")


def _per_source(rows: list[dict], threshold: float) -> dict[str, dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["source_family"]].append(row)
    result = {}
    for source, members in sorted(grouped.items()):
        labels = [row["true_label"] for row in members]
        scores = [row["ensemble_score"] for row in members]
        m = n3_metrics(labels, scores, threshold)
        if all(label == 0 for label in labels):
            m["f1"] = None
            m["recall"] = None
        result[source] = m
    return result


def stage_evaluate() -> None:
    root = P.RUN_ROOT
    if not _seal_valid(root, "baseline"):
        raise RuntimeError("baseline stage must complete before evaluation (revision 1)")
    fold_rows = {row["file_name"]: row for row in load_fold_rows()}
    seed_scores: dict[str, dict[str, float]] = defaultdict(dict)
    for fold in FOLDS:
        for seed in SEEDS:
            path = root / "predictions" / f"candidate_fold{fold}_seed{seed}.csv"
            for row in _read_prediction_csv(path):
                seed_scores[row["file_name"]][str(seed)] = row["max_conf"]
    if len(seed_scores) != 1100 or any(len(v) != len(SEEDS) for v in seed_scores.values()):
        raise ValueError("candidate predictions must cover 1100 images with exactly 3 seeds each")

    out_dir = root / "evaluation"
    if (out_dir / "verdict.json").exists():
        raise FileExistsError("refuse overwrite of evaluation verdict")
    out_dir.mkdir(parents=True, exist_ok=True)

    outer_rows = []
    for name, row in fold_rows.items():
        scores = seed_scores[name]
        ensemble = sum(scores[str(seed)] for seed in SEEDS) / len(SEEDS)
        outer_rows.append({
            "file_name": name, "true_label": row["label"], "fold": row["fold"],
            "source_family": row["source_family"],
            **{f"seed{seed}": scores[str(seed)] for seed in SEEDS},
            "ensemble_score": ensemble,
        })
    outer_path = out_dir / "outer_predictions.csv"
    with outer_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(outer_rows[0].keys()))
        writer.writeheader()
        writer.writerows(outer_rows)

    labels = [row["true_label"] for row in outer_rows]
    scores = [row["ensemble_score"] for row in outer_rows]
    chosen = choose_threshold(labels, scores)
    threshold = chosen["selected"]["threshold"]
    candidate_metrics = n3_metrics(labels, scores, threshold)

    n3_rows = load_authoritative_oof()
    n3_by_name = {row["file_name"]: row for row in n3_rows}
    n3_metrics_all = n3_metrics(labels, [n3_by_name[row["file_name"]]["ensemble_score"] for row in outer_rows], FROZEN_THRESHOLD)
    for key in ("tp", "fp", "fn", "tn"):
        if n3_metrics_all[key] != N3_EXPECTED[key]:
            raise ValueError(f"N3 baseline drift on {key}")

    candidate_sources = _per_source(outer_rows, threshold)
    n3_sources = _per_source(
        [{**row, "true_label": row["true_label"], "ensemble_score": n3_by_name[row["file_name"]]["ensemble_score"]} for row in outer_rows],
        FROZEN_THRESHOLD,
    )
    for fold, expected in N3_SOURCE_F1_EXPECTED.items():
        source_name = next(row["source_family"] for row in outer_rows if row["fold"] == fold)
        actual = n3_sources[source_name]["f1"]
        if actual is None or abs(actual - expected) > SOURCE_F1_CHECK_TOL:
            raise ValueError(f"N3 source {fold} F1 {actual} != report {expected}")

    mixed_names = sorted({row["source_family"] for row in outer_rows if row["fold"] != ALL_NEGATIVE_FOLD})

    # Local paired N3 baseline (revision 1): ensemble of the 15 control-arm runs.
    n3_local_by_name: dict[str, dict[str, float]] = defaultdict(dict)
    for fold in FOLDS:
        for seed in SEEDS:
            for row in _read_prediction_csv(root / "predictions" / f"control_fold{fold}_seed{seed}.csv"):
                n3_local_by_name[row["file_name"]][str(seed)] = row["max_conf"]
    if len(n3_local_by_name) != 1100 or any(len(v) != len(SEEDS) for v in n3_local_by_name.values()):
        raise ValueError("control arm must cover 1100 images with exactly 3 seeds each")
    n3_local_scores = [sum(n3_local_by_name[row["file_name"]][str(s)] for s in SEEDS) / len(SEEDS) for row in outer_rows]
    n3_local_metrics_all = n3_metrics(labels, n3_local_scores, FROZEN_THRESHOLD)
    n3_local_sources = _per_source(
        [{**row, "ensemble_score": n3_local_scores[i]} for i, row in enumerate(outer_rows)],
        FROZEN_THRESHOLD,
    )

    not_below_local = sum(
        1 for name in mixed_names
        if candidate_sources[name]["f1"] is not None
        and candidate_sources[name]["f1"] + SOURCE_F1_EPS >= n3_local_sources[name]["f1"]
    )
    not_below_frozen = sum(
        1 for name in mixed_names
        if candidate_sources[name]["f1"] is not None
        and candidate_sources[name]["f1"] + SOURCE_F1_EPS >= n3_sources[name]["f1"]
    )

    gates = {
        "f1": candidate_metrics["f1"] >= GATE_F1,
        "recall": candidate_metrics["recall"] >= GATE_RECALL,
        "fewer_fp": candidate_metrics["fp"] < GATE_FP_STRICTLY_BELOW,
        "families": not_below_local >= 3,
    }

    n3_pred = {row["file_name"]: row["pred"] for row in n3_rows}
    n3_local_pred = {row["file_name"]: int(n3_local_scores[i] >= FROZEN_THRESHOLD) for i, row in enumerate(outer_rows)}
    migration = defaultdict(int)
    migration_local = defaultdict(int)
    paired = []
    for i, row in enumerate(outer_rows):
        cand_pred = int(row["ensemble_score"] >= threshold)
        n3_state = _state(n3_pred[row["file_name"]], row["true_label"])
        cand_state = _state(cand_pred, row["true_label"])
        local_state = _state(n3_local_pred[row["file_name"]], row["true_label"])
        migration[f"{n3_state}_to_{cand_state}"] += 1
        migration_local[f"{local_state}_to_{cand_state}"] += 1
        paired.append({
            "file_name": row["file_name"], "true_label": row["true_label"], "fold": row["fold"],
            "source_family": row["source_family"],
            "n3_score": n3_by_name[row["file_name"]]["ensemble_score"], "n3_pred": n3_pred[row["file_name"]],
            "n3_local_score": n3_local_scores[i], "n3_local_pred": n3_local_pred[row["file_name"]],
            "candidate_score": row["ensemble_score"], "candidate_pred": cand_pred,
            "transition": f"{n3_state}_to_{cand_state}",
            "transition_vs_local": f"{local_state}_to_{cand_state}",
        })
    paired_path = root / "diagnostics" / "paired_migration.csv"
    paired_path.parent.mkdir(parents=True, exist_ok=True)
    with paired_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(paired[0].keys()))
        writer.writeheader()
        writer.writerows(paired)

    kept = [row for row in outer_rows if row["file_name"] not in DISPUTED]
    kept_labels = [row["true_label"] for row in kept]
    kept_scores = [row["ensemble_score"] for row in kept]
    kept_n3 = [n3_by_name[row["file_name"]]["ensemble_score"] for row in kept]
    kept_n3_local = [sum(n3_local_by_name[row["file_name"]][str(s)] for s in SEEDS) / len(SEEDS) for row in kept]
    sensitivity = {
        "n": len(kept),
        "excluded": list(DISPUTED),
        "candidate": {"f1": n3_metrics(kept_labels, kept_scores, threshold)["f1"],
                      "recall": n3_metrics(kept_labels, kept_scores, threshold)["recall"]},
        "n3": {"f1": n3_metrics(kept_labels, kept_n3, FROZEN_THRESHOLD)["f1"],
               "recall": n3_metrics(kept_labels, kept_n3, FROZEN_THRESHOLD)["recall"]},
        "n3_local": {"f1": n3_metrics(kept_labels, kept_n3_local, FROZEN_THRESHOLD)["f1"],
                     "recall": n3_metrics(kept_labels, kept_n3_local, FROZEN_THRESHOLD)["recall"]},
    }

    verdict = {
        "round": "yolo_hardneg_retrain_20261001",
        "decision": "PROMOTE_FINAL" if all(gates.values()) else "KEEP_N3",
        "threshold": threshold,
        "threshold_selection": chosen,
        "candidate_metrics": candidate_metrics,
        "n3_metrics": n3_metrics_all,
        "n3_local_metrics": n3_local_metrics_all,
        "gates": gates,
        "mixed_sources_not_below_n3_local": not_below_local,
        "mixed_sources_not_below_frozen_n3": not_below_frozen,
        "per_source_candidate": candidate_sources,
        "per_source_n3": n3_sources,
        "per_source_n3_local": n3_local_sources,
        "migration": dict(migration),
        "migration_local": dict(migration_local),
        "sensitivity": sensitivity,
        "calibration": "pooled OOF max-F1 with n3 tie-break chain (identical code path as N3)",
        "environment_reference": "mixed-source gate compares against the local paired control arm "
                                 "(revision 1); frozen cloud N3 is reported for reference only.",
    }
    (out_dir / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
    _seal(root, "evaluate", [outer_path, out_dir / "verdict.json", paired_path])
    print(json.dumps({"decision": verdict["decision"], "f1": candidate_metrics["f1"],
                      "recall": candidate_metrics["recall"], "fp": candidate_metrics["fp"], "gates": gates}))


def _state(pred: int, label: int) -> str:
    if pred and label:
        return "TP"
    if pred:
        return "FP"
    if label:
        return "FN"
    return "TN"


def stage_final() -> None:
    root = P.RUN_ROOT
    verdict_path = root / "evaluation" / "verdict.json"
    if not verdict_path.is_file():
        raise RuntimeError("evaluate first")
    verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
    if verdict["decision"] != "PROMOTE_FINAL":
        raise RuntimeError("final stage requires PROMOTE_FINAL")
    for seed in SEEDS:
        run_dir = root / "final" / f"final_seed{seed}"
        if _completed_run(run_dir, "last.pt", None):
            print(f"REUSE final_seed{seed}")
            continue
        if run_dir.exists():
            raise FileExistsError(f"incomplete final run exists: {run_dir}")
        _spawn_worker(_worker_cmd(0, seed, "candidate", final=True))
        if not _completed_run(run_dir, "last.pt", None):
            raise RuntimeError(f"final run did not complete: seed{seed}")
    weights = []
    for seed in SEEDS:
        weight = root / "final" / f"final_seed{seed}" / "weights" / "last.pt"
        weights.append({"seed": seed, "path": str(weight), "sha256": sha256_file(weight)})
    freeze = {
        "round": "yolo_hardneg_retrain_20261001",
        "frozen_threshold": verdict["threshold"],
        "score_rule": "image score = max fire box confidence; ensemble = arithmetic mean of the three seeds",
        "pred_rule": "label = 1 iff ensemble_score >= frozen_threshold",
        "weights": weights,
        "n3_default_entry_unchanged": True,
        "note": "production calibration / training-set self-evaluation is not a generalization claim; "
                "official test inference must use the pre-frozen entry only.",
        "frozen_at": time.time(),
    }
    path = root / "final" / "candidate_freeze.json"
    if path.exists():
        raise FileExistsError(f"refuse overwrite: {path}")
    path.write_text(json.dumps(freeze, ensure_ascii=False, indent=2), encoding="utf-8")
    _seal(root, "final", [path] + [Path(w["path"]) for w in weights])
    print("FINAL ok: candidate frozen; N3 default entry unchanged")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True,
                        choices=("prepare", "smoke", "control", "baseline", "oof", "evaluate", "final"))
    args = parser.parse_args(argv)
    {"prepare": stage_prepare, "smoke": stage_smoke, "control": stage_control,
     "baseline": stage_baseline, "oof": stage_oof, "evaluate": stage_evaluate,
     "final": stage_final}[args.stage]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
