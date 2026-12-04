"""P1 anchor stage: original full-F reference vs new YN-only path on A31 + B17 (GPU).

Reference runs use the documented command
``python -m scripts.f1_candidate_delivery_20261007.predict --pack ... --images <list> --out ... --device cuda --batch 16``
with a pack-only PYTHONPATH (no repository root), so imports provably come from the pack.
New-path runs call the original ``score_images`` once per seed through the same isolation.

Gates are fixed before any forward: per-seed / yn_mean / visual / F-score max abs diff
<= 1e-6, F-label differences = 0, expected batch groups reproduced, decoded-pixel
fingerprints from the original PIL helper.
"""
from __future__ import annotations

import csv
import re
import subprocess
from pathlib import Path

from . import pack_io
from .common import (
    A31_BATCH_GROUPS,
    ANCHOR_TOLERANCE,
    B17_BATCH_GROUPS,
    EXPECTED_SHARDS,
    InputError,
    MODULE_DIR,
    NUMERIC_PATH_FILES,
    PACK_CODE_DIR,
    PACK_DIR,
    PRIOR_ANCHOR_PINS,
    PRIOR_ANCHOR_RUN_ROOT,
    PYTHON_EXE,
    SCOPE,
    SEEDS,
    StateError,
    THRESHOLD_DECIMAL,
    YN_MODELS,
    copy_bytes,
    ensure_dir,
    object_sha,
    read_json,
    run_logged,
    sha256_file,
    utc_now,
    write_json,
    write_stage_state,
)

BATCH_LINE = re.compile(r"\[detector-batch\] returned=(\d+) configured=(\d+)")

# GPU-idle gate (Windows/WDDM semantics): the desktop compositor and graphics apps keep a
# persistent baseline (about 2.0-2.6 GiB on this host, all showing [N/A] memory), so neither
# "process list non-empty" nor a 2 GiB cap is meaningful. A real occupier is a process that
# reports actual GPU memory, or total usage far above the documented baseline.
_MATERIAL_MEMORY_MIB = 256
_TOTAL_USED_MIB_CAP = 4096


def evaluate_anchor(*, per_seed_diffs: dict[str, float], mean_worst: float, visual_worst: float,
                    fused_worst: float, label_diffs: int) -> dict:
    """The fixed anchor gate (pure function: used by the stage and by the CPU battery)."""
    gates = {
        "per_seed_within_tolerance": bool(per_seed_diffs) and all(
            value <= ANCHOR_TOLERANCE for value in per_seed_diffs.values()),
        "yn_mean_within_tolerance": mean_worst <= ANCHOR_TOLERANCE,
        "visual_reuse_within_tolerance": visual_worst <= ANCHOR_TOLERANCE,
        "fused_within_tolerance": fused_worst <= ANCHOR_TOLERANCE,
        "labels_differences_zero": label_diffs == 0,
    }
    return {"pass": all(gates.values()), "gates": gates, "tolerance": ANCHOR_TOLERANCE}


def _parse_mib(text: str) -> int | None:
    cleaned = text.strip().strip("[]").replace("MiB", "").strip()
    if not cleaned or "N/A" in cleaned.upper() or "PERMISSION" in cleaned.upper():
        return None
    try:
        return int(cleaned)
    except ValueError:
        return None


def classify_gpu_apps(lines: list[str]) -> dict:
    """Pure classifier for ``nvidia-smi --query-compute-apps`` output (battery-covered)."""
    entries: list[dict] = []
    material: list[dict] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        parts = line.split(",", 2)
        if len(parts) != 3:
            material.append({"raw": line, "reason": "unparseable nvidia-smi line"})
            continue
        pid, name, memory = (part.strip() for part in parts)
        value = _parse_mib(memory)
        entry = {"pid": pid, "name": name, "used_memory": memory, "parsed_mib": value}
        entries.append(entry)
        if value is not None and value >= _MATERIAL_MEMORY_MIB:
            material.append({**entry, "reason": f"reports {value} MiB (>= {_MATERIAL_MEMORY_MIB}) in a compute app"})
    return {"entries": entries, "material": material}


def _gpu_preflight(run_root: Path, *, enforce_idle: bool = True) -> dict:
    try:
        full = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30)
    except Exception as exc:  # noqa: BLE001
        raise StateError(f"nvidia-smi failed: {exc}") from exc
    if full.returncode != 0:
        raise StateError(f"nvidia-smi exit={full.returncode}: {full.stderr.strip()[:200]}")
    try:
        gpu_query = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout.strip()
        apps_query = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        raise StateError(f"nvidia-smi query failed: {exc}") from exc
    fields = [field.strip() for field in gpu_query.splitlines()[0].split(",")]
    gpu_name, memory_total, memory_used, utilization = fields[0], fields[1], fields[2], fields[3]
    used_mib = int(memory_used.split()[0])
    apps = classify_gpu_apps(apps_query.splitlines())
    idle = not apps["material"] and used_mib < _TOTAL_USED_MIB_CAP
    evidence = {
        "schema_version": 1,
        "nvidia_smi_full": full.stdout.strip(),
        "gpu_query": gpu_query,
        "compute_apps_query": apps_query,
        "gpu": {"name": gpu_name, "memory_total": memory_total,
                "memory_used": memory_used, "utilization": utilization},
        "used_mib": used_mib,
        "apps": apps["entries"],
        "material_apps": apps["material"],
        "thresholds": {"material_memory_mib": _MATERIAL_MEMORY_MIB, "total_used_mib_cap": _TOTAL_USED_MIB_CAP},
        "baseline_note": (
            "Windows/WDDM desktop compositing keeps a persistent graphics baseline (about 2.0-2.6 GiB on "
            "this host) whose processes show [N/A] memory and are not occupiers; a real compute occupier "
            "reports actual memory. The gate refuses when any compute app reports >= 256 MiB or total "
            "usage >= 4096 MiB."),
        "verdict": "IDLE_OK" if idle else "OCCUPIED",
        "idle_enforced": enforce_idle,
    }
    write_json(run_root / "engineering" / "gpu_preflight_20261016.json", evidence, refuse_existing=True)
    if not idle and enforce_idle:
        raise StateError(
            f"GPU is not idle: used={used_mib} MiB material={apps['material']}; anchor refuses to run")
    return evidence


def _read_scores_csv(path: Path) -> dict[str, float]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header != ["file_name", "score"]:
            raise InputError(f"unexpected scores csv header at {path}: {header}")
        return {row[0]: float(row[1]) for row in reader}


def _read_reference_detailed(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        expected = ["file_name", "visual_score", "yn_score", "candidate_score", "threshold", "prediction"]
        if list(reader.fieldnames or []) != expected:
            raise InputError(f"reference detailed_scores columns drift: {reader.fieldnames}")
        return {row["file_name"]: row for row in reader}


def _batch_groups_from_logs(log_paths: list[Path]) -> list[dict]:
    groups = []
    for path in log_paths:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for match in BATCH_LINE.finditer(text):
            groups.append({"log": str(path), "returned": int(match.group(1)),
                           "configured": int(match.group(2))})
    return groups


def _max_abs_diff(left: dict[str, float], right: dict[str, float]) -> tuple[float, list[str]]:
    if set(left) != set(right):
        raise InputError("comparison member sets differ")
    worst, worst_names = 0.0, []
    for name in left:
        diff = abs(left[name] - right[name])
        if diff > worst:
            worst, worst_names = diff, [name]
        elif diff == worst and len(worst_names) < 5:
            worst_names.append(name)
    return worst, worst_names


def _run_set(run_root: Path, set_doc: dict, device: int, *, a31_visual: dict[str, float] | None) -> dict:
    tag = set_doc["set"].lower()
    names = list(set_doc["names"])
    paths = list(set_doc["paths"])
    engineering = ensure_dir(run_root / "engineering")

    # ---- original full-F reference (visual + 3 YN through the original entry)
    ref_out = engineering / f"{tag}_reference_20261016"
    if ref_out.exists():
        raise StateError(f"reference output already exists: {ref_out}")
    images_json = engineering / f"{tag}_images_list_20261016.json"
    if not images_json.exists():
        write_json(images_json, paths, refuse_existing=True)
    ref_run = run_logged(
        [str(PYTHON_EXE), "-m", "scripts.f1_candidate_delivery_20261007.predict",
         "--pack", str(PACK_DIR), "--images", str(images_json), "--out", str(ref_out),
         "--device", "cuda", "--batch", "16"],
        cwd=Path(run_root) / "logs",
        log_path=Path(run_root) / "logs" / f"{tag}_reference.log",
        pythonpath=str(PACK_CODE_DIR),
    )
    if ref_run["exit_code"] != 0:
        raise StateError(f"{tag} reference run failed: log={ref_run['log']}")
    ref_receipt = read_json(ref_out / "run_receipt.json")
    if ref_receipt.get("pass") is not True or int(ref_receipt.get("n_images", 0)) != len(names):
        raise StateError(f"{tag} reference receipt invalid")
    if str(ref_receipt.get("device")) != "cuda":
        raise StateError(f"{tag} reference did not run the visual entry on cuda")
    ref_detailed = _read_reference_detailed(ref_out / "detailed_scores.csv")
    if list(ref_detailed) != names:
        raise StateError(f"{tag} reference detailed rows order mismatch")

    # ---- new YN-only path (one original score_images call per seed)
    ynowner_root = ensure_dir(engineering / f"{tag}_ynowner_20261016")
    new_scores: dict[int, dict[str, float]] = {}
    new_worker_receipts = {}
    for seed in SEEDS:
        out_dir = ynowner_root / f"seed{seed}" / "attempt1_20261016"
        outcome = pack_io.run_yn_worker(
            run_root, seed=seed, last_pt=PACK_DIR / f"models/FINAL_YN_seed{seed}/last.pt",
            images=paths, out_dir=out_dir, device=device,
            task_id=f"F_official:anchor:{set_doc['set']}:seed{seed}",
            label=f"anchor_{tag}_seed{seed}",
        )
        new_scores[seed] = _read_scores_csv(out_dir / "scores_raw.csv")
        new_worker_receipts[str(seed)] = outcome["receipt"]

    # ---- decoded-pixel fingerprints from the original PIL helper
    pixels = pack_io.pixel_fingerprints(run_root, paths, label=tag)
    if [row["file_name"] for row in pixels["receipt"]["table"]] != names:
        raise StateError(f"{tag} pixel table order mismatch")

    # ---- comparisons
    threshold = float(THRESHOLD_DECIMAL)
    per_seed = {}
    for seed in SEEDS:
        ref_seed = _read_scores_csv(ref_out / f"yn_seed{seed}" / "scores_raw.csv")
        worst, worst_names = _max_abs_diff(ref_seed, new_scores[seed])
        per_seed[str(seed)] = {"max_abs_diff": worst, "worst": worst_names}
        if worst > ANCHOR_TOLERANCE:
            raise StateError(f"{tag} seed {seed} score diff {worst} > {ANCHOR_TOLERANCE}")

    ref_mean = {n: sum([_read_scores_csv(ref_out / f"yn_seed{s}" / "scores_raw.csv")[n] for s in SEEDS]) / 3.0
                for n in names}
    new_mean = {n: sum([new_scores[s][n] for s in SEEDS]) / 3.0 for n in names}
    mean_worst, mean_worst_names = _max_abs_diff(ref_mean, new_mean)
    if mean_worst > ANCHOR_TOLERANCE:
        raise StateError(f"{tag} yn_mean diff {mean_worst} > {ANCHOR_TOLERANCE}")

    ref_visual = {n: float(ref_detailed[n]["visual_score"]) for n in names}
    if a31_visual is not None:
        reuse_visual = dict(a31_visual)
        visual_worst, visual_worst_names = _max_abs_diff(reuse_visual, ref_visual)
        visual_source = "A31 recorded visual table (attempt4 merged31 predictions)"
    else:
        reuse_visual = dict(ref_visual)  # projection from the reference's own visual column
        visual_worst, visual_worst_names = 0.0, []
        visual_source = "reference projection (visual_score column of the same reference output)"
    if visual_worst > ANCHOR_TOLERANCE:
        raise StateError(f"{tag} visual reuse diff {visual_worst} > {ANCHOR_TOLERANCE}")

    ref_f = {n: (ref_mean[n] + ref_visual[n]) / 2.0 for n in names}
    new_f = {n: (new_mean[n] + reuse_visual[n]) / 2.0 for n in names}
    f_worst, f_worst_names = _max_abs_diff(ref_f, new_f)
    if f_worst > ANCHOR_TOLERANCE:
        raise StateError(f"{tag} fused diff {f_worst} > {ANCHOR_TOLERANCE}")

    label_diffs = [n for n in names if int(ref_f[n] >= threshold) != int(new_f[n] >= threshold)]
    if label_diffs:
        raise StateError(f"{tag} F-label differences: {label_diffs[:5]}")

    gate_eval = evaluate_anchor(
        per_seed_diffs={k: v["max_abs_diff"] for k, v in per_seed.items()},
        mean_worst=mean_worst, visual_worst=visual_worst, fused_worst=f_worst,
        label_diffs=len(label_diffs))
    if not gate_eval["pass"]:
        raise StateError(f"{tag} anchor gate failed: {gate_eval['gates']}")

    ref_batches = _batch_groups_from_logs([ref_out / f"yn_seed{s}" / "score.log" for s in SEEDS])
    new_batches = _batch_groups_from_logs(
        [ynowner_root / f"seed{s}" / "attempt1_20261016" / "score.log" for s in SEEDS])
    expected_returns = list(set_doc["batch_groups"])
    ref_returns = sorted({g["returned"] for g in ref_batches if g["configured"] == 16})
    new_returns = sorted({g["returned"] for g in new_batches if g["configured"] == 16})
    if ref_returns != sorted(expected_returns) or new_returns != sorted(expected_returns):
        raise StateError(f"{tag} batch groups drift: ref={ref_returns} new={new_returns} expected={expected_returns}")

    receipt = {
        "schema_version": 1,
        "scope": f"{SCOPE}_anchor_{set_doc['set']}",
        "created_at_utc": utc_now(),
        "set": set_doc["set"],
        "pass": True,
        "count": len(names),
        "names_sha256": set_doc["names_sha256"],
        "reference": {
            "output": str(ref_out), "run_receipt": ref_receipt, "run_log": ref_run["log"],
            "run_log_sha256": ref_run["log_sha256"], "seconds": ref_run["seconds"],
        },
        "ynowner": {"root": str(ynowner_root), "worker_receipts": new_worker_receipts},
        "per_seed_max_abs_diff": per_seed,
        "yn_mean_max_abs_diff": mean_worst,
        "yn_mean_worst": mean_worst_names,
        "visual_reuse": {"source": visual_source, "max_abs_diff": visual_worst, "worst": visual_worst_names},
        "fused_max_abs_diff": f_worst,
        "fused_worst": f_worst_names,
        "threshold_decimal": THRESHOLD_DECIMAL,
        "f_label_differences": 0,
        "pixel_fingerprints": {"pass": pixels["receipt"]["pass"], "count": pixels["receipt"]["count"],
                               "receipt": str(pixels["run"]["receipt"]),
                               "receipt_sha256": pixels["run"]["receipt_sha256"]},
        "batch_groups": {"expected": expected_returns, "reference": ref_returns, "ynowner": new_returns,
                         "reference_detail": ref_batches, "ynowner_detail": new_batches},
        "gates": {"tolerance": ANCHOR_TOLERANCE, "label_differences": 0, "evaluation": gate_eval},
    }
    receipt["receipt_sha256"] = object_sha(receipt)
    write_json(engineering / f"{tag}_anchor_receipt_20261016.json", receipt, refuse_existing=True)
    return receipt


def run_anchor(run_root: Path, *, device: int) -> dict:
    run_root = Path(run_root)
    inputs_stage = read_json(run_root / "state" / "state_inputs_20261016.json")
    if inputs_stage.get("state") != "INPUTS_VERIFIED":
        raise StateError("inputs stage must be INPUTS_VERIFIED before the GPU anchor stage")
    if (run_root / "engineering" / "anchor_comparison_20261016.json").exists():
        raise StateError("anchor comparison already exists; preserve")

    ensure_dir(run_root / "engineering")
    preflight = _gpu_preflight(run_root)
    a31_doc = read_json(run_root / "inputs" / "a31_images_20261016.json")
    b17_doc = read_json(run_root / "inputs" / "b17_images_20261016.json")
    from .visual_bridge import load_a31_visual_scores

    a31_visual, a31_visual_evidence = load_a31_visual_scores(a31_doc["names"])

    try:
        a31_receipt = _run_set(run_root, a31_doc, device, a31_visual=a31_visual)
        b17_receipt = _run_set(run_root, b17_doc, device, a31_visual=None)
    except BaseException as exc:
        write_json(run_root / "engineering" / "anchor_failure_20261016.json",
                   {"error": repr(exc), "at_utc": utc_now()}, refuse_existing=True)
        write_stage_state(run_root, "engineering", "ANCHOR_FAILED", {"error": repr(exc)})
        raise

    comparison = {
        "schema_version": 1,
        "scope": f"{SCOPE}_anchor_comparison",
        "created_at_utc": utc_now(),
        "pass": True,
        "device": device,
        "gpu_preflight": preflight,
        "a31": {"receipt": str(run_root / "engineering" / "a31_anchor_receipt_20261016.json"),
                "receipt_sha256": a31_receipt["receipt_sha256"],
                "visual_evidence": a31_visual_evidence,
                "per_seed_max_abs_diff": {k: v["max_abs_diff"] for k, v in a31_receipt["per_seed_max_abs_diff"].items()},
                "yn_mean_max_abs_diff": a31_receipt["yn_mean_max_abs_diff"],
                "visual_max_abs_diff": a31_receipt["visual_reuse"]["max_abs_diff"],
                "fused_max_abs_diff": a31_receipt["fused_max_abs_diff"],
                "f_label_differences": 0,
                "batch_groups": a31_receipt["batch_groups"]["expected"]},
        "b17": {"receipt": str(run_root / "engineering" / "b17_anchor_receipt_20261016.json"),
                "receipt_sha256": b17_receipt["receipt_sha256"],
                "per_seed_max_abs_diff": {k: v["max_abs_diff"] for k, v in b17_receipt["per_seed_max_abs_diff"].items()},
                "yn_mean_max_abs_diff": b17_receipt["yn_mean_max_abs_diff"],
                "visual_max_abs_diff": b17_receipt["visual_reuse"]["max_abs_diff"],
                "fused_max_abs_diff": b17_receipt["fused_max_abs_diff"],
                "f_label_differences": 0,
                "batch_groups": b17_receipt["batch_groups"]["expected"]},
        "gates": {"tolerance": ANCHOR_TOLERANCE, "label_differences": 0,
                  "reference_entry": "scripts.f1_candidate_delivery_20261007.predict --device cuda --batch 16 (pack-only import)",
                  "ynowner_entry": "original detector.score_images per seed (pack-only import)",
                  "reload_control": "reference and YN-only runs loaded the same frozen weights in different processes"},
    }
    comparison["comparison_sha256"] = object_sha(comparison)
    write_json(run_root / "engineering" / "anchor_comparison_20261016.json", comparison, refuse_existing=True)
    write_stage_state(run_root, "engineering", "ANCHOR_DONE",
                      {"comparison_sha256": comparison["comparison_sha256"]})
    return comparison


def run_anchor_reuse(run_root: Path, *, prior_root: Path = PRIOR_ANCHOR_RUN_ROOT) -> dict:
    """CPU evidence-reuse bridge for the G0 repair revision (no GPU work, no re-run).

    Validates the prior attempt's GPU anchor evidence against the SHA pins the independent
    reviewer verified, proves the numeric-path files are byte-identical to the prior sealed
    snapshot, copies the prior receipts into this root (byte copies) and writes a NEW bridge
    comparison document.  The numeric workers, anchor lists and models are unchanged.
    """
    run_root = Path(run_root)
    prior_root = Path(prior_root)
    inputs_stage = read_json(run_root / "state" / "state_inputs_20261016.json")
    if inputs_stage.get("state") != "INPUTS_VERIFIED":
        raise StateError("inputs stage must be INPUTS_VERIFIED before the anchor reuse bridge")
    if (run_root / "engineering" / "anchor_comparison_20261016.json").exists():
        raise StateError("anchor comparison already exists; preserve")

    # 1. prior evidence, pinned by the independent G0 review
    prior_paths = {
        "comparison": prior_root / "engineering" / "anchor_comparison_20261016.json",
        "a31_receipt": prior_root / "engineering" / "a31_anchor_receipt_20261016.json",
        "b17_receipt": prior_root / "engineering" / "b17_anchor_receipt_20261016.json",
        "gpu_preflight": prior_root / "engineering" / "gpu_preflight_20261016.json",
    }
    prior_evidence = {}
    for label, path in prior_paths.items():
        if not path.is_file():
            raise StateError(f"prior anchor evidence missing: {path}")
        actual = sha256_file(path)
        expected = PRIOR_ANCHOR_PINS[f"{label}_file_sha256"]
        if actual != expected:
            raise StateError(f"prior {label} file sha drift: {actual} != {expected}")
        prior_evidence[label] = {"path": str(path), "file_sha256": actual}
    prior_comparison = read_json(prior_paths["comparison"])
    recomputed_object = object_sha({k: v for k, v in prior_comparison.items() if k != "comparison_sha256"})
    if (str(prior_comparison.get("comparison_sha256")) != PRIOR_ANCHOR_PINS["comparison_object_sha256"]
            or recomputed_object != PRIOR_ANCHOR_PINS["comparison_object_sha256"]):
        raise StateError("prior comparison object sha drift")
    if prior_comparison.get("pass") is not True:
        raise StateError("prior anchor comparison did not pass")
    for label in ("a31_receipt", "b17_receipt"):
        doc = read_json(prior_paths[label])
        stated = str(doc.get("receipt_sha256", ""))
        recomputed = object_sha({k: v for k, v in doc.items() if k != "receipt_sha256"})
        expected = PRIOR_ANCHOR_PINS[f"{label}_object_sha256"]
        if stated != expected or recomputed != expected:
            raise StateError(f"prior {label} self-hash drift")
    prior_eng = read_json(prior_root / "state" / "state_engineering_20261016.json")
    if prior_eng.get("state") not in ("ANCHOR_DONE", "ENGINEERING_VERIFIED"):
        raise StateError(f"prior engineering stage is {prior_eng.get('state')}")

    # 2. numeric-path byte identity vs the prior sealed snapshot (the reuse proof)
    prior_snapshot = prior_root / "inputs" / "sealed_20261016" / "source_snapshot_20261016"
    numeric_files = {}
    for relative in NUMERIC_PATH_FILES:
        live = sha256_file(MODULE_DIR / relative)
        prior_sealed = sha256_file(prior_snapshot / relative)
        numeric_files[relative] = {"live_sha256": live, "prior_sealed_sha256": prior_sealed,
                                   "byte_identical": live == prior_sealed}
        if live != prior_sealed:
            raise StateError(f"numeric-path file changed vs prior evidence: {relative}")
    model_shas = {str(model["seed"]): sha256_file(PACK_DIR / model["rel"]) for model in YN_MODELS}
    for model in YN_MODELS:
        if model_shas[str(model["seed"])] != model["sha256"]:
            raise StateError(f"YN model sha drift: seed {model['seed']}")

    # 3. prior receipts copied into this root (bytes) + a FRESH current GPU record
    engineering = ensure_dir(run_root / "engineering")
    copies = {
        "a31_receipt": copy_bytes(prior_paths["a31_receipt"], engineering / "a31_anchor_receipt_20261016.json"),
        "b17_receipt": copy_bytes(prior_paths["b17_receipt"], engineering / "b17_anchor_receipt_20261016.json"),
        "gpu_preflight_prior_anchor": copy_bytes(prior_paths["gpu_preflight"],
                                                 engineering / "gpu_preflight_prior_anchor_20261016.json"),
    }
    fresh_preflight = _gpu_preflight(run_root, enforce_idle=False)

    # 4. the NEW bridge comparison (what validate_g0/verify_engineering bind in this root)
    comparison = {
        "schema_version": 1,
        "scope": f"{SCOPE}_anchor_comparison",
        "created_at_utc": utc_now(),
        "pass": True,
        "mode": "reuse_prior_anchor_evidence",
        "device": None,
        "reuse_bridge": {
            "prior_run_root": str(prior_root),
            "reason": ("CPU-only G0 repair revision (blockers A-D): the numeric workers, anchor lists, "
                       "models and numeric-path files are unchanged; the 48-image GPU evidence is reused "
                       "under full SHA binding. No GPU work was performed and no anchor was re-run."),
            "prior_evidence": prior_evidence,
            "numeric_path_files": numeric_files,
            "yn_model_shas": model_shas,
            "copies": copies,
            "prior_stage_state": prior_eng.get("state"),
        },
        "gpu_preflight": fresh_preflight,
        "a31": dict(prior_comparison["a31"]),
        "b17": dict(prior_comparison["b17"]),
        "gates": dict(prior_comparison["gates"]),
    }
    comparison["a31"]["receipt"] = str(engineering / "a31_anchor_receipt_20261016.json")
    comparison["a31"]["receipt_file_sha256"] = sha256_file(engineering / "a31_anchor_receipt_20261016.json")
    comparison["b17"]["receipt"] = str(engineering / "b17_anchor_receipt_20261016.json")
    comparison["b17"]["receipt_file_sha256"] = sha256_file(engineering / "b17_anchor_receipt_20261016.json")
    comparison["gates"]["reuse_note"] = ("Reference and YN-only raw outputs were produced on 2026-10-16 under the "
                                         "original conditions and are preserved in the prior run root; this "
                                         "bridge adds no new GPU output.")
    comparison["comparison_sha256"] = object_sha(comparison)
    write_json(engineering / "anchor_comparison_20261016.json", comparison, refuse_existing=True)
    write_stage_state(run_root, "engineering", "ANCHOR_DONE",
                      {"comparison_sha256": comparison["comparison_sha256"],
                       "mode": "reuse_prior_anchor_evidence"})
    return comparison
