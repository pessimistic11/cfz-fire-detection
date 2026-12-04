"""P1 anchor stage: GPU engineering evidence on training images only.

Sets (members frozen and hashed before any run):
- A: official training fold1, all 82 images (mixed sizes; auto=False; tail=2)
- B: official training fold0, all 8 images (single-size set; auto=True; 8 < 16)
- C: 17 same-size images (852x480) from the 1100 pool (auto=True; 16 + tail 1)
- D: 16 same-size images (1920x1080) + 1 different-size tail image (mixed set: a
  same-size microbatch AND a size-1 tail inside auto=False - the discriminating case)

Runs (per set, per seed): whole-list reference, bounded microbatch 16, bounded microbatch 8.
Gates: per-set/seed bounded-vs-reference max abs score error <= 1e-6 and zero label
differences at the three frozen thresholds.  Additional real-GPU engineering tests:
weight-reload determinism, shard cache recovery via the production shard engine, and the
fold1 historical OOF replay (separate fold weights, separate receipt).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .common import (
    FOLDS_CSV_PATH,
    MICROBATCH_ALTERNATIVE,
    MICROBATCH_DEFAULT,
    MODELS,
    PYTHON_EXE,
    PROJECT_ROOT,
    SCOPE,
    SEEDS,
    TRAIN_IMAGES_FLAT_DIR,
    InputError,
    StateError,
    ensure_dir,
    object_sha,
    read_json,
    read_jsonl,
    run_logged,
    sha256_file,
    utc_now,
    write_json,
)
from .labels import label_of, threshold_value
from .shard_engine import (
    SHARD_FILE_NAME,
    execute_shard,
    shard_identity,
    try_reuse_shard,
)
from . import prepare_stage

ANCHOR_SETS = {
    "A": {"source": "fold1", "count": 82, "purpose": "mixed sizes, auto=False, tail=2"},
    "B": {"source": "fold0", "count": 8, "purpose": "single-size set, auto=True, one batch"},
    "C": {"source": "same-size-852x480", "count": 17, "purpose": "auto=True with 16 + tail 1"},
    "D": {"source": "same-size-1920x1080-plus-tail", "count": 17, "purpose": "same-size subbatch + size-1 tail in a mixed set (auto=False)"},
}


def _fold_rows() -> list[dict]:
    return list(csv.DictReader(FOLDS_CSV_PATH.open(newline="", encoding="utf-8-sig")))


def build_anchor_plan(run_root: Path, *, sets: list[str] | None = None) -> dict:
    run_root = Path(run_root)
    engineering = ensure_dir(run_root / "engineering")
    plan_path = engineering / "anchor_plan_20261016.json"
    if plan_path.exists():
        return read_json(plan_path)
    by_name = {row["file_name"]: row for row in _fold_rows()}

    def rows_of_size(width: int, height: int) -> list[dict]:
        return sorted(
            (row for row in by_name.values() if int(row["width"]) == width and int(row["height"]) == height),
            key=lambda row: row["file_name"],
        )

    plan_sets: dict[str, dict] = {}
    for set_id in ("A", "B", "C", "D"):
        if set_id == "A":
            rows = [row for row in _fold_rows() if int(row["fold"]) == 1]
        elif set_id == "B":
            rows = [row for row in _fold_rows() if int(row["fold"]) == 0]
        elif set_id == "C":
            rows = rows_of_size(852, 480)[:17]
        elif set_id == "D":
            others = [row for row in sorted(by_name.values(), key=lambda r: r["file_name"])
                      if (int(row["width"]), int(row["height"])) != (1920, 1080)
                      and int(row["height"]) * int(row["width"]) > 100000]
            if not others:
                raise InputError("no tail candidate found for set D")
            tail = others[-1]  # largest file_name overall -> sorted-order tail
            same_pool = [row for row in rows_of_size(1920, 1080) if row["file_name"] < tail["file_name"]]
            same = same_pool[-16:] if len(same_pool) >= 16 else rows_of_size(1920, 1080)[:16]
            rows = same + [tail]
            if tail["file_name"] != max(row["file_name"] for row in rows):
                raise InputError("set D tail is not the sorted-order maximum name")
        else:  # pragma: no cover
            raise InputError(set_id)
        if len(rows) != ANCHOR_SETS[set_id]["count"]:
            raise InputError(f"set {set_id} member count drift: {len(rows)}")
        members = []
        for row in rows:
            path = TRAIN_IMAGES_FLAT_DIR / row["file_name"]
            if not path.is_file():
                raise InputError(f"anchor image missing: {path}")
            actual = sha256_file(path)
            if actual != row["sha256"]:
                raise InputError(f"anchor image byte sha mismatch: {row['file_name']}")
            members.append({
                "file_name": row["file_name"],
                "path": str(path),
                "sha256": actual,
                "fold": int(row["fold"]),
                "width": int(row["width"]),
                "height": int(row["height"]),
            })
        plan_sets[set_id] = {
            "purpose": ANCHOR_SETS[set_id]["purpose"],
            "members": members,
            "member_count": len(members),
            "distinct_shapes": sorted({f"{m['width']}x{m['height']}" for m in members}),
            "members_sha256": object_sha([[m["file_name"], m["sha256"]] for m in members]),
        }

    plan = {
        "schema_version": 1,
        "scope": f"{SCOPE}_anchor_plan",
        "created_at_utc": utc_now(),
        "folds_csv": str(FOLDS_CSV_PATH),
        "folds_csv_sha256": sha256_file(FOLDS_CSV_PATH),
        "train_images_dir": str(TRAIN_IMAGES_FLAT_DIR),
        "image_bytes_verified": True,
        "sets": plan_sets,
        "modes": ["reference", "bounded16", "bounded8"],
        "seeds": list(SEEDS),
        "notes": [
            "Member selection/hashes frozen here before any anchor run.",
            "All anchor members are official training images; no test image is used in P1.",
        ],
    }
    plan["plan_sha256"] = object_sha({k: v for k, v in plan.items() if k != "plan_sha256"})
    write_json(plan_path, plan, refuse_existing=True)
    return plan


# --------------------------------------------------------------------------------------
# anchor worker (executed in an isolated subprocess)


def run_anchor_worker(run_root: Path, *, set_id: str, mode: str, seed: int, device: str,
                      write_dir_mode: str | None = None) -> dict:
    from .bounded_predictor import (
        N3ChunkedReferenceSource,
        apply_precision_profile,
        build_predictor,
        extract_result,
        run_bounded_batches,
    )
    from .reference_io import decoded_pixel_sha, reference_load_bgr

    run_root = Path(run_root)
    plan = read_json(Path(run_root) / "engineering" / "anchor_plan_20261016.json")
    if set_id not in ANCHOR_SETS or mode not in ("reference", "bounded16", "bounded8"):
        raise InputError(f"unknown set/mode: {set_id}/{mode}")
    members = plan["sets"][set_id]["members"]
    weight = next(model for model in MODELS if int(model["seed"]) == seed)

    dir_mode = write_dir_mode or mode
    out_dir = Path(run_root) / "engineering" / "anchor" / "runs" / set_id / f"{dir_mode}__seed{seed}"
    ensure_dir(out_dir)
    scores_path = out_dir / "scores_20261016.jsonl"
    receipt_path = out_dir / "receipt.json"
    if scores_path.exists() or receipt_path.exists():
        raise StateError(f"anchor run exists already: {out_dir}")

    apply_precision_profile()
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

    weighted_members = []
    for member in members:
        array = reference_load_bgr(member["path"])
        weighted_members.append({
            **member,
            "width": int(array.shape[1]),
            "height": int(array.shape[0]),
            "decoded_pixel_sha256": decoded_pixel_sha(array),
        })
    global_same_shapes = len({(m["width"], m["height"]) for m in weighted_members}) == 1
    if set_id == "C" and not global_same_shapes:
        raise StateError("set C decoded shapes are not uniform; member selection drifted")
    if set_id == "D":
        first = {(m["width"], m["height"]) for m in weighted_members[:-1]}
        tail_shape = (weighted_members[-1]["width"], weighted_members[-1]["height"])
        if len(first) != 1 or tail_shape in first:
            raise StateError("set D no longer forms (16 same-size + different tail) after decode")

    import time

    rows: list[dict] = []
    if mode == "reference":
        from ultralytics import YOLO

        started = time.perf_counter()
        model = YOLO(weight["path"])
        load_seconds = time.perf_counter() - started
        started = time.perf_counter()
        results = list(model.predict(
            source=[m["path"] for m in weighted_members],
            imgsz=640, conf=0.001, device=device, verbose=False, stream=False,
        ))
        predict_seconds = time.perf_counter() - started
        if len(results) != len(weighted_members):
            raise StateError("reference result count drift")
        for index, (member, result) in enumerate(zip(weighted_members, results)):
            extraction = extract_result(result)
            rows.append({
                "index": index,
                "file_name": member["file_name"],
                "image_sha256": member["sha256"],
                "score": extraction["score"],
                "boxes": extraction["boxes"],
                "width": extraction["width"],
                "height": extraction["height"],
            })
        stats = {
            "members": len(rows),
            "seconds": predict_seconds,
            "load_seconds": load_seconds,
            "peak_device_memory_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
            "single_forward": True,
        }
    else:
        microbatch = MICROBATCH_DEFAULT if mode == "bounded16" else MICROBATCH_ALTERNATIVE
        model, predictor = build_predictor(weight["path"], device=device, microbatch=microbatch,
                                           global_same_shapes=global_same_shapes)
        source = N3ChunkedReferenceSource(weighted_members, microbatch, verify_pixel_sha=True)

        def _capture(index: int, member: dict, extraction: dict) -> None:
            rows.append({
                "index": index,
                "file_name": member["file_name"],
                "image_sha256": member["sha256"],
                "score": extraction["score"],
                "boxes": extraction["boxes"],
                "width": extraction["width"],
                "height": extraction["height"],
            })

        stats = run_bounded_batches(predictor, source, on_image=_capture)
        stats["configured_microbatch"] = microbatch

    from .common import write_jsonl_atomic

    write_jsonl_atomic(scores_path, rows)
    receipt = {
        "schema_version": 1,
        "scope": f"{SCOPE}_anchor_run",
        "set": set_id,
        "mode": mode,
        "seed": seed,
        "device": device,
        "weight": weight["path"],
        "weight_sha256": sha256_file(weight["path"]),
        "members": len(rows),
        "global_same_shapes": global_same_shapes,
        "distinct_shapes": sorted({f"{m['width']}x{m['height']}" for m in weighted_members}),
        "stats": stats,
        "scores_file": str(scores_path),
        "scores_sha256": sha256_file(scores_path),
        "created_at_utc": utc_now(),
    }
    receipt["receipt_sha256"] = object_sha(receipt)
    write_json(receipt_path, receipt, refuse_existing=True)
    print(json.dumps({"set": set_id, "mode": mode, "seed": seed, "members": len(rows)}))
    return receipt


# --------------------------------------------------------------------------------------
# orchestration


def run_anchor(
    run_root: Path,
    *,
    device: str = "0",
    sets: list[str] | None = None,
    modes: list[str] | None = None,
    seeds: list[int] | None = None,
    include_extra_tests: bool = True,
) -> dict:
    run_root = Path(run_root)
    plan = build_anchor_plan(run_root, sets=sets)
    sets = sets or list(ANCHOR_SETS)
    modes = modes or ["reference", "bounded16", "bounded8"]
    seeds = seeds or list(SEEDS)

    runs: list[dict] = []
    for set_id in sets:
        for mode in modes:
            for seed in seeds:
                out_dir = run_root / "engineering" / "anchor" / "runs" / set_id / f"{mode}__seed{seed}"
                log_path = run_root / "logs" / f"anchor_{set_id}_{mode}_seed{seed}.log"
                if out_dir.exists() and (out_dir / "receipt.json").is_file():
                    runs.append({"set": set_id, "mode": mode, "seed": seed, "skipped_existing": True})
                    continue
                run = run_logged(
                    [
                        str(PYTHON_EXE), "-m", "scripts.n3_threshold_portfolio_20261016", "anchor-worker",
                        "--run-root", str(run_root), "--set", set_id, "--mode", mode,
                        "--seed", str(seed), "--device", device,
                    ],
                    cwd=PROJECT_ROOT,
                    log_path=log_path,
                    env_extra={"YOLO_CONFIG_DIR": str(run_root / "settings")},
                )
                if run["exit_code"] != 0:
                    raise StateError(f"anchor worker failed: {run}")
                runs.append({"set": set_id, "mode": mode, "seed": seed, "run": run})

    comparison = compare_anchor_runs(run_root)
    extras = {}
    if include_extra_tests:
        extras = run_anchor_extras(run_root, device=device)
    eta = compute_eta(run_root)
    return {"runs": runs, "comparison": comparison, "extras": extras, "eta": eta}


def _load_scores(path: Path) -> dict[str, float]:
    rows = read_jsonl(path)
    return {row["file_name"]: float(row["score"]) for row in rows}


def _merged_scores(shard_rows: list[dict]) -> dict[str, float]:
    """Scores from production shard-engine rows (key ``seed_score``, not ``score``)."""
    return {row["file_name"]: float(row["seed_score"]) for row in shard_rows}


def compare_anchor_runs(run_root: Path, *, write: bool = True) -> dict:
    run_root = Path(run_root)
    plan = read_json(Path(run_root) / "engineering" / "anchor_plan_20261016.json")
    results = []
    overall_pass = True
    for set_id, set_info in plan["sets"].items():
        for seed in SEEDS:
            ref_path = run_root / "engineering" / "anchor" / "runs" / set_id / f"reference__seed{seed}" / "scores_20261016.jsonl"
            if not ref_path.is_file():
                continue
            reference = _load_scores(ref_path)
            for mode in ("bounded16", "bounded8"):
                candidate_path = run_root / "engineering" / "anchor" / "runs" / set_id / f"{mode}__seed{seed}" / "scores_20261016.jsonl"
                if not candidate_path.is_file():
                    continue
                bounded = _load_scores(candidate_path)
                if set(bounded) != set(reference):
                    raise StateError(f"member set mismatch between {mode} and reference for set {set_id} seed {seed}")
                deltas = {name: abs(bounded[name] - reference[name]) for name in reference}
                max_delta = max(deltas.values())
                label_diffs = {
                    candidate_id: sum(
                        1 for name in reference
                        if label_of(bounded[name], threshold_value(candidate_id)) != label_of(reference[name], threshold_value(candidate_id))
                    )
                    for candidate_id in ("N3_LOW", "N3_BASE", "N3_HIGH")
                }
                passed = max_delta <= 1e-6 and all(value == 0 for value in label_diffs.values())
                overall_pass = overall_pass and passed
                results.append({
                    "set": set_id,
                    "seed": seed,
                    "mode": mode,
                    "members": len(reference),
                    "global_same_shapes": len(set_info["distinct_shapes"]) == 1,
                    "max_abs_score_error": max_delta,
                    "tolerance": 1e-6,
                    "within_tolerance": max_delta <= 1e-6,
                    "three_threshold_label_diffs": label_diffs,
                    "pass": passed,
                    "worst_members": [
                        {"file_name": name, "abs_error": value}
                        for name, value in sorted(deltas.items(), key=lambda item: -item[1])[:5]
                        if value > 0
                    ],
                })
    comparison = {
        "schema_version": 1,
        "scope": f"{SCOPE}_anchor_comparison",
        "created_at_utc": utc_now(),
        "results": results,
        "pass": overall_pass and bool(results),
        "requirement": "per-seed per-image max abs score error <= 1e-6 and zero label differences at all three thresholds",
    }
    comparison["comparison_sha256"] = object_sha(comparison)
    if write:
        write_json(Path(run_root) / "engineering" / "anchor_comparison_20261016.json", comparison)
    return comparison


def run_anchor_extras(run_root: Path, *, device: str) -> dict:
    """Reload-determinism and shard-cache-recovery tests on the real GPU."""
    run_root = Path(run_root)
    extras_dir = ensure_dir(run_root / "engineering" / "anchor" / "extras_20261016")
    results: dict[str, dict] = {}

    # 1) weight reload determinism: set B, seed 20260721, bounded16, second fresh process
    second_dir = run_root / "engineering" / "anchor" / "runs" / "B" / "bounded16_reload__seed20260721"
    log_path = run_root / "logs" / "anchor_B_bounded16_reload_seed20260721.log"
    if not (second_dir / "receipt.json").is_file():
        run = run_logged(
            [
                str(PYTHON_EXE), "-m", "scripts.n3_threshold_portfolio_20261016", "anchor-worker",
                "--run-root", str(run_root), "--set", "B", "--mode", "bounded16",
                "--seed", "20260721", "--device", device, "--write-dir-mode", "bounded16_reload",
            ],
            cwd=PROJECT_ROOT,
            log_path=log_path,
            env_extra={"YOLO_CONFIG_DIR": str(run_root / "settings")},
        )
        if run["exit_code"] != 0:
            raise StateError(f"reload test worker failed: {run}")
    first = _load_scores(run_root / "engineering" / "anchor" / "runs" / "B" / "bounded16__seed20260721" / "scores_20261016.jsonl")
    second = _load_scores(second_dir / "scores_20261016.jsonl")
    reload_deltas = {name: abs(first[name] - second[name]) for name in first}
    results["weight_reload"] = {
        "set": "B",
        "seed": 20260721,
        "members": len(first),
        "max_abs_diff": max(reload_deltas.values()),
        "bitwise_identical": max(reload_deltas.values()) == 0.0,
    }

    # 2) shard-cache recovery using the production shard engine, set A, seed 20260721
    recovery_root = ensure_dir(run_root / "engineering" / "anchor" / "recovery_20261016")
    shards_dir = recovery_root / "shards"
    plan = read_json(run_root / "engineering" / "anchor_plan_20261016.json")
    members = []
    from .reference_io import decoded_pixel_sha, reference_load_bgr

    for member in plan["sets"]["A"]["members"]:
        array = reference_load_bgr(member["path"])
        members.append({**member, "width": int(array.shape[1]), "height": int(array.shape[0]),
                        "decoded_pixel_sha256": decoded_pixel_sha(array)})
    global_same_shapes = len({(m["width"], m["height"]) for m in members}) == 1
    identity = shard_identity(
        protocol_sha256="recovery-test", source_sha256=prepare_stage.source_release_sha256(),
        environment_sha256="recovery-test", model_sha256="recovery-test",
        input_members_sha256="recovery-test", configured_microbatch=MICROBATCH_DEFAULT,
        global_same_shapes=global_same_shapes, precision_profile="recovery-test",
    )
    stop_state = recovery_root / "stop_state.json"
    if not stop_state.is_file():
        run = run_logged(
            [
                str(PYTHON_EXE), "-m", "scripts.n3_threshold_portfolio_20261016", "recovery-worker",
                "--run-root", str(run_root), "--stop-after-shard", "1",
            ],
            cwd=PROJECT_ROOT,
            log_path=run_root / "logs" / "anchor_recovery_stop.log",
            env_extra={"YOLO_CONFIG_DIR": str(run_root / "settings")},
        )
        if run["exit_code"] != 0:
            raise StateError(f"recovery stop-run failed: {run}")
    shard0 = shards_dir / "shard_00"
    shard0_receipt_before = json.loads((shard0 / "shard_receipt_20261016.json").read_text(encoding="utf-8"))
    shard0_sha_before = sha256_file(shard0 / SHARD_FILE_NAME)
    # fixture: downgrade shard_00 receipt to SCORED (verification pass interrupted) and leave a
    # garbage partial write for shard_01 (write interrupted mid-shard)
    downgraded = recovery_root / "fixture_downgraded.json"
    if not downgraded.is_file():
        downgraded_receipt = dict(shard0_receipt_before)
        downgraded_receipt["state"] = "SCORED"
        downgraded_receipt.pop("verification", None)
        (shard0 / "shard_receipt_20261016.json").write_text(json.dumps(downgraded_receipt, ensure_ascii=False, indent=1), encoding="utf-8")
        (shards_dir / "shard_01" / SHARD_FILE_NAME).parent.mkdir(parents=True, exist_ok=True)
        (shards_dir / "shard_01" / (SHARD_FILE_NAME + ".tmp")).write_text('{"partial": true}\n', encoding="utf-8")
        write_json(downgraded, {"shard0_downgraded_to": "SCORED", "shard1_leftover_tmp": True, "at_utc": utc_now()})
    if (recovery_root / "recovery_receipt.json").is_file():
        resume_run = {"exit_code": 0, "skipped_existing": True}
    else:
        resume_run = run_logged(
            [
                str(PYTHON_EXE), "-m", "scripts.n3_threshold_portfolio_20261016", "recovery-worker",
                "--run-root", str(run_root),
            ],
            cwd=PROJECT_ROOT,
            log_path=run_root / "logs" / "anchor_recovery_resume.log",
            env_extra={"YOLO_CONFIG_DIR": str(run_root / "settings")},
        )
    if resume_run["exit_code"] != 0:
        raise StateError(f"recovery resume-run failed: {resume_run}")
    shard0_receipt_after = json.loads((shard0 / "shard_receipt_20261016.json").read_text(encoding="utf-8"))
    shard0_sha_after = sha256_file(shard0 / SHARD_FILE_NAME)
    merged_rows = []
    for index in range(len(range(0, len(members), 16))):
        merged_rows.extend(read_jsonl(shards_dir / f"shard_{index:02d}" / SHARD_FILE_NAME))
    merged = _merged_scores(merged_rows)
    reference = _load_scores(run_root / "engineering" / "anchor" / "runs" / "A" / "reference__seed20260721" / "scores_20261016.jsonl")
    deltas = {name: abs(merged[name] - reference[name]) for name in reference}
    from .shard_engine import _interrupted_dir

    interrupted_dir = _interrupted_dir(shards_dir / "shard_01")
    quarantined = []
    if interrupted_dir.is_dir():
        for item in sorted(interrupted_dir.glob("*")):
            quarantined.append({"name": item.name, "sha256": sha256_file(item)})
    results["shard_cache_recovery"] = {
        "set": "A",
        "seed": 20260721,
        "shards": len(merged_rows) and (len(range(0, len(members), 16))),
        "shard0_reused_without_rewrite": shard0_sha_before == shard0_sha_after,
        "shard0_state_before_fixture": shard0_receipt_before.get("state"),
        "shard0_state_after_resume": shard0_receipt_after.get("state"),
        "shard0_scores_sha": shard0_sha_after,
        "quarantined_leftover_tmp": quarantined,
        "merged_vs_reference_max_abs_diff": max(deltas.values()),
        "pass": bool(
            shard0_sha_before == shard0_sha_after
            and shard0_receipt_after.get("state") == "VERIFIED"
            and max(deltas.values()) <= 1e-6
            and any(item["name"].startswith("shard_01__") for item in quarantined)
        ),
    }

    results["at_utc"] = utc_now()
    results["pass"] = all(
        block.get("pass", block.get("bitwise_identical", False))
        for key, block in results.items()
        if isinstance(block, dict)
    )
    write_json(extras_dir / "extras_receipt.json", results)
    return results


# --------------------------------------------------------------------------------------
# recovery worker: exercises the production shard engine on the real GPU


def run_recovery_worker(run_root: Path, *, device: str = "0", stop_after_shard: int | None = None) -> dict:
    from .bounded_predictor import apply_precision_profile, build_predictor
    from .protocol_io import load_protocol
    from .reference_io import decoded_pixel_sha, reference_load_bgr

    run_root = Path(run_root)
    recovery_root = ensure_dir(run_root / "engineering" / "anchor" / "recovery_20261016")
    shards_dir = ensure_dir(recovery_root / "shards")
    plan = read_json(run_root / "engineering" / "anchor_plan_20261016.json")
    members = []
    for member in plan["sets"]["A"]["members"]:
        array = reference_load_bgr(member["path"])
        members.append({**member, "width": int(array.shape[1]), "height": int(array.shape[0]),
                        "decoded_pixel_sha256": decoded_pixel_sha(array)})
    global_same_shapes = len({(m["width"], m["height"]) for m in members}) == 1

    _, protocol_file_sha, protocol_object_sha = load_protocol()
    env_path = run_root / "engineering" / "environment_20261016.json"
    env_sha = sha256_file(env_path) if env_path.is_file() else "pending"
    weight = next(model for model in MODELS if int(model["seed"]) == 20260721)
    identity = shard_identity(
        protocol_sha256=protocol_object_sha,
        source_sha256=prepare_stage.source_release_sha256(),
        environment_sha256=env_sha,
        model_sha256=weight["sha256"],
        input_members_sha256=object_sha([[m["file_name"], m["sha256"]] for m in members]),
        configured_microbatch=MICROBATCH_DEFAULT,
        global_same_shapes=global_same_shapes,
        precision_profile="fp32_no_tf32",
    )
    apply_precision_profile()
    model, predictor = build_predictor(weight["path"], device=device, microbatch=MICROBATCH_DEFAULT,
                                       global_same_shapes=global_same_shapes)
    from .bounded_predictor import N3ChunkedReferenceSource

    shard_count = (len(members) + MICROBATCH_DEFAULT - 1) // MICROBATCH_DEFAULT
    executed: list[str] = []
    reused: list[str] = []
    promoted: list[str] = []
    for index in range(shard_count):
        if stop_after_shard is not None and index >= stop_after_shard:
            write_json(recovery_root / "stop_state.json", {
                "stopped_after_shard": index, "at_utc": utc_now(),
                "shards_done": index, "shards_total": shard_count,
            }, refuse_existing=True)
            print(json.dumps({"stopped_after_shard": index}))
            return {"state": "PARTIAL_STOP", "shards_done": index}
        shard_dir = shards_dir / f"shard_{index:02d}"
        slice_members = members[index * MICROBATCH_DEFAULT : (index + 1) * MICROBATCH_DEFAULT]
        existing = try_reuse_shard(shard_dir, identity)
        if existing is not None and existing.get("state") == "VERIFIED":
            reused.append(shard_dir.name)
            continue
        if existing is not None and existing.get("state") == "SCORED":
            from .shard_engine import promote_scored_to_verified

            promote_scored_to_verified(shard_dir, slice_members, seed=20260721, verifier="recovery_worker_resume")
            promoted.append(shard_dir.name)
            continue
        source = N3ChunkedReferenceSource(slice_members, MICROBATCH_DEFAULT, verify_pixel_sha=True)
        execute_shard(
            shard_dir=shard_dir, seed=20260721, members=slice_members, predictor=predictor,
            source=source, identity=identity, verifier="recovery_worker",
        )
        executed.append(shard_dir.name)
    summary = {
        "schema_version": 1, "scope": f"{SCOPE}_recovery_worker", "at_utc": utc_now(),
        "state": "COMPLETE", "shards_total": shard_count,
        "executed": executed, "reused_verified": reused, "promoted_scored": promoted,
        "identity_sha256": identity_sha_value(identity),
        "note": "last invocation summary of the recovery harness (engineering test only)",
    }
    write_json(recovery_root / "recovery_receipt.json", summary)
    print(json.dumps({"recovery": summary}))
    return summary


def identity_sha_value(identity: dict) -> str:
    return object_sha(identity)


def compute_eta(run_root: Path) -> dict:
    """Measured ETA for the formal 5313 x 3 scoring from the set-A bounded16 runs."""
    run_root = Path(run_root)
    per_seed = []
    for seed in SEEDS:
        receipt_path = run_root / "engineering" / "anchor" / "runs" / "A" / f"bounded16__seed{seed}" / "receipt.json"
        if not receipt_path.is_file():
            continue
        receipt = read_json(receipt_path)
        members = int(receipt["members"])
        stats = receipt["stats"]
        # bounded receipts do not record load time; the same-seed reference run measured
        # the same weight-load operation on the same machine, so use it as the estimate.
        ref_receipt_path = run_root / "engineering" / "anchor" / "runs" / "A" / f"reference__seed{seed}" / "receipt.json"
        load_seconds = None
        if ref_receipt_path.is_file():
            load_seconds = read_json(ref_receipt_path)["stats"].get("load_seconds")
        if load_seconds is None:
            load_seconds = stats.get("load_seconds", 0.0)
        per_seed.append({
            "seed": seed,
            "load_seconds": load_seconds,
            "load_seconds_source": "same-seed reference run" if ref_receipt_path.is_file() else "bounded receipt",
            "iteration_seconds": stats["seconds"],
            "decode_seconds": stats["decode_seconds"],
            "per_image_iteration_seconds": stats["seconds"] / members,
            "per_image_decode_seconds": stats["decode_seconds"] / members,
            "peak_device_memory_bytes": stats.get("peak_device_memory_bytes", 0),
            "peak_device_memory_reserved_bytes": stats.get("peak_device_memory_reserved_bytes", 0),
        })
    if not per_seed:
        raise StateError("no set-A bounded16 runs found for ETA")
    total_seconds = sum(
        item["load_seconds"] + 5313 * item["per_image_iteration_seconds"] for item in per_seed
    )
    estimate = {
        "schema_version": 1,
        "scope": f"{SCOPE}_eta",
        "created_at_utc": utc_now(),
        "method": "sum(per-seed load seconds) + 5313 * sum(per-seed per-image bounded iteration seconds), plus 25% buffer; decode is inside the iteration time",
        "per_seed": per_seed,
        "formal_scoring_estimate_seconds": total_seconds,
        "formal_scoring_estimate_seconds_with_25pct_buffer": total_seconds * 1.25,
        "formal_scoring_estimate_hours": total_seconds / 3600.0,
        "formal_scoring_estimate_hours_with_25pct_buffer": total_seconds * 1.25 / 3600.0,
        "notes": [
            "Measured on 82 training images per seed; first formal shard re-measures throughput.",
            "No extra scoring of formal images was performed to measure throughput.",
        ],
    }
    estimate["estimate_sha256"] = object_sha(estimate)
    write_json(run_root / "engineering" / "eta_20261016.json", estimate)
    return estimate
