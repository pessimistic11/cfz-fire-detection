"""P2 formal stage: G0 release validation, the 33-shard YN engine, and the CPU merge.

Engine semantics per (seed, shard): RUNNING -> SCORED -> VERIFIED with identity-bound
reuse.  A VERIFIED shard is never re-run; a SCORED shard is re-verified before promotion;
a failed or RUNNING shard is preserved and a fresh sub-attempt directory is used.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .common import (
    EXPECTED_SHARDS,
    INFERENCE,
    PACK_DIR,
    SCOPE,
    SEEDS,
    SHARD_SIZES,
    TEST_COUNT,
    THRESHOLD_DECIMAL,
    YN_MODELS,
    InputError,
    StateError,
    ensure_dir,
    object_sha,
    read_json,
    sha256_file,
    sha256_text,
    utc_now,
    write_json,
    write_stage_state,
    json_names_sha256,
)
from .pack_io import run_yn_worker
from .prepare_stage import load_members
from .protocol_io import load_chunk_plan, load_protocol

G0_SCOPE = f"{SCOPE}_G0_release"
G0_RELATIVE = Path("release") / "G0_F_official_20261016.json"


# --------------------------------------------------------------------------------------
# G0 release validation


def validate_g0(run_root: Path, g0_path: Path) -> dict:
    run_root = Path(run_root)
    g0_path = Path(g0_path)
    if not g0_path.is_file():
        raise InputError(f"G0 release missing: {g0_path}")
    g0 = read_json(g0_path)
    if g0.get("scope") != G0_SCOPE:
        raise StateError(f"G0 scope mismatch: {g0.get('scope')}")
    reviewer = g0.get("reviewer") or {}
    if reviewer.get("independent") is not True or not reviewer.get("id") or not reviewer.get("signed_at_utc"):
        raise StateError("G0 reviewer block invalid or not independent (executor cannot self-sign)")
    if g0.get("pass") is not True:
        raise StateError("G0 release is not passing")
    draft = read_json(run_root / "release" / "G0_draft_unsigned_20261016.json")
    if str(g0.get("draft_unsigned_sha256")) != sha256_file(run_root / "release" / "G0_draft_unsigned_20261016.json"):
        raise StateError("G0 must bind the unsigned executor draft (draft_unsigned_sha256 mismatch)")
    if draft.get("status") != "UNSIGNED_DRAFT_BY_EXECUTOR":
        raise StateError("executor draft is not marked unsigned")

    inputs_manifest = read_json(run_root / "inputs" / "inputs_manifest_20261016.json")
    protocol, protocol_sha, protocol_obj = load_protocol()
    members_identity, _ = load_members(run_root)
    env_sha = sha256_file(run_root / "inputs" / "environment_20261016.json")
    source_release = sha256_file(run_root / "inputs" / "source_binding_20261016.json")

    expected_bindings = {
        "protocol_file_sha256": protocol_sha,
        "protocol_object_sha256": protocol_obj,
        "members_sha256": members_identity["members_sha256"],
        "members_file_sha256": inputs_manifest["members_file_sha256"],
        "visual_csv_sha256": inputs_manifest["visual_bridge"]["sha256"],
        "environment_sha256": env_sha,
        "source_binding_sha256": source_release,
    }
    bindings = g0.get("bindings") or {}
    for key, expected in expected_bindings.items():
        if str(bindings.get(key)) != str(expected):
            raise StateError(f"G0 binding drift: {key}")
    if str(bindings.get("pack_logical_sha256")) != str(inputs_manifest["pack_verify"]["pack_sha256"]):
        raise StateError("G0 binding drift: pack_logical_sha256")

    approved = g0.get("approved") or {}
    if int(approved.get("worker_batch", -1)) != INFERENCE["batch"]:
        raise StateError("G0 did not approve the frozen worker batch")
    if approved.get("automatic_fallback") is not False:
        raise StateError("G0 must forbid automatic batch/precision fallback")

    anchor = g0.get("anchor") or {}
    if anchor.get("pass") is not True:
        raise StateError("G0 anchor evidence is not passing")
    comparison_path = run_root / "engineering" / "anchor_comparison_20261016.json"
    if not comparison_path.is_file():
        raise StateError("anchor comparison missing")
    comparison_file_sha = sha256_file(comparison_path)
    if str(anchor.get("comparison_sha256")) != comparison_file_sha:
        raise StateError(
            "G0 anchor comparison FILE sha drift: anchor.comparison_sha256 must bind the comparison "
            "file sha256 (the object sha, if used, belongs in anchor.comparison_object_sha256)")
    if anchor.get("comparison_object_sha256") is not None:
        comparison = read_json(comparison_path)
        recomputed_object = object_sha({k: v for k, v in comparison.items() if k != "comparison_sha256"})
        if (str(anchor.get("comparison_object_sha256")) != recomputed_object
                or str(comparison.get("comparison_sha256")) != recomputed_object):
            raise StateError("G0 anchor comparison object sha drift")

    evidence = g0.get("evidence") or {}
    for name, entry in evidence.items():
        path = Path(str(entry.get("path", "")))
        if not path.is_absolute():
            path = run_root / path
        if not path.is_file():
            raise StateError(f"G0 evidence file missing: {name} -> {path}")
        if sha256_file(path) != str(entry.get("sha256")):
            raise StateError(f"G0 evidence sha drift: {name}")

    return {"g0": g0, "g0_sha256": sha256_file(g0_path), "inputs_manifest": inputs_manifest,
            "members_identity": members_identity}


def _shard_names(plan: dict, index: int) -> list[str]:
    return [str(n) for n in plan["shards"][index]["names"]]


def _shard_paths(plan: dict, index: int) -> list[str]:
    return [str(p) for p in plan["shards"][index]["paths"]]


def load_plan_slices(run_root: Path) -> list[dict]:
    plan, plan_sha = load_chunk_plan()
    slices = []
    for index, size in enumerate(SHARD_SIZES):
        names = _shard_names(plan, index)
        paths = _shard_paths(plan, index)
        if len(names) != size:
            raise StateError(f"plan shard {index} size drift")
        slices.append({"index": index, "name": f"shard_{index:02d}", "names": names, "paths": paths,
                       "names_sha256": json_names_sha256(names)})
    return slices


def _shard_identity(run_root: Path, *, seed: int, slice_meta: dict, g0: dict, model_sha: str,
                    inputs_manifest: dict, members_identity: dict, g0_sha: str) -> dict:
    protocol, protocol_sha, _ = load_protocol()
    return {
        "protocol_file_sha256": protocol_sha,
        "pack_logical_sha256": inputs_manifest["pack_verify"]["pack_sha256"],
        "pack_manifest_sha256": inputs_manifest["sealed_inputs"]["pack_manifest"]["sha256"],
        "model_sha256": model_sha,
        "seed": seed,
        "shard": slice_meta["name"],
        "shard_names_sha256": slice_meta["names_sha256"],
        "shard_count": len(slice_meta["names"]),
        "members_sha256": members_identity["members_sha256"],
        "members_file_sha256": inputs_manifest["members_file_sha256"],
        "visual_csv_sha256": inputs_manifest["visual_bridge"]["sha256"],
        "environment_sha256": sha256_file(run_root / "inputs" / "environment_20261016.json"),
        "g0_sha256": g0_sha,
        "threshold_decimal": THRESHOLD_DECIMAL,
        "inference": {k: INFERENCE[k] for k in ("imgsz", "half", "conf", "iou", "max_det", "augment", "rect", "batch")},
        "worker": "radar:scripts.f1_candidate_delivery_20261007.detector.score_images",
    }


def _verify_scores_file(csv_path: Path, names: list[str]) -> dict:
    if not csv_path.is_file():
        raise StateError(f"scores_raw.csv missing: {csv_path}")
    rows = []
    with csv_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header != ["file_name", "score"]:
            raise StateError(f"scores_raw header drift: {header}")
        for row in reader:
            if len(row) != 2:
                raise StateError(f"scores_raw row shape drift at {csv_path}")
            rows.append(row)
    got_names = [row[0] for row in rows]
    if got_names != names:
        raise StateError(f"scores_raw membership/order mismatch (n={len(got_names)} != {len(names)})")
    scores = {}
    for name, raw in rows:
        value = float(raw)
        if not (0.0 <= value <= 1.0):
            raise StateError(f"score outside [0,1]: {name}={raw!r}")
        scores[name] = value
    return {"rows": len(rows), "scores": scores, "scores_sha256": sha256_file(csv_path)}


def _next_attempt_dir(shard_dir: Path) -> Path:
    attempt = 1
    while (shard_dir / f"attempt{attempt}_20261016").exists():
        attempt += 1
    target = shard_dir / f"attempt{attempt}_20261016"
    ensure_dir(target)
    return target


def _verify_shard_images(slice_meta: dict, members_identity: dict) -> int:
    """Re-hash every image of the explicit member list before a fresh worker may start.

    The merge stage already re-hashes all 5313 images, but that is too late: a worker
    must never run on bytes that no longer match the frozen member identity.
    """
    records = {rec["file_name"]: rec for rec in members_identity.get("records", [])}
    failures = []
    for name, path in zip(slice_meta["names"], slice_meta["paths"]):
        record = records.get(name)
        if record is None:
            failures.append(f"{name}: not in member identity table")
            continue
        if str(Path(path)) != str(Path(record["path"])):
            failures.append(f"{name}: plan path != identity path")
            continue
        if sha256_file(path) != record["sha256"]:
            failures.append(f"{name}: image bytes changed")
    if failures:
        raise StateError(f"shard image rehash failed before any worker start: {failures[:5]}")
    return len(slice_meta["names"])


def _validate_shard_attempt(shard_dir: Path, attempt_record: dict, *, slice_meta: dict,
                            identity_expected: dict, mode: str) -> dict:
    """Unified artifact-identity validator for one shard attempt (blockers C/D).

    Checks the FULL closure of a cached/attempt artifact: expected seed/shard/model/member/
    param/G0 identity (``identity_expected``), state/receipt identity equality, attempt
    naming, receipt state and self-hash, strict CSV membership/order/range with the recorded
    sha, the actual worker spec, the worker runner receipt (import provenance, task id,
    member count, product shas) and the worker log closure.  Reuse, merge and accept all
    call this; any failure raises StateError, the caller preserves the site and stops -- a
    corrupt cache never triggers a silent fresh GPU attempt.

    ``mode``: "verified" requires a complete VERIFIED closure; "scored" the same closure
    with the receipt still in SCORED state (promotion candidate).
    """
    shard_dir = Path(shard_dir)
    attempt_dir = shard_dir / attempt_record["dir"]
    expected_state = "VERIFIED" if mode == "verified" else "SCORED"
    problems: list[str] = []
    receipt: dict = {}
    checks: dict | None = None

    receipt_path = attempt_dir / "shard_receipt_20261016.json"
    if not receipt_path.is_file():
        problems.append("receipt missing")
    else:
        receipt = read_json(receipt_path)
        stated_self = str(receipt.get("receipt_sha256", ""))
        recomputed_self = object_sha({k: v for k, v in receipt.items() if k != "receipt_sha256"})
        if stated_self != recomputed_self:
            problems.append("receipt self-hash invalid")
        if receipt.get("state") != expected_state:
            problems.append(f"receipt state {receipt.get('state')!r} != {expected_state!r}")
        if receipt.get("attempt") != attempt_record["dir"]:
            problems.append("receipt attempt name mismatch")
        if receipt.get("identity") != identity_expected:
            problems.append("receipt identity != expected identity")
        try:
            checks = _verify_scores_file(attempt_dir / "scores_raw.csv", slice_meta["names"])
        except StateError as exc:
            problems.append(f"csv closure: {exc}")
        if checks is not None and receipt.get("scores_sha256") != checks["scores_sha256"]:
            problems.append("receipt scores sha != csv bytes")

        seed = identity_expected["seed"]
        expected_task = f"F_official:{identity_expected['shard']}:seed{seed}"
        spec_dir = attempt_dir.parent / f"{attempt_dir.name}_spec"
        spec_path = spec_dir / "pack_runner_spec_yn.json"
        if not spec_path.is_file():
            problems.append("worker spec missing")
        else:
            spec = read_json(spec_path)
            if str(spec.get("last_pt", "")) != str(PACK_DIR / f"models/FINAL_YN_seed{seed}/last.pt"):
                problems.append("worker spec model")
            if [Path(str(p)) for p in spec.get("images", [])] != [Path(p) for p in slice_meta["paths"]]:
                problems.append("worker spec images")
            if str(spec.get("out_dir", "")) != str(attempt_dir):
                problems.append("worker spec out_dir")
            if str(spec.get("task_id", "")) != expected_task:
                problems.append("worker spec task id")
            if int(spec.get("device", -999)) != int(receipt.get("device", -1000)):
                problems.append("worker spec device")
        runner_receipt_path = spec_dir / "pack_runner_receipt_yn.json"
        if not runner_receipt_path.is_file():
            problems.append("worker runner receipt missing")
        else:
            runner_doc = read_json(runner_receipt_path)
            if runner_doc != receipt.get("worker_receipt"):
                problems.append("worker receipt dict != runner receipt file")

        worker_receipt = receipt.get("worker_receipt") or {}
        from .pack_io import _assert_pack_paths
        try:
            _assert_pack_paths(worker_receipt, "unified shard validator")
        except InputError as exc:
            problems.append(f"worker import closure: {str(exc)[:200]}")
        if str(worker_receipt.get("task_id", "")) != expected_task:
            problems.append("worker receipt task id")
        if int(worker_receipt.get("n", -1)) != len(slice_meta["names"]):
            problems.append("worker receipt member count")
        if str(worker_receipt.get("names_sha256", "")) != slice_meta["names_sha256"]:
            problems.append("worker receipt names sha")
        if checks is not None and str(worker_receipt.get("scores_raw_sha256", "")) != checks["scores_sha256"]:
            problems.append("worker receipt csv sha")
        if str(worker_receipt.get("last_pt_sha256", "")) != str(identity_expected.get("model_sha256", "")):
            problems.append("worker receipt model sha")
        worker_run = receipt.get("worker_run") or {}
        if int(worker_run.get("exit_code", -1)) != 0:
            problems.append("worker exit code")
        log_path = Path(str(worker_run.get("log", "")))
        if not log_path.is_file() or sha256_file(log_path) != str(worker_run.get("log_sha256", "")):
            problems.append("worker log closure")

    if problems:
        raise StateError(f"shard attempt closure invalid ({attempt_dir}): {problems}")
    return {"receipt": receipt, "checks": checks, "attempt_dir": attempt_dir}


def run_shard(run_root: Path, *, seed: int, slice_meta: dict, g0_sha: str, device: int,
              inputs_manifest: dict, members_identity: dict, allow_takeover: bool = False) -> dict:
    model = next(m for m in YN_MODELS if m["seed"] == seed)
    last_pt = PACK_DIR / model["rel"]
    if sha256_file(last_pt) != model["sha256"]:
        raise StateError(f"YN model sha drift: seed {seed}")
    identity = _shard_identity(run_root, seed=seed, slice_meta=slice_meta, g0=None, model_sha=model["sha256"],
                               inputs_manifest=inputs_manifest, members_identity=members_identity, g0_sha=g0_sha)

    shard_dir = ensure_dir(run_root / "scores" / f"seed{seed}" / slice_meta["name"])
    state_path = shard_dir / "state.json"
    state = read_json(state_path) if state_path.is_file() else {"state": "MISSING", "attempts": []}

    if state.get("state") == "RUNNING" and not allow_takeover:
        raise StateError(
            f"shard holds an active RUNNING lock (not preempted): {state_path}; "
            "confirm no process is alive, then take over explicitly")

    if state.get("state") == "STALE":
        raise StateError(
            f"shard was stopped as STALE (corrupt cache preserved): {state_path}; "
            "an operator must explicitly clear/rename the state before any retry -- "
            "no automatic fresh GPU attempt is performed")

    if state.get("state") == "VERIFIED":
        if state.get("identity") != identity:
            raise StateError(f"verified shard identity drift: {state_path}")
        verified_attempts = [a for a in state["attempts"] if a.get("status") == "VERIFIED"]
        if len(verified_attempts) != 1:
            raise StateError(f"verified shard attempt ambiguity ({len(verified_attempts)}): {state_path}")
        validated = _validate_shard_attempt(shard_dir, verified_attempts[0], slice_meta=slice_meta,
                                            identity_expected=identity, mode="verified")
        return {"reused": True, "state": state, "receipt": validated["receipt"]}

    if state.get("state") == "SCORED":
        promoted = _promote_scored(shard_dir, state, identity, slice_meta=slice_meta)
        return {"reused": True, "state": promoted["state"], "receipt": promoted["receipt"]}

    # fresh worker path -- the explicit member image list is re-hashed BEFORE any GPU work
    _verify_shard_images(slice_meta, members_identity)

    attempt_dir = _next_attempt_dir(shard_dir)
    state["state"] = "RUNNING"
    state["identity"] = identity
    if allow_takeover and state.get("attempts"):
        state.setdefault("takeovers", []).append({"at_utc": utc_now(), "reason": "explicit_takeover"})
    state.setdefault("attempts", []).append({"dir": attempt_dir.name, "status": "RUNNING", "started_at_utc": utc_now()})
    write_json(state_path, state)

    try:
        outcome = run_yn_worker(run_root, seed=seed, last_pt=last_pt, images=slice_meta["paths"],
                                out_dir=attempt_dir, device=device,
                                task_id=f"F_official:{slice_meta['name']}:seed{seed}",
                                label=f"seed{seed}_{slice_meta['name']}_{attempt_dir.name}")
    except BaseException as exc:
        attempt_record = state["attempts"][-1]
        attempt_record["status"] = "FAILED"
        attempt_record["failed_at_utc"] = utc_now()
        attempt_record["error"] = repr(exc)[:500]
        state["state"] = "FAILED"
        write_json(state_path, state)
        write_json(attempt_dir / "attempt_failure_20261016.json",
                   {"error": repr(exc), "task": f"F_official:{slice_meta['name']}:seed{seed}",
                    "note": "failure site preserved; a forward may have started in the worker"},
                   refuse_existing=True)
        raise

    attempt_record = state["attempts"][-1]
    attempt_record["seconds"] = outcome["run"]["seconds"]
    attempt_record["log"] = outcome["run"]["log"]

    checks = _verify_scores_file(attempt_dir / "scores_raw.csv", slice_meta["names"])
    receipt = {
        "schema_version": 1,
        "scope": f"{SCOPE}_shard",
        "created_at_utc": utc_now(),
        "state": "SCORED",
        "attempt": attempt_dir.name,
        "identity": identity,
        "rows": checks["rows"],
        "scores_sha256": checks["scores_sha256"],
        "worker_receipt": outcome["receipt"],
        "worker_run": {k: outcome["run"][k] for k in ("command", "exit_code", "seconds", "log", "log_sha256")},
        "device": device,
    }
    receipt["receipt_sha256"] = object_sha(receipt)
    write_json(attempt_dir / "shard_receipt_20261016.json", receipt, refuse_existing=True)
    attempt_record["status"] = "SCORED"
    # parent state and attempt enter SCORED together, BEFORE the independent promotion --
    # a crash after this point is recoverable through the SCORED re-verification path.
    state["state"] = "SCORED"
    write_json(state_path, state)
    promoted = _promote_scored(shard_dir, state, identity, slice_meta=slice_meta)
    return {"reused": False, "state": promoted["state"], "receipt": promoted["receipt"]}


def _promote_scored(shard_dir: Path, state: dict, identity: dict, *, slice_meta: dict) -> dict:
    """Promote a SCORED shard to VERIFIED after the FULL closure validator passes.

    A missing/corrupt/wrong-identity SCORED cache is marked STALE, the site is preserved
    and the call stops with StateError -- never an automatic fresh GPU attempt (blocker D).
    """
    scored_attempts = [a for a in state.get("attempts", []) if a.get("status") == "SCORED"]
    if not scored_attempts:
        raise StateError(f"scored state without a SCORED attempt: {shard_dir}")
    if len(scored_attempts) != 1:
        raise StateError(f"scored attempt ambiguity ({len(scored_attempts)}): {shard_dir}")
    attempt = scored_attempts[0]
    try:
        if state.get("identity") != identity:
            raise StateError("SCORED parent state identity != expected identity")
        validated = _validate_shard_attempt(shard_dir, attempt, slice_meta=slice_meta,
                                            identity_expected=identity, mode="scored")
    except StateError as exc:
        attempt["status"] = "STALE"
        attempt["stale_reason"] = str(exc)[:500]
        attempt["stale_at_utc"] = utc_now()
        state["state"] = "STALE"
        write_json(shard_dir / "state.json", state)
        raise StateError(
            f"corrupt/mismatched SCORED cache stopped; site preserved, no new GPU attempt started: "
            f"{shard_dir}; validator said: {exc}") from exc
    receipt = validated["receipt"]
    receipt["state"] = "VERIFIED"
    receipt["verified_at_utc"] = utc_now()
    receipt["receipt_sha256"] = object_sha({k: v for k, v in receipt.items() if k != "receipt_sha256"})
    write_json(validated["attempt_dir"] / "shard_receipt_20261016.json", receipt)
    attempt["status"] = "VERIFIED"
    state["state"] = "VERIFIED"
    write_json(shard_dir / "state.json", state)
    return {"state": state, "receipt": receipt}


def run_score(run_root: Path, *, g0_path: Path, device: int) -> dict:
    run_root = Path(run_root)
    stage = read_json(run_root / "state" / "state_inputs_20261016.json")
    if stage.get("state") != "INPUTS_VERIFIED":
        raise StateError("inputs stage must be INPUTS_VERIFIED before formal scoring")
    engineering_state = read_json(run_root / "state" / "state_engineering_20261016.json")
    if engineering_state.get("state") != "ENGINEERING_VERIFIED":
        raise StateError("engineering stage must be ENGINEERING_VERIFIED before formal scoring")

    validation = validate_g0(run_root, g0_path)
    inputs_manifest = validation["inputs_manifest"]
    members_identity = validation["members_identity"]
    g0_sha = validation["g0_sha256"]
    slices = load_plan_slices(run_root)

    # live dependency gate: every check runs against the CURRENT on-disk state and any
    # failure refuses before the first worker starts (blocker B)
    from . import preflight as preflight_mod
    runtime_preflight = preflight_mod.run_runtime_preflight(run_root, inputs_manifest, device=device)

    stage_data = {"g0_sha256": g0_sha, "device": device, "started_at_utc": utc_now(), "shards": [],
                  "runtime_preflight_receipt": runtime_preflight["path"],
                  "runtime_preflight_receipt_sha256": runtime_preflight["receipt_sha256"]}
    write_stage_state(run_root, "score", "RUNNING", stage_data)

    order = [{"seed": seed, "shard": meta} for seed in SEEDS for meta in slices]
    import time as _time
    started = _time.perf_counter()
    first_seconds = None
    for index, item in enumerate(order):
        result = run_shard(run_root, seed=item["seed"], slice_meta=item["shard"], g0_sha=g0_sha,
                           device=device, inputs_manifest=inputs_manifest, members_identity=members_identity)
        stage_data["shards"].append({
            "seed": item["seed"], "shard": item["shard"]["name"], "reused": result["reused"],
            "state": result["state"]["state"], "scores_sha256": result["receipt"]["scores_sha256"],
            "seconds": result["receipt"].get("worker_run", {}).get("seconds"),
        })
        elapsed = _time.perf_counter() - started
        if first_seconds is None and not result["reused"]:
            first_seconds = elapsed
            remaining = len(order) - 1
            print(f"[throughput] first completed shard in {elapsed:.1f}s; "
                  f"naive remaining estimate {remaining * elapsed / (index + 1):.0f}s "
                  f"(includes per-shard model load x{remaining + 1})", flush=True)
        print(f"[score] {index + 1}/{len(order)} seed={item['seed']} {item['shard']['name']} "
              f"reused={result['reused']} elapsed={elapsed:.0f}s", flush=True)
        write_stage_state(run_root, "score", "RUNNING", stage_data)

    stage_data["finished_at_utc"] = utc_now()
    stage_data["total_seconds"] = _time.perf_counter() - started
    write_stage_state(run_root, "score", "ALL_SHARDS_VERIFIED", stage_data)
    return stage_data


# --------------------------------------------------------------------------------------
# merge (CPU)


MERGED_CSV_NAME = "F_official_scores_20261016.csv"
MERGED_COLUMNS = ("file_name", "image_sha256", "YN_seed20260721", "YN_seed20260722",
                  "YN_seed20260723", "yn_mean", "old_visual_score", "F_score", "threshold", "label")


def run_merge(run_root: Path) -> dict:
    run_root = Path(run_root)
    plan_slices = load_plan_slices(run_root)
    members_identity, _ = load_members(run_root)
    records = {rec["file_name"]: rec for rec in members_identity["records"]}
    inputs_manifest = read_json(run_root / "inputs" / "inputs_manifest_20261016.json")

    from .visual_bridge import load_visual_scores
    expected_names = [rec["file_name"] for rec in members_identity["records"]]
    visual_scores, visual_evidence = load_visual_scores(expected_names)

    per_seed_scores: dict[int, dict[str, float]] = {}
    shard_receipts = []
    for seed in SEEDS:
        model = next(m for m in YN_MODELS if m["seed"] == seed)
        seed_scores: dict[str, float] = {}
        for meta in plan_slices:
            shard_dir = run_root / "scores" / f"seed{seed}" / meta["name"]
            state = read_json(shard_dir / "state.json")
            if state.get("state") != "VERIFIED":
                raise StateError(f"shard not VERIFIED at merge: {shard_dir}")
            verified_attempts = [a for a in state["attempts"] if a.get("status") == "VERIFIED"]
            if len(verified_attempts) != 1:
                raise StateError(f"shard verified-attempt ambiguity: {shard_dir}")
            identity_expected = _shard_identity(
                run_root, seed=seed, slice_meta=meta, g0=None, model_sha=model["sha256"],
                inputs_manifest=inputs_manifest, members_identity=members_identity,
                g0_sha=str((state.get("identity") or {}).get("g0_sha256", "")))
            if state.get("identity") != identity_expected:
                raise StateError(f"shard identity != live inputs at merge: {shard_dir}")
            validated = _validate_shard_attempt(shard_dir, verified_attempts[0], slice_meta=meta,
                                                identity_expected=state["identity"], mode="verified")
            seed_scores.update(validated["checks"]["scores"])
            shard_receipts.append({"seed": seed, "shard": meta["name"],
                                   "receipt_sha256": validated["receipt"]["receipt_sha256"],
                                   "scores_sha256": validated["receipt"]["scores_sha256"]})
        if set(seed_scores) != set(expected_names):
            raise StateError(f"seed {seed} member set drift at merge")
        per_seed_scores[seed] = seed_scores

    # image byte rehash at merge
    rehash_failures = []
    for record in members_identity["records"]:
        if sha256_file(record["path"]) != record["sha256"]:
            rehash_failures.append(record["file_name"])
        if len(rehash_failures) > 3:
            break
    if rehash_failures:
        raise StateError(f"image byte rehash failures at merge: {rehash_failures}")

    threshold = float(THRESHOLD_DECIMAL)
    merged_dir = ensure_dir(run_root / "merged")
    csv_path = merged_dir / MERGED_CSV_NAME
    if csv_path.exists():
        raise StateError(f"merged csv already exists: {csv_path}")

    boundary_watch = []
    rows = []
    for name in expected_names:
        s21 = per_seed_scores[SEEDS[0]][name]
        s22 = per_seed_scores[SEEDS[1]][name]
        s23 = per_seed_scores[SEEDS[2]][name]
        yn_mean = sum([s21, s22, s23]) / 3.0
        visual = visual_scores[name]
        f_score = (yn_mean + visual) / 2.0
        label = int(f_score >= threshold)
        if abs(f_score - threshold) <= 1e-5:
            boundary_watch.append({"file_name": name, "F_score": repr(f_score), "label": label,
                                   "distance": repr(f_score - threshold)})
        rows.append({
            "file_name": name,
            "image_sha256": records[name]["sha256"],
            "YN_seed20260721": repr(s21),
            "YN_seed20260722": repr(s22),
            "YN_seed20260723": repr(s23),
            "yn_mean": repr(yn_mean),
            "old_visual_score": repr(visual),
            "F_score": repr(f_score),
            "threshold": repr(threshold),
            "label": label,
        })

    tmp = csv_path.with_name(csv_path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MERGED_COLUMNS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    from .common import _replace_with_retry
    _replace_with_retry(tmp, csv_path)

    receipt = {
        "schema_version": 1,
        "scope": f"{SCOPE}_merged",
        "created_at_utc": utc_now(),
        "state": "VERIFIED",
        "rows": len(rows),
        "positive": sum(r["label"] for r in rows),
        "csv": str(csv_path),
        "csv_sha256": sha256_file(csv_path),
        "members_sha256": members_identity["members_sha256"],
        "visual_evidence": visual_evidence,
        "shards": shard_receipts,
        "image_bytes_rehashed": len(members_identity["records"]),
        "image_bytes_rehash_failures": 0,
        "boundary_watch": boundary_watch,
        "notes": [
            "yn_mean uses the frozen plain built-in sum, not fsum.",
            "boundary_watch members (|F - threshold| <= 1e-5) are recorded for engineering observation only; the threshold and labels are never adjusted.",
            "The merged CSV is an engineering record, not a model; it is not used to serve arbitrary new images.",
            "Every shard passed the unified artifact-identity validator (identity/CSV/worker spec/runner receipt/log closure); "
            "the reconstructed identity re-anchors every binding except the G0 sha, which accept re-verifies against the signed G0.",
        ],
    }
    receipt["receipt_sha256"] = object_sha(receipt)
    write_json(merged_dir / "merged_receipt_20261016.json", receipt)
    write_stage_state(run_root, "merged", "VERIFIED",
                      {"csv": str(csv_path), "csv_sha256": receipt["csv_sha256"], "positive": receipt["positive"]})
    return receipt
