# -*- coding: utf-8 -*-
"""CPU self-test battery for the F_official run (executed with the task interpreter).

Covers, per the task book P0 and the G0 review CPU-fix order: missing/extra/duplicate
members, bool/float/string/duplicate JSON keys, NaN, wrong visual column row shapes,
threshold exact boundaries, the plain-sum arithmetic choice, cache reuse/corruption
refusal with the unified artifact-identity validator, SCORED interruption recovery,
failure preservation, the RUNNING lock, the pre-worker image rehash, the runtime
preflight drift gates (worker count 0 on refusal), G0 scope/self-sign/draft-binding
guards with the real-draft signing conversion, and the gray/EXIF/tiny/landscape
decoding fixtures against the original PIL helper.

Run: python -m scripts.f_official_score_reuse_20261016.battery --run-root <run-root> --out <receipt.json>
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.f_official_score_reuse_20261016 import pack_io, score_stage, visual_bridge  # noqa: E402
from scripts.f_official_score_reuse_20261016.accept_stage import _negative_battery  # noqa: E402
from scripts.f_official_score_reuse_20261016.anchor_stage import evaluate_anchor  # noqa: E402
from scripts.f_official_score_reuse_20261016.common import (  # noqa: E402
    MEMBERS_SHA_EXPECTED,
    PACK_DIR,
    PROTOCOL_FILE_SHA256,
    PROTOCOL_PATH,
    PYTHON_EXE,
    SCOPE,
    InputError,
    StateError,
    canonical_path_eq,
    ensure_dir,
    json_names_sha256,
    object_sha,
    read_json,
    sha256_file,
    sha256_text,
    utc_now,
    write_json,
)
from scripts.f_official_score_reuse_20261016.protocol_io import (  # noqa: E402
    PROTOCOL_SCOPE,
    load_protocol,
    validate_protocol,
)

THRESHOLD = float("0.15372359783699113")


def _case(results: dict, name: str, ok: bool, detail) -> None:
    results[name] = {"pass": bool(ok), "detail": detail if not isinstance(detail, dict) else detail}
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")


def _expect_raises(fn, *exc_types, label: str) -> str:
    try:
        fn()
    except exc_types as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {str(exc)[:200]}"
    raise AssertionError(f"{label}: expected an error but none was raised")


def case_threshold_boundary(results: dict) -> None:
    lower = math.nextafter(THRESHOLD, -math.inf)
    upper = math.nextafter(THRESHOLD, math.inf)
    ok = (int(THRESHOLD >= THRESHOLD) == 1 and int(lower >= THRESHOLD) == 0
          and int(upper >= THRESHOLD) == 1)
    _case(results, "threshold_boundary_exact", ok,
          {"equals": int(THRESHOLD >= THRESHOLD), "nextafter_down": int(lower >= THRESHOLD),
           "nextafter_up": int(upper >= THRESHOLD)})


def case_plain_sum_arithmetic(results: dict) -> None:
    """The frozen recipe uses the plain built-in sum (left to right), not fsum."""
    triple = None
    for a in (0.1, 0.3, 0.7, 0.9):
        for b in (0.2, 0.4, 1 / 3, 2 / 3):
            for c in (1e-17, 1e-16, 3e-16, 1e-15):
                if sum([a, b, c]) != math.fsum([a, b, c]):
                    triple = (a, b, c)
                    break
            if triple:
                break
        if triple:
            break
    if triple is None:
        _case(results, "arithmetic_plain_sum", False, "no discriminating triple found")
        return
    a, b, c = triple
    plain = sum([a, b, c])
    ok = (plain == (a + b) + c) and (plain != math.fsum([a, b, c])) and (plain / 3.0 != math.fsum([a, b, c]) / 3.0)
    _case(results, "arithmetic_plain_sum", ok,
          {"triple": triple, "plain_sum": repr(plain), "fsum": repr(math.fsum([a, b, c])),
           "note": "the three-seed mean uses the frozen plain sum; a crafted triple separates it from fsum"})


def case_members_identity(results: dict, run_root: Path) -> None:
    members = read_json(run_root / "inputs" / "members_20261016.json")
    recomputed = sha256_text(json.dumps(members["members"], ensure_ascii=False))
    _case(results, "members_identity_pin", recomputed == MEMBERS_SHA_EXPECTED,
          {"recomputed": recomputed, "expected": MEMBERS_SHA_EXPECTED})


def case_bridge_guards(results: dict, run_root: Path, sandbox: Path) -> None:
    members = read_json(run_root / "inputs" / "members_20261016.json")
    names = [rec["file_name"] for rec in members["records"]]
    real_csv = visual_bridge.VISUAL_CSV
    with real_csv.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    saved = (visual_bridge.VISUAL_CSV, visual_bridge.VISUAL_CSV_SHA256)
    work = ensure_dir(sandbox / "bridge_guards")
    details = {}

    def variant(tag: str, mutate) -> None:
        data = [list(r) for r in rows]
        mutate(data)
        path = work / f"{tag}.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            csv.writer(handle).writerows(data)
        visual_bridge.VISUAL_CSV = path
        visual_bridge.VISUAL_CSV_SHA256 = sha256_file(path)
        details[tag] = _expect_raises(lambda: visual_bridge.load_visual_scores(names), InputError, label=tag)

    try:
        variant("wrong_column", lambda d: d[0].__setitem__(1, "ext_visual_score"))
        variant("nan_value", lambda d: d[1].__setitem__(1, "nan"))
        variant("row_short", lambda d: d.pop())
        def flip(d):
            for row in d[1:]:
                if float(row[1]) < 0.014730332884937525:
                    row[1] = "0.9999999"
                    break
        variant("label_flip", flip)
        # positive control on the real file
        visual_bridge.VISUAL_CSV = real_csv
        visual_bridge.VISUAL_CSV_SHA256 = saved[1]
        scores, evidence = visual_bridge.load_visual_scores(names)
        positive_ok = evidence["v_official_recomputed_positive"] == 1530 and len(scores) == 5313
    finally:
        visual_bridge.VISUAL_CSV, visual_bridge.VISUAL_CSV_SHA256 = saved
    ok = positive_ok and all("InputError" in v for v in details.values())
    _case(results, "visual_bridge_guards", ok, {"rejections": details, "positive_control": positive_ok})


def case_json_negative_battery(results: dict, run_root: Path, sandbox: Path) -> None:
    members = read_json(run_root / "inputs" / "members_20261016.json")
    names = [rec["file_name"] for rec in members["records"]]
    receipt = _negative_battery(ensure_dir(sandbox / "negative_battery"), names)
    type_gate_ok = (receipt["cases"]["value_float"]["type_gate"] and receipt["cases"]["value_bool"]["type_gate"]
                    and receipt["cases"]["value_float"]["pass"] and receipt["cases"]["value_bool"]["pass"])
    control_ok = receipt["cases"]["valid_control"]["pass"] and receipt["cases"]["valid_control"]["outcome"] == "accepted"
    _case(results, "json_negative_battery_full_members", receipt["pass"] and type_gate_ok and control_ok,
          {"cases": len(receipt["cases"]), "type_gate_float": receipt["cases"]["value_float"]["rejection_reason"][:120],
           "type_gate_bool": receipt["cases"]["value_bool"]["rejection_reason"][:120],
           "valid_control": receipt["cases"]["valid_control"]["outcome"]})


def case_anchor_gate_logic(results: dict) -> None:
    ok_all = evaluate_anchor(per_seed_diffs={"a": 0.0}, mean_worst=0.0, visual_worst=0.0,
                             fused_worst=0.0, label_diffs=0)["pass"]
    ok_boundary = evaluate_anchor(per_seed_diffs={"a": 1e-6}, mean_worst=1e-6, visual_worst=1e-6,
                                  fused_worst=1e-6, label_diffs=0)["pass"]
    fail_seed = evaluate_anchor(per_seed_diffs={"a": 2e-6}, mean_worst=0.0, visual_worst=0.0,
                                fused_worst=0.0, label_diffs=0)["pass"]
    fail_label = evaluate_anchor(per_seed_diffs={"a": 0.0}, mean_worst=0.0, visual_worst=0.0,
                                 fused_worst=0.0, label_diffs=1)["pass"]
    fail_empty = evaluate_anchor(per_seed_diffs={}, mean_worst=0.0, visual_worst=0.0,
                                 fused_worst=0.0, label_diffs=0)["pass"]
    _case(results, "anchor_gate_logic", ok_all and ok_boundary and not fail_seed and not fail_label and not fail_empty,
          {"all_zero": ok_all, "at_tolerance": ok_boundary, "over_seed": fail_seed,
           "label_diff": fail_label, "empty": fail_empty})


def case_protocol_mutations(results: dict) -> None:
    base = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    details = {}

    def mutate(tag, fn):
        doc = json.loads(json.dumps(base))
        fn(doc)
        details[tag] = _expect_raises(lambda: validate_protocol(doc), InputError, label=tag)

    mutate("wrong_scope", lambda d: d.__setitem__("scope", "other"))
    mutate("threshold", lambda d: d["arithmetic"].__setitem__("threshold_decimal", "0.15"))
    mutate("candidate", lambda d: d.__setitem__("candidate", "X"))
    mutate("training_on", lambda d: d.__setitem__("new_training", True))
    mutate("rect_true", lambda d: d["inference"].__setitem__("rect", True))
    validate_protocol(base)
    _case(results, "protocol_mutations_rejected", all("InputError" in v for v in details.values()), details)


def case_canonical_protocol_path(results: dict) -> None:
    """The task-book CLI passes a repo-relative ``--protocol`` path; the published
    file-sha pin (and the prepare pack-verify branch it gates) must recognize that
    form as the canonical file instead of silently skipping the guarding branch."""
    import os

    from scripts.f_official_score_reuse_20261016 import protocol_io

    relative = Path(os.path.relpath(PROTOCOL_PATH, Path.cwd()))
    details = {}
    _, sha_abs, _ = load_protocol(PROTOCOL_PATH)
    _, sha_rel, _ = load_protocol(relative)
    details["absolute_form"] = sha_abs
    details["relative_form"] = sha_rel
    details["same_file_sha"] = sha_abs == sha_rel == PROTOCOL_FILE_SHA256
    details["relative_is_canonical"] = canonical_path_eq(relative, PROTOCOL_PATH)
    details["other_file_not_canonical"] = not canonical_path_eq(MODULE_DIR / "common.py", PROTOCOL_PATH)
    saved = protocol_io.PROTOCOL_FILE_SHA256
    try:
        protocol_io.PROTOCOL_FILE_SHA256 = "0" * 64
        details["pin_engaged_for_relative_form"] = _expect_raises(
            lambda: load_protocol(relative), InputError, label="pin")
    finally:
        protocol_io.PROTOCOL_FILE_SHA256 = saved
    ok = (details["same_file_sha"] is True and details["relative_is_canonical"] is True
          and details["other_file_not_canonical"] is True
          and "InputError" in details["pin_engaged_for_relative_form"])
    _case(results, "canonical_protocol_path_pin", ok, details)


def case_gpu_apps_classifier(results: dict) -> None:
    """Anchor GPU preflight semantics (Windows/WDDM): graphics-only entries with [N/A]
    memory are the persistent desktop baseline, not occupiers; a compute process that
    reports real memory is material; an unparseable line is treated as material."""
    from scripts.f_official_score_reuse_20261016.anchor_stage import classify_gpu_apps

    lines = [
        "17596, C:\\Windows\\System32\\ShellHost.exe, [N/A]",
        "2620, [Insufficient Permissions], [N/A]",
        "19196, C:\\Windows\\SystemApps\\StartMenuExperienceHost.exe, [N/A]",
        "8888, C:\\python.exe, 2048 MiB",
        "7777, C:\\train.exe, 256 MiB",
        "6666, C:\\tiny.exe, 200 MiB",
    ]
    result = classify_gpu_apps(lines)
    material_names = sorted(entry["name"] for entry in result["material"])
    graphics_ok = all(entry["parsed_mib"] is None for entry in result["entries"][:3])
    bad_line = classify_gpu_apps(["this line has no commas at all"])
    ok = (material_names == ["C:\\python.exe", "C:\\train.exe"] and len(result["entries"]) == 6
          and graphics_ok and len(bad_line["material"]) == 1)
    _case(results, "gpu_apps_classifier", ok,
          {"material": result["material"], "graphics_parsed_none": graphics_ok,
           "unparseable_material": bad_line["material"]})


def case_g0_guards(results: dict, run_root: Path, sandbox: Path) -> None:
    """Scope / self-sign / unsigned-draft-binding guards, the real-draft signing conversion
    positive control, and swapped/corrupted comparison-sha negatives (blocker A)."""
    from scripts.f_official_score_reuse_20261016 import review_materials

    gr = ensure_dir(sandbox / "g0_guards")
    inputs = ensure_dir(gr / "inputs")
    engineering = ensure_dir(gr / "engineering")
    release = ensure_dir(gr / "release")
    shutil.copyfile(run_root / "inputs" / "members_20261016.json", inputs / "members_20261016.json")
    members_sha_file = sha256_file(inputs / "members_20261016.json")
    env_path = inputs / "environment_20261016.json"
    write_json(env_path, {"python_executable": "x", "note": "battery fixture"})
    source_path = inputs / "source_binding_20261016.json"
    write_json(source_path, {"note": "battery fixture"})
    comparison_path = engineering / "anchor_comparison_20261016.json"
    comparison = {"pass": True, "note": "battery fixture"}
    comparison["comparison_sha256"] = object_sha(comparison)
    write_json(comparison_path, comparison)
    if sha256_file(comparison_path) == comparison["comparison_sha256"]:
        raise AssertionError("fixture must keep file sha != object sha to be discriminating")
    # draft fixture with the REAL draft structure: both shas under explicit names
    draft_path = release / "G0_draft_unsigned_20261016.json"
    draft = {
        "schema_version": 1,
        "scope": score_stage.G0_SCOPE,
        "status": "UNSIGNED_DRAFT_BY_EXECUTOR",
        "anchor": {
            "pass": True,
            "comparison_file_sha256": sha256_file(comparison_path),
            "comparison_object_sha256": comparison["comparison_sha256"],
            "a31": {"note": "fixture"}, "b17": {"note": "fixture"}, "gates": {"note": "fixture"},
        },
    }
    write_json(draft_path, draft)
    members_identity = read_json(inputs / "members_20261016.json")
    _, protocol_sha, protocol_obj = load_protocol()
    inputs_manifest = {
        "members_file_sha256": members_sha_file,
        "pack_verify": {"pack_sha256": "p" * 64},
        "visual_bridge": {"sha256": "v" * 64},
    }
    write_json(inputs / "inputs_manifest_20261016.json", inputs_manifest)

    def make_g0() -> dict:
        return {
            "schema_version": 1,
            "scope": score_stage.G0_SCOPE,
            "reviewer": {"independent": True, "id": "R_battery", "signed_at_utc": "2026-01-01T00:00:00Z"},
            "pass": True,
            "draft_unsigned_sha256": sha256_file(draft_path),
            "bindings": {
                "protocol_file_sha256": protocol_sha,
                "protocol_object_sha256": protocol_obj,
                "pack_logical_sha256": "p" * 64,
                "members_sha256": members_identity["members_sha256"],
                "members_file_sha256": members_sha_file,
                "visual_csv_sha256": "v" * 64,
                "environment_sha256": sha256_file(env_path),
                "source_binding_sha256": sha256_file(source_path),
            },
            "approved": {"worker_batch": 16, "automatic_fallback": False},
            # built through the REAL conversion function from the real draft structure
            "anchor": review_materials.signoff_anchor_from_draft(draft),
            "evidence": {},
        }

    details = {}
    good = make_g0()
    good_path = gr / "g0_good.json"
    write_json(good_path, good)
    positive = score_stage.validate_g0(gr, good_path)

    def variant(tag, fn):
        doc = make_g0()
        fn(doc)
        path = gr / f"g0_{tag}.json"
        write_json(path, doc)
        details[tag] = _expect_raises(lambda: score_stage.validate_g0(gr, path), StateError, InputError, label=tag)

    variant("wrong_scope", lambda d: d.__setitem__("scope", "n3_something"))
    variant("self_sign", lambda d: d["reviewer"].__setitem__("independent", False))
    variant("pass_false", lambda d: d.__setitem__("pass", False))
    variant("draft_mismatch", lambda d: d.__setitem__("draft_unsigned_sha256", "0" * 64))
    variant("batch_drift", lambda d: d["approved"].__setitem__("worker_batch", 8))
    variant("anchor_swapped_shas", lambda d: d["anchor"].__setitem__(
        "comparison_sha256", d["anchor"]["comparison_object_sha256"]))
    variant("anchor_corrupt_file_sha", lambda d: d["anchor"].__setitem__("comparison_sha256", "0" * 64))
    variant("anchor_corrupt_object_sha", lambda d: d["anchor"].__setitem__("comparison_object_sha256", "0" * 64))
    _case(results, "g0_guards_and_signing_conversion", positive.get("g0_sha256") == sha256_file(good_path)
          and all(("StateError" in v or "InputError" in v) for v in details.values()),
          {"positive_control_via_real_conversion": True,
           "comparison_file_sha256": sha256_file(comparison_path),
           "comparison_object_sha256": comparison["comparison_sha256"],
           "rejections": details})


def _fixture_image_members(work: Path, names: list[str]) -> tuple[list[str], dict]:
    """Tiny image fixtures + the member identity records matching them byte-for-byte."""
    records = []
    paths = []
    for name in names:
        path = Path(work) / name
        path.write_bytes(f"battery fixture {name}\n".encode("utf-8"))
        paths.append(str(path))
        records.append({"file_name": name, "path": str(path), "sha256": sha256_file(path)})
    return paths, {"members_sha256": "i" * 64, "records": records}


def _make_fake_worker(calls: dict, fail_next: dict):
    """Fake run_yn_worker that also materializes the spec + runner receipt + log files the
    unified validator closes over (same layout as the real pack_io caller)."""

    def fake_worker(root, *, seed, last_pt, images, out_dir, device, task_id, label):
        calls["n"] += 1
        if fail_next["value"]:
            fail_next["value"] = False
            raise StateError("injected worker failure (battery)")
        out_dir = Path(out_dir)
        ensure_dir(out_dir)
        names = [Path(p).name for p in images]
        with (out_dir / "scores_raw.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["file_name", "score"])
            for index, name in enumerate(names):
                writer.writerow([name, repr(0.5 + index * 0.1)])
        log = out_dir / "score.log"
        log.write_text("fake worker log\n", encoding="utf-8")
        spec_dir = ensure_dir(out_dir.parent / f"{out_dir.name}_spec")
        write_json(spec_dir / "pack_runner_spec_yn.json", {
            "last_pt": str(last_pt), "images": [str(p) for p in images], "out_dir": str(out_dir),
            "device": int(device), "task_id": task_id})
        module_files = {key: str(PACK_DIR / "code" / "scripts" / "f1_candidate_delivery_20261007" / f"{key}.py")
                        for key in ("predict", "detector", "detector_worker", "protocol", "f1_common")}
        module_files["python"] = str(PYTHON_EXE)
        receipt = {
            "mode": "yn", "pass": True, "task_id": task_id, "n": len(names),
            "names_sha256": json_names_sha256(names), "last_pt_sha256": sha256_file(last_pt),
            "scores_raw_sha256": sha256_file(out_dir / "scores_raw.csv"),
            "module_files": module_files, "seconds": 0.01,
        }
        write_json(spec_dir / "pack_runner_receipt_yn.json", receipt)
        return {"run": {"command": ["fake"], "exit_code": 0, "seconds": 0.01,
                        "log": str(log), "log_sha256": sha256_file(log)},
                "receipt": receipt}

    return fake_worker


def _fixture_run_root(work: Path) -> tuple[Path, dict]:
    rr = ensure_dir(work)
    ensure_dir(rr / "inputs")
    write_json(rr / "inputs" / "environment_20261016.json", {"fixture": True})
    write_json(rr / "state" / "state_inputs_20261016.json", {"state": "INPUTS_VERIFIED"})
    inputs_manifest = {
        "pack_verify": {"pack_sha256": "p" * 64},
        "members_file_sha256": "f" * 64,
        "visual_bridge": {"sha256": "v" * 64},
        "sealed_inputs": {"pack_manifest": {"sha256": "s" * 64}},
    }
    return rr, inputs_manifest


def case_recovery_engine(results: dict, run_root: Path, sandbox: Path) -> None:
    """Cache reuse; SCORED interruption recovery (no new worker); corrupt-cache stop with
    preserved site; FAILED preservation + explicit retry; RUNNING lock; the pre-worker
    image rehash (blockers C/D)."""
    rr, inputs_manifest = _fixture_run_root(sandbox / "recovery_run")
    work = ensure_dir(sandbox / "recovery_images")
    paths, members_identity = _fixture_image_members(
        work, ["a.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg", "f.jpg"])

    seed = 20260721
    calls = {"n": 0}
    fail_next = {"value": False}
    saved_worker = score_stage.run_yn_worker
    details = {}
    try:
        score_stage.run_yn_worker = _make_fake_worker(calls, fail_next)

        def run(meta, **kwargs):
            return score_stage.run_shard(rr, seed=seed, slice_meta=meta, g0_sha="g" * 64, device=0,
                                         inputs_manifest=inputs_manifest, members_identity=members_identity,
                                         **kwargs)

        slice_meta = {"index": 0, "name": "shard_00", "names": ["a.jpg", "b.jpg"], "paths": paths[:2],
                      "names_sha256": json_names_sha256(["a.jpg", "b.jpg"])}
        result = run(slice_meta)
        details["verified_first"] = result["state"]["state"] == "VERIFIED" and calls["n"] == 1
        shard_dir = rr / "scores" / f"seed{seed}" / "shard_00"
        attempt1 = shard_dir / "attempt1_20261016"

        result2 = run(slice_meta)
        details["valid_reuse_no_recompute"] = result2["reused"] is True and calls["n"] == 1

        # interruption injection: receipt/state persisted as SCORED, process died before
        # promotion (the state write now lands the parent state as SCORED as well)
        receipt = read_json(attempt1 / "shard_receipt_20261016.json")
        receipt["state"] = "SCORED"
        receipt.pop("verified_at_utc", None)
        receipt["receipt_sha256"] = object_sha({k: v for k, v in receipt.items() if k != "receipt_sha256"})
        write_json(attempt1 / "shard_receipt_20261016.json", receipt)
        state = read_json(shard_dir / "state.json")
        state["state"] = "SCORED"
        state["attempts"][0]["status"] = "SCORED"
        write_json(shard_dir / "state.json", state)
        result3 = run(slice_meta)
        details["scored_interruption_recovered"] = (
            result3["reused"] is True and result3["state"]["state"] == "VERIFIED" and calls["n"] == 1)

        # corrupt SCORED cache (wrong receipt identity, valid self-hash): stop + preserve,
        # never an automatic fresh GPU attempt
        receipt = read_json(attempt1 / "shard_receipt_20261016.json")
        receipt["state"] = "SCORED"
        receipt.pop("verified_at_utc", None)
        receipt["identity"] = {**receipt["identity"], "seed": 999, "model_sha256": "0" * 64}
        receipt["receipt_sha256"] = object_sha({k: v for k, v in receipt.items() if k != "receipt_sha256"})
        write_json(attempt1 / "shard_receipt_20261016.json", receipt)
        state = read_json(shard_dir / "state.json")
        state["state"] = "SCORED"
        state["attempts"][0]["status"] = "SCORED"
        write_json(shard_dir / "state.json", state)
        details["corrupt_scored_refused"] = _expect_raises(lambda: run(slice_meta), StateError, label="corrupt_scored")
        state_after = read_json(shard_dir / "state.json")
        details["corrupt_cache_preserved_no_new_attempt"] = (
            state_after["state"] == "STALE" and state_after["attempts"][0]["status"] == "STALE"
            and attempt1.exists() and not (shard_dir / "attempt2_20261016").exists() and calls["n"] == 1)
        details["stale_state_blocks_silent_retry"] = _expect_raises(
            lambda: run(slice_meta), StateError, label="stale_retry")

        # fresh shard: failure preservation + explicit retry
        slice2 = dict(slice_meta, index=1, name="shard_01", names=["c.jpg", "d.jpg"],
                      paths=paths[2:4], names_sha256=json_names_sha256(["c.jpg", "d.jpg"]))
        fail_next["value"] = True
        details["failure_preserved"] = _expect_raises(lambda: run(slice2), StateError, label="failure")
        shard2 = rr / "scores" / f"seed{seed}" / "shard_01"
        state2 = read_json(shard2 / "state.json")
        details["failure_state_recorded"] = (
            state2["state"] == "FAILED" and state2["attempts"][0]["status"] == "FAILED"
            and (shard2 / "attempt1_20261016" / "attempt_failure_20261016.json").exists())
        result4 = run(slice2)
        details["failed_retry_new_attempt"] = (
            result4["state"]["state"] == "VERIFIED" and (shard2 / "attempt1_20261016").exists()
            and (shard2 / "attempt2_20261016").exists() and calls["n"] == 3)

        # RUNNING lock + explicit takeover
        slice3 = dict(slice_meta, index=2, name="shard_02", names=["e.jpg"], paths=paths[4:5],
                      names_sha256=json_names_sha256(["e.jpg"]))
        shard3 = ensure_dir(rr / "scores" / f"seed{seed}" / "shard_02")
        write_json(shard3 / "state.json", {"state": "RUNNING", "attempts": [
            {"dir": "attempt1_20261016", "status": "RUNNING", "started_at_utc": "x"}]})
        details["running_lock_not_preempted"] = _expect_raises(lambda: run(slice3), StateError, label="lock")
        result5 = run(slice3, allow_takeover=True)
        details["explicit_takeover_works"] = result5["state"]["state"] == "VERIFIED" and calls["n"] == 4

        # pre-worker image rehash: tampered bytes refuse with ZERO worker calls
        slice4 = dict(slice_meta, index=3, name="shard_03", names=["f.jpg"], paths=paths[5:6],
                      names_sha256=json_names_sha256(["f.jpg"]))
        original = Path(paths[5]).read_bytes()
        Path(paths[5]).write_bytes(original + b"tampered")
        details["image_change_refused_before_worker"] = _expect_raises(lambda: run(slice4), StateError, label="image")
        shard4 = rr / "scores" / f"seed{seed}" / "shard_03"
        details["image_change_worker_count_zero"] = (
            calls["n"] == 4 and not (shard4 / "state.json").exists())
        Path(paths[5]).write_bytes(original)
        result6 = run(slice4)
        details["image_restored_runs"] = result6["state"]["state"] == "VERIFIED" and calls["n"] == 5
    finally:
        score_stage.run_yn_worker = saved_worker
    details["calls_total"] = calls["n"]
    expected_raises = {"corrupt_scored_refused", "stale_state_blocks_silent_retry", "failure_preserved",
                       "running_lock_not_preempted", "image_change_refused_before_worker"}
    def _ok(key: str, value) -> bool:
        if key == "calls_total":
            return value == 5
        if key in expected_raises:
            return isinstance(value, str) and ("StateError" in value or "InputError" in value)
        return value is True
    _case(results, "recovery_engine_battery", all(_ok(k, v) for k, v in details.items()), details)


def case_receipt_closure_negatives(results: dict, run_root: Path, sandbox: Path) -> None:
    """Blocker C: every malformed receipt/spec/artifact component must be refused by the
    unified validator with the worker count unchanged (no silent recompute)."""
    rr, inputs_manifest = _fixture_run_root(sandbox / "closure_run")
    work = ensure_dir(sandbox / "closure_images")
    paths, members_identity = _fixture_image_members(work, ["g.jpg", "h.jpg"])
    names = ["g.jpg", "h.jpg"]
    seed = 20260721
    calls = {"n": 0}
    saved_worker = score_stage.run_yn_worker
    details: dict = {}
    rejections: dict = {}

    def receipt_mutation(field: str, value):
        def mutate(attempt: Path) -> None:
            receipt = read_json(attempt / "shard_receipt_20261016.json")
            if field.startswith("identity."):
                receipt["identity"] = {**receipt["identity"], field.split(".", 1)[1]: value}
            elif field.startswith("worker_receipt."):
                receipt["worker_receipt"] = {**receipt["worker_receipt"], field.split(".", 1)[1]: value}
            else:
                receipt[field] = value
            receipt["receipt_sha256"] = object_sha({k: v for k, v in receipt.items() if k != "receipt_sha256"})
            write_json(attempt / "shard_receipt_20261016.json", receipt)
        return mutate

    def spec_mutation(fn):
        def mutate(attempt: Path) -> None:
            spec_path = attempt.parent / f"{attempt.name}_spec" / "pack_runner_spec_yn.json"
            spec = read_json(spec_path)
            fn(spec)
            write_json(spec_path, spec)
        return mutate

    def invalid_self_hash(attempt: Path) -> None:
        receipt = read_json(attempt / "shard_receipt_20261016.json")
        receipt["receipt_sha256"] = "invalid"
        write_json(attempt / "shard_receipt_20261016.json", receipt)

    def corrupt_csv(attempt: Path) -> None:
        with (attempt / "scores_raw.csv").open("ab") as handle:
            handle.write(b"\n")

    def remove_worker_log(attempt: Path) -> None:
        (attempt / "score.log").unlink()

    variants = [
        ("wrong_model_sha", receipt_mutation("identity.model_sha256", "0" * 64)),
        ("wrong_seed", receipt_mutation("identity.seed", 999)),
        ("wrong_members_sha", receipt_mutation("identity.members_sha256", "0" * 64)),
        ("wrong_state", receipt_mutation("state", "NOT_VERIFIED")),
        ("invalid_self_hash", invalid_self_hash),
        ("wrong_worker_task", receipt_mutation("worker_receipt.task_id", "F_official:elsewhere:seed1")),
        ("wrong_spec_images", spec_mutation(lambda spec: spec.__setitem__("images", [spec["images"][0]]))),
        ("corrupt_artifact_csv", corrupt_csv),
        ("missing_worker_log", remove_worker_log),
    ]
    try:
        score_stage.run_yn_worker = _make_fake_worker(calls, {"value": False})
        for index, (tag, mutate) in enumerate(variants):
            name = f"shard_{index:02d}"
            slice_meta = {"index": index, "name": name, "names": names, "paths": paths,
                          "names_sha256": json_names_sha256(names)}
            score_stage.run_shard(rr, seed=seed, slice_meta=slice_meta, g0_sha="g" * 64, device=0,
                                  inputs_manifest=inputs_manifest, members_identity=members_identity)
            attempt = rr / "scores" / f"seed{seed}" / name / "attempt1_20261016"
            mutate(attempt)
            before = calls["n"]
            outcome = _expect_raises(
                lambda meta=slice_meta: score_stage.run_shard(
                    rr, seed=seed, slice_meta=meta, g0_sha="g" * 64, device=0,
                    inputs_manifest=inputs_manifest, members_identity=members_identity),
                StateError, label=tag)
            rejections[tag] = outcome
            details[f"{tag}_no_recompute"] = (
                calls["n"] == before and not (attempt.parent / "attempt2_20261016").exists())
            details[f"{tag}_site_preserved"] = attempt.exists()
    finally:
        score_stage.run_yn_worker = saved_worker
    details["variants"] = len(variants)
    details["worker_calls"] = calls["n"]
    bool_keys = [k for k in details if k.endswith(("_no_recompute", "_site_preserved"))]
    ok = (calls["n"] == len(variants) and len(bool_keys) == 2 * len(variants)
          and all(details[k] is True for k in bool_keys)
          and all(isinstance(v, str) and "StateError" in v for v in rejections.values()))
    _case(results, "receipt_closure_negatives", ok, {"rejections": rejections, "details": details})


def case_runtime_preflight_gates(results: dict, run_root: Path, sandbox: Path) -> None:
    """Blocker B: source/pack/protocol/visual/member/env/GPU drift must refuse the formal
    entry with ZERO worker calls; a clean environment proceeds to the first worker."""
    from scripts.f_official_score_reuse_20261016 import preflight as preflight_mod

    pr = ensure_dir(sandbox / "preflight_run")
    inputs = ensure_dir(pr / "inputs")
    engineering = ensure_dir(pr / "engineering")
    release = ensure_dir(pr / "release")
    shutil.copyfile(run_root / "inputs" / "members_20261016.json", inputs / "members_20261016.json")
    members_sha_file = sha256_file(inputs / "members_20261016.json")
    env_path = inputs / "environment_20261016.json"
    write_json(env_path, {"python_executable": "x", "note": "battery fixture"})
    source_path = inputs / "source_binding_20261016.json"
    write_json(source_path, {"note": "battery fixture"})
    comparison_path = engineering / "anchor_comparison_20261016.json"
    comparison = {"pass": True, "note": "battery fixture"}
    comparison["comparison_sha256"] = object_sha(comparison)
    write_json(comparison_path, comparison)
    draft_path = release / "G0_draft_unsigned_20261016.json"
    write_json(draft_path, {"status": "UNSIGNED_DRAFT_BY_EXECUTOR"})
    members_identity = read_json(inputs / "members_20261016.json")
    _, protocol_sha, protocol_obj = load_protocol()
    inputs_manifest = {
        "members_file_sha256": members_sha_file,
        "pack_verify": {"pack_sha256": "p" * 64},
        "visual_bridge": {"sha256": "v" * 64},
        "sealed_inputs": {"pack_manifest": {"sha256": "s" * 64}},
    }
    write_json(inputs / "inputs_manifest_20261016.json", inputs_manifest)
    write_json(pr / "state" / "state_inputs_20261016.json", {"state": "INPUTS_VERIFIED"})
    write_json(pr / "state" / "state_engineering_20261016.json", {"state": "ENGINEERING_VERIFIED"})
    good_g0 = {
        "schema_version": 1,
        "scope": score_stage.G0_SCOPE,
        "reviewer": {"independent": True, "id": "R_battery", "signed_at_utc": "2026-01-01T00:00:00Z"},
        "pass": True,
        "draft_unsigned_sha256": sha256_file(draft_path),
        "bindings": {
            "protocol_file_sha256": protocol_sha,
            "protocol_object_sha256": protocol_obj,
            "pack_logical_sha256": "p" * 64,
            "members_sha256": members_identity["members_sha256"],
            "members_file_sha256": members_sha_file,
            "visual_csv_sha256": "v" * 64,
            "environment_sha256": sha256_file(env_path),
            "source_binding_sha256": sha256_file(source_path),
        },
        "approved": {"worker_batch": 16, "automatic_fallback": False},
        "anchor": {"pass": True, "comparison_sha256": sha256_file(comparison_path)},
        "evidence": {},
    }
    g0_path = pr / "g0_good.json"
    write_json(g0_path, good_g0)

    saved_checks = {name: getattr(preflight_mod, f"{name}_check") for name in preflight_mod.PREFLIGHT_CHECKS}
    saved_worker = score_stage.run_yn_worker
    calls = {"n": 0}

    def fake_worker(*args, **kwargs):
        calls["n"] += 1
        raise StateError("battery: stop after the gate let the worker through")

    def pass_check(run_root_, inputs_manifest_):
        return {"ok": True, "detail": "battery pass-through"}

    details: dict = {}
    try:
        for name in saved_checks:
            setattr(preflight_mod, f"{name}_check", pass_check)
        score_stage.run_yn_worker = fake_worker
        try:
            score_stage.run_score(pr, g0_path=g0_path, device=0)
            details["clean_reaches_worker"] = "no error (unexpected)"
        except StateError as exc:
            details["clean_reaches_worker"] = ("battery: stop" in str(exc)) and calls["n"] == 1
        calls_before = calls["n"]
        for name in preflight_mod.PREFLIGHT_CHECKS:
            def failing(run_root_, inputs_manifest_, _name=name):
                return {"ok": False, "detail": f"battery negative: {_name} drift"}
            setattr(preflight_mod, f"{name}_check", failing)
            try:
                score_stage.run_score(pr, g0_path=g0_path, device=0)
                details[name] = "no error (unexpected)"
            except StateError as exc:
                details[name] = f"refused: {str(exc)[:150]}"
            setattr(preflight_mod, f"{name}_check", pass_check)
        details["no_worker_on_refusals"] = calls["n"] == calls_before
    finally:
        for name, fn in saved_checks.items():
            setattr(preflight_mod, f"{name}_check", fn)
        score_stage.run_yn_worker = saved_worker
    check_names = set(preflight_mod.PREFLIGHT_CHECKS)
    ok = (details.get("clean_reaches_worker") is True
          and details.get("no_worker_on_refusals") is True
          and all(isinstance(v, str) and v.startswith("refused")
                  for k, v in details.items() if k in check_names))
    _case(results, "runtime_preflight_gates", ok, details)


def case_pixel_fixtures(results: dict, run_root: Path, sandbox: Path) -> None:
    from PIL import Image, ImageOps

    work = ensure_dir(sandbox / "fixtures")
    fixtures = {}
    Image.new("L", (16, 10), 128).save(work / "gray.jpg", quality=90)
    fixtures["gray.jpg"] = work / "gray.jpg"
    Image.new("RGB", (64, 32), (200, 30, 30)).save(work / "landscape.jpg", quality=90)
    fixtures["landscape.jpg"] = work / "landscape.jpg"
    Image.new("RGB", (3, 2), (10, 200, 10)).save(work / "tiny.jpg", quality=95)
    fixtures["tiny.jpg"] = work / "tiny.jpg"
    exif_base = Image.new("RGB", (12, 8), (30, 30, 200))
    exif = exif_base.getexif()
    exif[274] = 6  # rotate 270 (dimensions swap when transposed)
    exif_base.save(work / "exif_rot.jpg", quality=95, exif=exif)
    fixtures["exif_rot.jpg"] = work / "exif_rot.jpg"

    paths = [str(p) for p in fixtures.values()]
    outcome = pack_io.pixel_fingerprints(sandbox, paths, label="fixtures")
    table = {row["file_name"]: row for row in outcome["receipt"]["table"]}

    import numpy as np
    mismatches = []
    exif_orientation_ok = False
    for name, path in fixtures.items():
        with Image.open(path) as raw:
            raw_size = raw.size
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source)
            image.load()
            array = np.asarray(image)
            fingerprint = __import__("hashlib").sha256(
                (f"{array.shape}|{array.dtype}|".encode() + array.tobytes())).hexdigest()
        if table[name]["decoded_pixel_sha256"] != fingerprint:
            mismatches.append(name)
        if name == "exif_rot.jpg":
            exif_orientation_ok = (table[name]["width"], table[name]["height"]) == (raw_size[1], raw_size[0])
    helper_dims_ok = (table["landscape.jpg"]["width"], table["landscape.jpg"]["height"]) == (64, 32) \
        and (table["gray.jpg"]["width"], table["gray.jpg"]["height"]) == (16, 10)
    _case(results, "pixel_fixture_battery", not mismatches and exif_orientation_ok and helper_dims_ok
          and outcome["receipt"]["pass"] is True,
          {"mismatches": mismatches, "exif_orientation_applied": exif_orientation_ok, "dims": helper_dims_ok})


def run_all(run_root: Path, out_path: Path) -> dict:
    run_root = Path(run_root)
    sandbox = ensure_dir(run_root / "inputs" / "battery_work_20261016")
    results: dict = {}
    case_threshold_boundary(results)
    case_plain_sum_arithmetic(results)
    case_members_identity(results, run_root)
    case_bridge_guards(results, run_root, sandbox)
    case_json_negative_battery(results, run_root, sandbox)
    case_anchor_gate_logic(results)
    case_protocol_mutations(results)
    case_canonical_protocol_path(results)
    case_gpu_apps_classifier(results)
    case_g0_guards(results, run_root, sandbox)
    case_recovery_engine(results, run_root, sandbox)
    case_receipt_closure_negatives(results, run_root, sandbox)
    case_runtime_preflight_gates(results, run_root, sandbox)
    case_pixel_fixtures(results, run_root, sandbox)

    all_pass = all(entry["pass"] for entry in results.values())
    receipt = {
        "schema_version": 1,
        "scope": f"{SCOPE}_cpu_battery",
        "created_at_utc": utc_now(),
        "run_root": str(run_root),
        "pass": all_pass,
        "cases": results,
    }
    write_json(Path(out_path), receipt)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    receipt = run_all(Path(args.run_root), Path(args.out))
    print(f"battery pass={receipt['pass']} cases={len(receipt['cases'])}")
    return 0 if receipt["pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
