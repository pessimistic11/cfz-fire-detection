"""P3 acceptance stage: independent recomputation + strict-validator battery + G1 evidence.

``accept --independent`` never signs G1 itself: it produces per-candidate evidence with
``PENDING_INDEPENDENT_REVIEW_SIGNOFF`` for a different reviewer, who writes
``acceptance/G1_F_official_20261016.json``. The JSON negative battery uses fixtures built
from the FULL frozen 5313-member list, so a type-gate rejection can never be masked by a
missing-member rejection; a valid positive control must pass.
"""
from __future__ import annotations

import json
from pathlib import Path

from .common import (
    PYTHON_EXE,
    SCOPE,
    SEEDS,
    StateError,
    YN_MODELS,
    ensure_dir,
    object_sha,
    read_json,
    run_logged,
    sha256_file,
    utc_now,
    write_json,
    write_stage_state,
)
from .prepare_stage import load_members
from .score_stage import (_shard_identity, _validate_shard_attempt, load_plan_slices, validate_g0)

G1_SCOPE = f"{SCOPE}_G1_signoff"
CANDIDATE_ID = "F_official"
G1_RELATIVE = Path("acceptance") / "G1_F_official_20261016.json"


def _negative_battery(acceptance_dir: Path, member_names: list[str]) -> dict:
    """Every malformed map must be rejected by the official strict validator itself."""
    import sys

    project_root = str(Path(__file__).resolve().parents[2])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    from scripts.school_selection.official_json import SubmissionError, read_submission, validate_submission

    battery_dir = ensure_dir(acceptance_dir / "negative_battery_20261016")
    if len(member_names) != 5313:
        raise StateError("negative battery requires the full frozen member list")
    sample = {name: (1 if i % 3 else 0) for i, name in enumerate(member_names)}
    results = {}

    def _case(name: str, payload_text: str, expected_to_fail: bool) -> None:
        path = battery_dir / f"{name}.json"
        if not path.exists():
            path.write_text(payload_text, encoding="utf-8")
        try:
            document = read_submission(path)
            validate_submission(document, member_names)
            outcome = "accepted"
            rejection_reason = None
        except (SubmissionError, ValueError) as exc:
            outcome = f"rejected: {type(exc).__name__}"
            rejection_reason = str(exc)
        results[name] = {
            "expected_to_fail": expected_to_fail,
            "outcome": outcome,
            "rejection_reason": rejection_reason,
            "type_gate": ("value" in (rejection_reason or "")) or ("integer" in (rejection_reason or "")),
            "pass": bool(expected_to_fail) == outcome.startswith("rejected"),
        }

    items = list(sample.items())
    _case("missing_key", json.dumps(dict(items[:-1])), True)
    _case("extra_key", json.dumps({**sample, "zz_not_a_member.jpg": 0}), True)
    _case("value_two", json.dumps({**sample, member_names[0]: 2}), True)
    _case("value_float", json.dumps({**sample, member_names[0]: 1.0}), True)
    _case("value_bool", json.dumps({**sample, member_names[0]: True}), True)
    _case("value_string", json.dumps({**sample, member_names[0]: "1"}), True)
    duplicate_text = "{" + ",".join(f'"{name}": 0' for name in member_names) + f',"{member_names[0]}": 1}}'
    _case("duplicate_key", duplicate_text, True)
    _case("nan_value", "{" + ",".join(f'"{n}": 0' for n in member_names[:-1]) + f',"{member_names[-1]}": NaN}}', True)
    _case("valid_control", json.dumps(sample), False)

    for name in ("value_float", "value_bool"):
        entry = results[name]
        if entry["outcome"] != "accepted" and not entry["type_gate"] and "duplicate" not in (entry["rejection_reason"] or ""):
            entry["pass"] = False
            entry["note"] = "rejection must come from the value type gate, not from membership"

    passes = all(item["pass"] for item in results.values())
    receipt = {"cases": results, "pass": passes, "member_list": len(member_names)}
    write_json(battery_dir / "receipt.json", receipt)
    return receipt


def run_accept(run_root: Path, *, independent: bool, g0_path: Path | None = None) -> dict:
    if not independent:
        raise StateError("accept requires --independent (separate review; the executor cannot self-sign G1)")
    run_root = Path(run_root)
    candidates_state = read_json(run_root / "state" / "state_candidates_20261016.json")
    if candidates_state.get("state") != "DERIVED":
        raise StateError("candidates stage is not DERIVED")
    merged_state = read_json(run_root / "state" / "state_merged_20261016.json")
    if merged_state.get("state") != "VERIFIED":
        raise StateError("merged stage is not VERIFIED")

    g0_file = Path(g0_path) if g0_path else (run_root / "release" / "G0_F_official_20261016.json")
    validation = validate_g0(run_root, g0_file)
    g0_sha = validation["g0_sha256"]

    members_identity, _ = load_members(run_root)
    member_names = [rec["file_name"] for rec in members_identity["records"]]
    acceptance_dir = ensure_dir(run_root / "acceptance")

    # full identity continuity across every shard, re-anchored against the SIGNED G0 and
    # the live inputs, through the unified artifact-identity validator (blocker C)
    inputs_manifest = validation["inputs_manifest"]
    plan_slices = {meta["name"]: meta for meta in load_plan_slices(run_root)}
    shard_count = 0
    identity_hashes = set()
    for seed_dir in sorted((run_root / "scores").glob("seed*")):
        seed = int(seed_dir.name[4:])
        model = next(m for m in YN_MODELS if m["seed"] == seed)
        for shard_dir in sorted(seed_dir.glob("shard_*")):
            meta = plan_slices[shard_dir.name]
            state = read_json(shard_dir / "state.json")
            if state.get("state") != "VERIFIED":
                raise StateError(f"shard not VERIFIED during acceptance: {shard_dir}")
            attempts = [a for a in state["attempts"] if a.get("status") == "VERIFIED"]
            if len(attempts) != 1:
                raise StateError(f"shard verified-attempt ambiguity during acceptance: {shard_dir}")
            identity_expected = _shard_identity(
                run_root, seed=seed, slice_meta=meta, g0=None, model_sha=model["sha256"],
                inputs_manifest=inputs_manifest, members_identity=members_identity, g0_sha=g0_sha)
            if state.get("identity") != identity_expected:
                raise StateError(f"shard identity drift vs the signed G0 / live inputs: {shard_dir}")
            validated = _validate_shard_attempt(shard_dir, attempts[0], slice_meta=meta,
                                                identity_expected=identity_expected, mode="verified")
            identity_hashes.add(object_sha(validated["receipt"]["identity"]))
            shard_count += 1
    if shard_count != 33:
        raise StateError(f"expected 33 shards, found {shard_count}")

    recompute_output = acceptance_dir / "independent_recompute_20261016.json"
    recompute_run = run_logged(
        [str(PYTHON_EXE), str(Path(__file__).resolve().parent / "independent_recompute.py"),
         "--run-root", str(run_root), "--out", str(recompute_output)],
        cwd=acceptance_dir,
        log_path=run_root / "logs" / "independent_recompute.log",
        pythonpath=str(Path(__file__).resolve().parents[1]),
    )
    if recompute_run["exit_code"] != 0 or not recompute_output.is_file():
        raise StateError(f"independent recompute failed: {recompute_run}")
    recompute = read_json(recompute_output)
    if recompute.get("pass") is not True:
        raise StateError("independent recompute did not pass")

    negative = _negative_battery(acceptance_dir, member_names)
    if not negative["pass"]:
        raise StateError("strict-validator negative battery failed")

    derive_receipt = read_json(run_root / "candidates" / "derive_receipt_20261016.json")
    json_path = run_root / "candidates" / f"{CANDIDATE_ID}_20261016.json"
    if sha256_file(json_path) != derive_receipt["json_sha256"]:
        raise StateError("candidate json sha drift")
    if recompute["candidate_json_sha256"] != derive_receipt["json_sha256"]:
        raise StateError("independent recompute saw a different json")
    if recompute["positive"] != derive_receipt["positive"]:
        raise StateError("positive count disagreement")

    receipt = {
        "schema_version": 1,
        "scope": f"{SCOPE}_acceptance_{CANDIDATE_ID}",
        "candidate": CANDIDATE_ID,
        "created_at_utc": utc_now(),
        "decision": "PENDING_INDEPENDENT_REVIEW_SIGNOFF",
        "json": str(json_path),
        "json_sha256": derive_receipt["json_sha256"],
        "members": recompute["members"],
        "positive": recompute["positive"],
        "threshold_decimal": derive_receipt["threshold_decimal"],
        "independent_recompute_receipt": str(recompute_output),
        "independent_recompute_receipt_sha256": sha256_file(recompute_output),
        "checks": {
            "independent_recompute_separate_implementation": True,
            "label_mismatches": recompute["label_mismatches_vs_candidate"],
            "strict_validator_negative_battery_pass": negative["pass"],
            "valid_positive_control_pass": negative["cases"]["valid_control"]["pass"],
            "identity_continuity_shards": shard_count,
            "shard_identities": len(identity_hashes),
            "g0_sha256": g0_sha,
        },
    }
    receipt["receipt_sha256"] = object_sha(receipt)
    write_json(acceptance_dir / f"acceptance_{CANDIDATE_ID}_20261016.json", receipt)

    aggregate = {
        "schema_version": 1,
        "scope": f"{SCOPE}_acceptance_evidence",
        "created_at_utc": utc_now(),
        "state": "ACCEPTED_EVIDENCE_COMPLETE",
        "decision": "PENDING_INDEPENDENT_REVIEW_SIGNOFF",
        "reviewer_instructions": [
            "The designated reviewer must re-check the evidence and write acceptance/G1_F_official_20261016.json.",
            "The executor cannot sign G1 for this run.",
        ],
        "candidate": {c: {"json_sha256": receipt["json_sha256"], "positive": receipt["positive"],
                          "acceptance_receipt_sha256": receipt["receipt_sha256"]} for c in [CANDIDATE_ID]},
        "independent_recompute_sha256": sha256_file(recompute_output),
        "negative_battery_sha256": sha256_file(acceptance_dir / "negative_battery_20261016" / "receipt.json"),
        "g0_sha256": g0_sha,
    }
    aggregate["aggregate_sha256"] = object_sha(aggregate)
    write_json(acceptance_dir / "g1_evidence_20261016.json", aggregate)
    write_stage_state(run_root, "candidates", "ACCEPTED_EVIDENCE_COMPLETE",
                      {"g1_evidence_sha256": aggregate["aggregate_sha256"],
                       "json_sha256": receipt["json_sha256"]})
    return aggregate


def validate_g1_signoff(run_root: Path, g1_path: Path | None = None) -> dict:
    run_root = Path(run_root)
    acceptance_dir = run_root / "acceptance"
    evidence = read_json(acceptance_dir / "g1_evidence_20261016.json")
    signoff_path = Path(g1_path) if g1_path else (acceptance_dir / "G1_F_official_20261016.json")
    if not signoff_path.is_file():
        raise StateError("G1 signoff missing; the reviewer must sign before packaging")
    signoff = read_json(signoff_path)
    if signoff.get("scope") != G1_SCOPE:
        raise StateError("G1 signoff scope mismatch")
    reviewer = signoff.get("reviewer", {})
    if reviewer.get("independent") is not True or not reviewer.get("id") or not reviewer.get("signed_at_utc"):
        raise StateError("G1 reviewer block invalid or not independent")
    if signoff.get("pass") is not True:
        raise StateError("G1 signoff is not passing")
    decision = (signoff.get("decisions") or {}).get(CANDIDATE_ID, {})
    if decision.get("decision") != "ACCEPT_FOR_SUBMISSION":
        raise StateError("candidate not accepted for submission")
    expected = evidence["candidate"][CANDIDATE_ID]
    if decision.get("json_sha256") != expected["json_sha256"]:
        raise StateError("G1 signoff json sha mismatch")
    if decision.get("acceptance_receipt_sha256") != expected["acceptance_receipt_sha256"]:
        raise StateError("G1 signoff acceptance receipt mismatch")
    return {"signoff": signoff, "signoff_sha256": sha256_file(signoff_path), "evidence": evidence}
