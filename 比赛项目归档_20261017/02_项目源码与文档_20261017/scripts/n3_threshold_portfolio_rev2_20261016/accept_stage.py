"""P3 acceptance stage: independent recomputation evidence + strict validator battery.

``accept --independent`` never signs G1 itself: it produces per-candidate evidence with
``PENDING_INDEPENDENT_REVIEW_SIGNOFF`` for the designated reviewer (a different agent),
who then writes ``acceptance/G1_signoff_20261016.json``.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from .common import (
    PROTOCOL_PATH,
    PYTHON_EXE,
    SCOPE,
    SUBMISSION_ORDER,
    THRESHOLD_DECIMALS,
    InputError,
    StateError,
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
from .protocol_io import load_protocol
from .score_stage import build_current_identities, validate_release

G1_SCOPE = f"{SCOPE}_G1_signoff"


def _accepted_negative_battery(acceptance_dir: Path, member_names: list[str]) -> dict:
    """The validator must reject every malformed map; a batch of deliberate defeats."""
    import sys

    project_root = str(Path(__file__).resolve().parents[2])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    from scripts.school_selection.official_json import (
        SubmissionError,
        read_submission,
        validate_submission,
    )

    battery_dir = ensure_dir(acceptance_dir / "negative_battery_20261016")
    base_path = Path(__file__).resolve().parent / ".." / ".." / ".."
    sample = {name: 1 if i % 3 else 0 for i, name in enumerate(member_names)}
    small_names = member_names[:8]
    if len(small_names) < 2:
        raise InputError("negative battery needs at least two expected members")

    results = {}

    def _case(name: str, payload_text: str, expected_to_fail: bool) -> None:
        path = battery_dir / f"{name}.json"
        if not path.exists():
            path.write_text(payload_text, encoding="utf-8")
        try:
            document = read_submission(path)
            validate_submission(document, small_names)
            outcome = "accepted"
            rejection_reason = None
        except (SubmissionError, ValueError) as exc:
            outcome = f"rejected: {type(exc).__name__}"
            rejection_reason = str(exc)
        results[name] = {"expected_to_fail": expected_to_fail, "outcome": outcome,
                         "rejection_reason": rejection_reason,
                         "pass": bool(expected_to_fail) == outcome.startswith("rejected")}

    # small strict-shape fixtures use a reduced expected list for speed but full strictness
    small = {name: sample[name] for name in small_names}
    _case("missing_key", json.dumps({k: v for k, v in list(small.items())[:-1]}), True)
    _case("extra_key", json.dumps({**small, "zz_not_a_member.jpg": 0}), True)
    _case("value_two", json.dumps({**small, small_names[0]: 2}), True)
    _case("value_float", json.dumps({**small, small_names[0]: 1.0}), True)
    _case("value_bool", json.dumps({**small, small_names[0]: True}), True)
    _case("value_string", json.dumps({**small, small_names[0]: "1"}), True)
    duplicate_text = "{" + ",".join(f'"{name}": 0' for name in small_names) + f',"{small_names[0]}": 1}}'
    _case("duplicate_key", duplicate_text, True)
    _case("valid_control", json.dumps(small), False)

    passes = all(item["pass"] for item in results.values())
    receipt = {"cases": results, "pass": passes}
    write_json(battery_dir / "receipt.json", receipt)
    return receipt


def run_accept(run_root: Path, *, independent: bool, release_path: Path | None = None) -> dict:
    if not independent:
        raise StateError("accept requires --independent (separate implementation, no self-signed G1)")
    run_root = Path(run_root)
    members_identity, _ = load_members(run_root)
    member_names = [rec["file_name"] for rec in members_identity["records"]]
    acceptance_dir = ensure_dir(run_root / "acceptance")

    # stage chain
    candidates_state = read_json(run_root / "state" / "state_candidates_20261016.json")
    if candidates_state.get("state") != "DERIVED":
        raise StateError("candidates stage is not DERIVED")
    merged_state = read_json(run_root / "state" / "state_merged_20261016.json")
    if merged_state.get("state") != "VERIFIED":
        raise StateError("merged stage is not VERIFIED")

    # G0 release must exist and still validate (identity continuity)
    release_file = Path(release_path or (run_root / "release" / "engineering_release_rev2_20261016.json"))
    if not release_file.is_file():
        raise InputError(f"engineering release missing: {release_file}")
    validation = validate_release(run_root, release_file, members_identity)
    identities = validation["identities"]
    release_sha = validation["release_sha256"]

    # identity continuity across every shard receipt
    from .common import read_jsonl

    shard_identity_hashes = set()
    shard_count = 0
    for seed_dir in sorted((run_root / "scores").glob("seed*")):
        for shard_dir in sorted(seed_dir.glob("shard_*")):
            receipt = read_json(shard_dir / "shard_receipt_20261016.json")
            if receipt.get("state") != "VERIFIED":
                raise StateError(f"shard not VERIFIED during acceptance: {shard_dir}")
            identity = receipt["identity"]
            for key in ("protocol_sha256", "source_sha256", "environment_sha256", "input_members_sha256", "precision_profile", "global_same_shapes", "configured_microbatch"):
                expected = {
                    "protocol_sha256": identities["protocol_object_sha256"],
                    "source_sha256": identities["source_release_sha256"],
                    "environment_sha256": identities["environment_sha256"],
                    "input_members_sha256": identities["input_members_sha256"],
                    "precision_profile": identities["precision_profile"],
                    "global_same_shapes": identities["global_same_shapes"],
                    "configured_microbatch": validation["microbatch"],
                }[key]
                if identity.get(key) != expected:
                    raise StateError(f"identity continuity failure ({key}) at {shard_dir}")
            shard_identity_hashes.add(object_sha(identity))
            shard_count += 1
    if shard_count != 33:
        raise StateError(f"expected 33 shards, found {shard_count}")

    # independent recomputation in a clean subprocess
    recompute_output = acceptance_dir / "independent_recompute_20261016.json"
    recompute_run = run_logged(
        [
            str(PYTHON_EXE), str(Path(__file__).resolve().parent / "independent_recompute.py"),
            "--run-root", str(run_root),
            "--protocol", str(PROTOCOL_PATH),
            "--output", str(recompute_output),
        ],
        cwd=acceptance_dir,
        log_path=run_root / "logs" / "independent_recompute.log",
    )
    if recompute_run["exit_code"] != 0 or not recompute_output.is_file():
        raise StateError(f"independent recompute failed: {recompute_run}")
    recompute = read_json(recompute_output)
    if recompute.get("pass") is not True:
        raise StateError("independent recompute did not pass")

    negative = _accepted_negative_battery(acceptance_dir, member_names)
    if not negative["pass"]:
        raise StateError("strict-validator negative battery failed")

    derive_receipt = read_json(run_root / "candidates" / "derive_receipt_20261016.json")
    per_candidate = {}
    for candidate_id in SUBMISSION_ORDER:
        json_path = run_root / "candidates" / candidate_id / f"{candidate_id}_20261016.json"
        derive_entry = derive_receipt["candidates"][candidate_id]
        if sha256_file(json_path) != derive_entry["json_sha256"]:
            raise StateError(f"candidate json sha drift: {candidate_id}")
        independent_entry = recompute["candidates"][candidate_id]
        if independent_entry["json_sha256"] != derive_entry["json_sha256"]:
            raise StateError(f"independent recompute saw a different json: {candidate_id}")
        if independent_entry["positive"] != derive_entry["positive"]:
            raise StateError(f"positive count disagreement for {candidate_id}")
        receipt = {
            "schema_version": 1,
            "scope": f"{SCOPE}_acceptance_{candidate_id}",
            "candidate": candidate_id,
            "created_at_utc": utc_now(),
            "decision": "PENDING_INDEPENDENT_REVIEW_SIGNOFF",
            "json": str(json_path),
            "json_sha256": derive_entry["json_sha256"],
            "members": independent_entry["members"],
            "positive": independent_entry["positive"],
            "threshold_decimal": THRESHOLD_DECIMALS[candidate_id],
            "independent_recompute_receipt": str(recompute_output),
            "independent_recompute_receipt_sha256": sha256_file(recompute_output),
            "checks": {
                "independent_recompute_separate_implementation": True,
                "label_mismatches": independent_entry["label_mismatches_vs_independent_recompute"],
                "nesting_pass": recompute["nesting"]["pass"],
                "strict_validator_negative_battery_pass": negative["pass"],
                "identity_continuity_shards": shard_count,
                "release_sha256": release_sha,
            },
        }
        receipt["receipt_sha256"] = object_sha(receipt)
        per_candidate[candidate_id] = receipt
        write_json(acceptance_dir / f"acceptance_{candidate_id}_20261016.json", receipt)

    aggregate = {
        "schema_version": 1,
        "scope": f"{SCOPE}_acceptance_evidence",
        "created_at_utc": utc_now(),
        "state": "ACCEPTED_EVIDENCE_COMPLETE",
        "decision": "PENDING_INDEPENDENT_REVIEW_SIGNOFF",
        "reviewer_instructions": [
            "This session/designated reviewer must re-check the evidence and write acceptance/G1_signoff_rev2_20261016.json.",
            "The executor cannot sign G1 for this run.",
        ],
        "candidates": {key: {"json_sha256": value["json_sha256"], "positive": value["positive"],
                             "acceptance_receipt_sha256": value["receipt_sha256"]} for key, value in per_candidate.items()},
        "independent_recompute_sha256": sha256_file(recompute_output),
        "negative_battery_sha256": sha256_file(acceptance_dir / "negative_battery_20261016" / "receipt.json"),
        "release_sha256": release_sha,
    }
    aggregate["aggregate_sha256"] = object_sha(aggregate)
    write_json(acceptance_dir / "g1_evidence_20261016.json", aggregate)
    write_stage_state(run_root, "candidates", "ACCEPTED_EVIDENCE_COMPLETE", {
        "g1_evidence_sha256": aggregate["aggregate_sha256"],
        "candidates": {key: value["json_sha256"] for key, value in per_candidate.items()},
    })
    return aggregate


def validate_g1_signoff(run_root: Path) -> dict:
    """Used by the package stage: verify the reviewer's per-candidate G1 decisions."""
    run_root = Path(run_root)
    acceptance_dir = run_root / "acceptance"
    evidence = read_json(acceptance_dir / "g1_evidence_20261016.json")
    signoff_path = acceptance_dir / "G1_signoff_rev2_20261016.json"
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
    decisions = signoff.get("decisions", {})
    for candidate_id in SUBMISSION_ORDER:
        decision = decisions.get(candidate_id, {})
        if decision.get("decision") != "ACCEPT_FOR_SUBMISSION":
            raise StateError(f"candidate {candidate_id} not accepted for submission")
        expected = evidence["candidates"][candidate_id]
        if decision.get("json_sha256") != expected["json_sha256"]:
            raise StateError(f"G1 signoff json sha mismatch for {candidate_id}")
        if decision.get("acceptance_receipt_sha256") != expected["acceptance_receipt_sha256"]:
            raise StateError(f"G1 signoff acceptance receipt mismatch for {candidate_id}")
    return {"signoff": signoff, "signoff_sha256": sha256_file(signoff_path), "evidence": evidence}
