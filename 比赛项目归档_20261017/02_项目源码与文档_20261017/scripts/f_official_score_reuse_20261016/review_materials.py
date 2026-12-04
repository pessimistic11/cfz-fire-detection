"""Review material drafts: unsigned G0 for the coordinator, and the G1 draft.

The executor only ever writes drafts; the signed G0/G1 documents are produced by the
designated reviewer. A signed G0 must bind this draft's sha, must carry an independent
reviewer block, and the executor must never set ``pass`` itself.

Signing format (blocker A, 2026-10-16): the draft carries the comparison evidence under
TWO explicitly named fields -- ``comparison_file_sha256`` (sha256 of the comparison JSON
file bytes) and ``comparison_object_sha256`` (the canonical object sha stored inside the
comparison document).  The signoff's ``anchor.comparison_sha256`` must bind the FILE sha
(that is exactly what ``score_stage.validate_g0`` checks); the object sha is retained as
``anchor.comparison_object_sha256`` and re-verified by the validator when present.
``signoff_anchor_from_draft`` is the single mechanical conversion, and
``run_g0_signing_fixture_check`` proves the real draft converts to an accepted signoff
(fixtures live only in a TemporaryDirectory, never under release/).
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from .common import (
    PACK_DIR,
    SCOPE,
    InputError,
    StateError,
    object_sha,
    read_json,
    sha256_file,
    utc_now,
    write_json,
    write_stage_state,
)
from .score_stage import G0_SCOPE, validate_g0

G0_DRAFT_RELATIVE = Path("release") / "G0_draft_unsigned_20261016.json"


def _evidence_entry(run_root: Path, relative: str) -> dict:
    path = Path(run_root) / relative
    if not path.is_file():
        raise InputError(f"evidence file missing for G0 draft: {path}")
    return {"path": relative.replace("\\", "/"), "sha256": sha256_file(path)}


def signoff_anchor_from_draft(draft: dict) -> dict:
    """Mechanical draft -> signoff anchor conversion (the single documented mapping).

    ``anchor.comparison_sha256`` in the signoff binds the comparison FILE sha256 (what
    the validator compares against); the object sha is retained as
    ``anchor.comparison_object_sha256``.
    """
    anchor = draft["anchor"]
    return {
        "pass": anchor["pass"],
        "comparison_sha256": anchor["comparison_file_sha256"],
        "comparison_object_sha256": anchor["comparison_object_sha256"],
        "a31": anchor["a31"],
        "b17": anchor["b17"],
        "gates": anchor["gates"],
    }


def write_g0_draft(run_root: Path) -> dict:
    run_root = Path(run_root)
    inputs_manifest = read_json(run_root / "inputs" / "inputs_manifest_20261016.json")
    comparison_path = run_root / "engineering" / "anchor_comparison_20261016.json"
    comparison = read_json(comparison_path)
    comparison_file_sha = sha256_file(comparison_path)
    comparison_object_sha = object_sha({k: v for k, v in comparison.items() if k != "comparison_sha256"})
    if str(comparison.get("comparison_sha256")) != comparison_object_sha:
        raise InputError("anchor comparison object sha self-check failed")

    evidence_files = [
        "inputs/inputs_manifest_20261016.json",
        "inputs/prepare_receipt_20261016.json",
        "inputs/pack_verify_20261016.json",
        "inputs/source_binding_20261016.json",
        "inputs/environment_20261016.json",
        "inputs/cpu_battery_receipt_20261016.json",
        "inputs/visual_reuse_bridge_20261016.json",
        "inputs/verify_inputs_receipt_20261016.json",
        "inputs/source_diff_bridge_20261016.json",
        "inputs/a31_images_20261016.json",
        "inputs/b17_images_20261016.json",
        "engineering/anchor_comparison_20261016.json",
        "engineering/a31_anchor_receipt_20261016.json",
        "engineering/b17_anchor_receipt_20261016.json",
        "engineering/verify_engineering_receipt_20261016.json",
        "engineering/gpu_preflight_20261016.json",
        "engineering/gpu_preflight_prior_anchor_20261016.json",
    ]
    evidence = {name: _evidence_entry(run_root, name) for name in evidence_files}

    draft = {
        "schema_version": 1,
        "scope": G0_SCOPE,
        "status": "UNSIGNED_DRAFT_BY_EXECUTOR",
        "created_at_utc": utc_now(),
        "run_root": str(run_root),
        "candidate": "F_official",
        "bindings": {
            "protocol_file_sha256": inputs_manifest["protocol"]["file_sha256"],
            "protocol_object_sha256": inputs_manifest["protocol"]["object_sha256"],
            "pack_logical_sha256": inputs_manifest["pack_verify"]["pack_sha256"],
            "members_sha256": inputs_manifest["members_sha256"],
            "members_file_sha256": inputs_manifest["members_file_sha256"],
            "visual_csv_sha256": inputs_manifest["visual_bridge"]["sha256"],
            "environment_sha256": sha256_file(run_root / "inputs" / "environment_20261016.json"),
            "source_binding_sha256": sha256_file(run_root / "inputs" / "source_binding_20261016.json"),
        },
        "approved": {"worker_batch": 16, "automatic_fallback": False,
                     "note": "approve or reject after independent check of the anchor evidence"},
        "anchor": {
            "pass": comparison["pass"],
            "comparison_file_sha256": comparison_file_sha,
            "comparison_object_sha256": comparison_object_sha,
            "sha_field_guide": {
                "comparison_file_sha256": (
                    "sha256 of the comparison JSON file bytes. The signoff's "
                    "anchor.comparison_sha256 MUST bind THIS value -- it is what "
                    "score_stage.validate_g0 compares against the file on disk."),
                "comparison_object_sha256": (
                    "canonical object sha stored inside the comparison document. Retain it "
                    "as anchor.comparison_object_sha256 in the signoff; the validator "
                    "re-verifies it when present but only the file-sha field is required."),
                "mapping": (
                    "signoff.anchor.comparison_sha256 = draft.anchor.comparison_file_sha256; "
                    "signoff.anchor.comparison_object_sha256 = draft.anchor.comparison_object_sha256 "
                    "(implemented by review_materials.signoff_anchor_from_draft)."),
            },
            "a31": comparison["a31"], "b17": comparison["b17"],
            "gates": comparison["gates"],
        },
        "pack": {
            "path": str(PACK_DIR),
            "logical_sha256": inputs_manifest["pack_verify"]["pack_sha256"],
            "manifest_sha256": inputs_manifest["sealed_inputs"]["pack_manifest"]["sha256"],
            "final_yn_seeds": inputs_manifest["pack_verify"]["final_yn_seeds"],
            "threshold_repr": inputs_manifest["pack_verify"]["threshold_repr"],
            "member_count": inputs_manifest["pack_verify"]["member_count"],
            "module_files": inputs_manifest["pack_verify"]["module_files"],
        },
        "evidence": evidence,
        "unsigned_note": (
            "This draft was produced by the executor. The designated reviewer must independently "
            "re-check the evidence, then write release/G0_F_official_20261016.json carrying the "
            "reviewer block, pass=true, and draft_unsigned_sha256 bound to this file. For the "
            "anchor block, copy comparison_file_sha256 into anchor.comparison_sha256 and keep "
            "comparison_object_sha256 as anchor.comparison_object_sha256 (see signoff mapping in "
            "anchor.sha_field_guide). The executor never sets pass or signs."),
    }
    draft_path = run_root / G0_DRAFT_RELATIVE
    if draft_path.exists():
        raise InputError(f"G0 draft already exists: {draft_path}")
    write_json(draft_path, draft, refuse_existing=True)
    fixture_check = run_g0_signing_fixture_check(run_root, draft_path)
    write_stage_state(run_root, "review", "G0_DRAFT_WRITTEN",
                      {"draft": str(draft_path), "draft_sha256": sha256_file(draft_path),
                       "signing_fixture_check_sha256": fixture_check["receipt_sha256"]})
    return {"draft": str(draft_path), "draft_sha256": sha256_file(draft_path),
            "signing_fixture_check": str(run_root / "engineering" / "g0_signing_fixture_check_20261016.json"),
            "signing_fixture_check_pass": fixture_check["pass"]}


def run_g0_signing_fixture_check(run_root: Path, draft_path: Path) -> dict:
    """CPU positive/negative battery over the REAL draft's signing conversion (blocker A).

    Positive: the mechanical conversion of the real draft's structure, signed by a
    synthetic reviewer block, is accepted by the actual validator.  Negatives: swapped
    file/object shas and either corrupted sha must all be rejected.  Every synthetic
    signoff lives only inside a TemporaryDirectory and is removed automatically; nothing
    is ever written under release/.  The old draft is never overwritten.
    """
    run_root = Path(run_root)
    draft_path = Path(draft_path)
    draft = read_json(draft_path)
    with tempfile.TemporaryDirectory(prefix="f_g0_signing_check_") as temp:
        temp_dir = Path(temp)

        def attempt(tag: str, mutate=None) -> dict:
            signoff = {
                "schema_version": 1,
                "scope": draft["scope"],
                "reviewer": {"independent": True, "id": "executor_signing_fixture_check",
                             "signed_at_utc": utc_now()},
                "pass": True,
                "draft_unsigned_sha256": sha256_file(draft_path),
                "bindings": dict(draft["bindings"]),
                "approved": dict(draft["approved"]),
                "anchor": signoff_anchor_from_draft(draft),
                "evidence": dict(draft["evidence"]),
            }
            if mutate is not None:
                mutate(signoff)
            path = temp_dir / f"signoff_{tag}.json"
            write_json(path, signoff)
            try:
                validate_g0(run_root, path)
                return {"outcome": "accepted", "error": None}
            except (StateError, InputError) as exc:
                return {"outcome": "rejected", "error": f"{type(exc).__name__}: {str(exc)[:300]}"}

        cases = {
            "positive_real_draft_conversion": attempt("positive"),
            "swapped_file_and_object_sha": attempt(
                "swapped", lambda s: s["anchor"].__setitem__(
                    "comparison_sha256", s["anchor"]["comparison_object_sha256"])),
            "corrupt_file_sha": attempt(
                "corrupt_file", lambda s: s["anchor"].__setitem__("comparison_sha256", "0" * 64)),
            "corrupt_object_sha": attempt(
                "corrupt_object", lambda s: s["anchor"].__setitem__("comparison_object_sha256", "0" * 64)),
        }
    passed = (cases["positive_real_draft_conversion"]["outcome"] == "accepted"
              and all(cases[name]["outcome"] == "rejected" for name in cases
                      if name != "positive_real_draft_conversion"))
    receipt = {
        "schema_version": 1,
        "scope": f"{SCOPE}_g0_signing_fixture_check",
        "created_at_utc": utc_now(),
        "run_root": str(run_root),
        "draft": str(draft_path),
        "draft_sha256": sha256_file(draft_path),
        "conversion": ("review_materials.signoff_anchor_from_draft: comparison_file_sha256 -> "
                       "anchor.comparison_sha256 (validated against the file on disk); object sha retained"),
        "fixture_policy": ("synthetic signoffs existed only in an automatically removed "
                           "TemporaryDirectory; nothing was written under release/"),
        "cases": cases,
        "pass": passed,
    }
    receipt["receipt_sha256"] = object_sha(receipt)
    out_path = run_root / "engineering" / "g0_signing_fixture_check_20261016.json"
    write_json(out_path, receipt, refuse_existing=True)
    if not passed:
        raise InputError(f"G0 signing fixture check failed; signoff mapping is broken: {cases}")
    return receipt


def write_g1_draft(run_root: Path) -> dict:
    run_root = Path(run_root)
    acceptance = read_json(run_root / "state" / "state_candidates_20261016.json")
    if acceptance.get("state") != "ACCEPTED_EVIDENCE_COMPLETE":
        raise InputError("G1 draft requires ACCEPTED_EVIDENCE_COMPLETE")
    evidence = read_json(run_root / "acceptance" / "g1_evidence_20261016.json")
    derive = read_json(run_root / "candidates" / "derive_receipt_20261016.json")
    acceptance_receipt = read_json(run_root / "acceptance" / "acceptance_F_official_20261016.json")
    comparison = read_json(run_root / "engineering" / "anchor_comparison_20261016.json")

    draft = {
        "schema_version": 1,
        "scope": f"{SCOPE}_G1_signoff",
        "status": "UNSIGNED_DRAFT_BY_EXECUTOR",
        "created_at_utc": utc_now(),
        "run_root": str(run_root),
        "reviewer": {"independent": None, "id": None, "signed_at_utc": None},
        "pass": None,
        "decisions": {
            "F_official": {
                "decision": "PENDING_REVIEWER",
                "json_sha256": evidence["candidate"]["F_official"]["json_sha256"],
                "acceptance_receipt_sha256": evidence["candidate"]["F_official"]["acceptance_receipt_sha256"],
                "comment": "executor cannot fill this decision",
            }
        },
        "evidence": {
            "g1_evidence": {"path": "acceptance/g1_evidence_20261016.json",
                            "sha256": sha256_file(run_root / "acceptance" / "g1_evidence_20261016.json")},
            "acceptance_receipt": {"path": "acceptance/acceptance_F_official_20261016.json",
                                   "sha256": sha256_file(run_root / "acceptance" / "acceptance_F_official_20261016.json")},
            "independent_recompute": {"path": "acceptance/independent_recompute_20261016.json",
                                      "sha256": sha256_file(run_root / "acceptance" / "independent_recompute_20261016.json")},
            "negative_battery": {"path": "acceptance/negative_battery_20261016/receipt.json",
                                 "sha256": sha256_file(run_root / "acceptance" / "negative_battery_20261016" / "receipt.json")},
            "merged_receipt": {"path": "merged/merged_receipt_20261016.json",
                               "sha256": sha256_file(run_root / "merged" / "merged_receipt_20261016.json")},
            "anchor_comparison": {"path": "engineering/anchor_comparison_20261016.json",
                                  "sha256": sha256_file(run_root / "engineering" / "anchor_comparison_20261016.json")},
            "derive_receipt": {"path": "candidates/derive_receipt_20261016.json",
                               "sha256": sha256_file(run_root / "candidates" / "derive_receipt_20261016.json")},
        },
        "result_summary": {
            "threshold_decimal": derive["threshold_decimal"],
            "positive": derive["positive"],
            "negative": derive["negative"],
            "json_sha256": derive["json_sha256"],
            "members": acceptance_receipt["members"],
        },
        "dedup": derive["dedup"],
        "screening": derive["screening"],
        "anchor_summary": {"a31": comparison["a31"], "b17": comparison["b17"]},
        "reviewer_checklist": [
            "re-run the independent recompute yourself and compare to the acceptance receipt",
            "confirm the merged CSV / raw shards shas and the member identity chain",
            "confirm the visual reuse bridge (V_official recompute = 1530, 0 label diffs)",
            "confirm the dedup table against every submitted map actually uploaded so far",
            "judge whether F_official is worth a submission slot under the conditional bound screening",
        ],
    }
    draft_path = run_root / "acceptance" / "G1_signoff_draft_20261016.json"
    if draft_path.exists():
        raise InputError(f"G1 draft already exists: {draft_path}")
    write_json(draft_path, draft, refuse_existing=True)
    write_stage_state(run_root, "review", "G1_DRAFT_WRITTEN",
                      {"draft": str(draft_path), "draft_sha256": sha256_file(draft_path)})
    return {"draft": str(draft_path), "draft_sha256": sha256_file(draft_path)}
