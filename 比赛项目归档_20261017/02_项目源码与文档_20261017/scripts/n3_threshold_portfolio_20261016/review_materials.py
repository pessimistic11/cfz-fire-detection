"""Build the G0/G1 review materials (drafts + reviewer instructions) for the independent reviewer.

The executor prepares complete drafts; the reviewer verifies independently and writes the
signed files (``release/engineering_release_20261016.json`` and
``acceptance/G1_signoff_20261016.json``).  Nothing here signs anything.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import (
    MODELS,
    PRECISION_PROFILE,
    PROTOCOL_PATH,
    SCOPE,
    THRESHOLD_DECIMALS,
    ensure_dir,
    sha256_file,
    utc_now,
    write_json,
)
from .prepare_stage import load_members, source_release_sha256
from .protocol_io import load_protocol, load_chunk_plan


def _evidence_sha(run_root: Path, relative: str) -> str | None:
    path = Path(run_root) / relative
    return sha256_file(path) if path.is_file() else None


def write_g0_draft(run_root: Path) -> dict:
    run_root = Path(run_root)
    members_identity, _ = load_members(run_root)
    _, protocol_file_sha, protocol_object_sha = load_protocol()
    plan, plan_sha = load_chunk_plan()
    env_sha = json.loads((run_root / "engineering" / "environment_20261016.json").read_text(encoding="utf-8"))["environment_sha256"]
    comparison = json.loads((run_root / "engineering" / "anchor_comparison_20261016.json").read_text(encoding="utf-8"))

    def _mode_all_pass(rank: int) -> bool:
        rows = [item for item in comparison["results"] if item["mode"] == f"bounded{rank}"]
        return bool(rows) and all(item["pass"] for item in rows)

    approvals = [rank for rank in (8, 16) if _mode_all_pass(rank)]
    draft = {
        "schema_version": 1,
        "scope": f"{SCOPE}_engineering_release",
        "status": "DRAFT_UNSIGNED_AWAITING_INDEPENDENT_REVIEW",
        "pass": None,
        "allow_formal_scoring": None,
        "created_at_utc": utc_now(),
        "executor": {
            "id": "zcode executing agent (this session)",
            "run_root": str(run_root),
            "plan": "docs/coordination/N3三阈值正式推理与提交执行计划_20261016.md",
            "protocol": str(PROTOCOL_PATH),
            "signed": False,
        },
        "reviewer": {
            "id": "",  # the reviewer fills this
            "independent": True,
            "signed_at_utc": "",
            "method": "",
        },
        "identities": {
            "protocol_file_sha256": protocol_file_sha,
            "protocol_object_sha256": protocol_object_sha,
            "source_release_sha256": source_release_sha256(),
            "environment_sha256": env_sha,
            "model_sha256": {str(model["seed"]): model["sha256"] for model in MODELS},
            "input_members_sha256": members_identity["members_sha256"],
            "member_identity_sha256": members_identity["member_identity_sha256"],
            "global_same_shapes": bool(members_identity["global_same_shapes"]),
            "precision_profile": PRECISION_PROFILE,
        },
        "approved": {
            "configured_microbatch": 16,
            "configured_microbatch_candidates_passed": approvals,
            "global_same_shapes": bool(members_identity["global_same_shapes"]),
            "precision_profile": PRECISION_PROFILE,
            "note": "default microbatch 16; 8 is only usable if the reviewer chooses it after the anchor pass",
        },
        "evidence": {
            "engineering/anchor_comparison_20261016.json": _evidence_sha(run_root, "engineering/anchor_comparison_20261016.json"),
            "engineering/preprocess_battery_20261016.json": _evidence_sha(run_root, "engineering/preprocess_battery_20261016.json"),
            "engineering/pytest_receipt_20261016.json": _evidence_sha(run_root, "engineering/pytest_receipt_20261016.json"),
            "engineering/oof_diagnostics_20261016.json": _evidence_sha(run_root, "engineering/oof_diagnostics_20261016.json"),
            "engineering/environment_20261016.json": _evidence_sha(run_root, "engineering/environment_20261016.json"),
            "anchor_pass": bool(comparison["pass"]),
        },
        "review_instructions": [
            "1. Independently re-hash: models, sealed inputs (SHA256SUMS), members file, chunk plan, test manifest, OOF csv.",
            "2. Reproduce the member order hashes from the chunk plan with your own code (names_sha256/members_sha256 conventions documented in protocol_io.py).",
            "3. Recompute the anchor comparison from the raw run scores (engineering/anchor/runs/**/scores_20261016.jsonl) and require max abs error <= 1e-6 and zero label diffs at all three thresholds.",
            "4. Re-run `verify --stage engineering` and inspect its checks; re-run the CPU preprocessing battery independently if desired.",
            "5. Inspect the recovery/reload extras receipt (engineering/anchor/extras_20261016/extras_receipt.json) and the fold1 replay receipt.",
            "6. Confirm no formal scoring artifacts exist yet (scores/ absent) and the executor did not sign this release.",
            "7. Fill reviewer/pass/allow_formal_scoring/signed_at_utc; adjust approved.configured_microbatch only to a microbatch whose anchor runs all passed; write the file to release/engineering_release_20261016.json.",
        ],
    }
    release_dir = ensure_dir(run_root / "release")
    path = release_dir / "engineering_release_draft_20261016.json"
    write_json(path, draft)
    return {"draft": str(path), "draft_sha256": sha256_file(path), "anchor_pass": draft["evidence"]["anchor_pass"], "approvals": approvals}


def write_g1_draft(run_root: Path) -> dict:
    run_root = Path(run_root)
    acceptance_dir = run_root / "acceptance"
    evidence = json.loads((acceptance_dir / "g1_evidence_20261016.json").read_text(encoding="utf-8"))
    draft = {
        "schema_version": 1,
        "scope": f"{SCOPE}_G1_signoff",
        "status": "DRAFT_UNSIGNED_AWAITING_INDEPENDENT_REVIEW",
        "created_at_utc": utc_now(),
        "pass": None,
        "allow_user_platform_submission": None,
        "allow_agent_platform_submission": False,
        "reviewer": {"id": "", "independent": True, "signed_at_utc": "", "method": ""},
        "decisions": {
            candidate: {
                "decision": "",
                "json_sha256": entry["json_sha256"],
                "acceptance_receipt_sha256": entry["acceptance_receipt_sha256"],
                "threshold_decimal": THRESHOLD_DECIMALS[candidate],
                "positive": entry["positive"],
            }
            for candidate, entry in evidence["candidates"].items()
        },
        "review_instructions": [
            "1. Re-run acceptance/independent_recompute_20261016.json logic or write your own: read raw shard jsonl files, recompute fsum/3 and the three labels for all 5313 members.",
            "2. Verify each candidate json: member set, integer 0/1 only, nesting HIGH ⊆ BASE ⊆ LOW, positive counts, json sha.",
            "3. Verify the negative battery receipt shows rejections for missing/extra/bool/float/duplicate-key maps.",
            "4. Verify identity continuity across all 33 shard receipts and the G0 release binding.",
            "5. Set decisions to ACCEPT_FOR_SUBMISSION (or REJECT with reasons), fill reviewer/pass/signed_at_utc, write acceptance/G1_signoff_20261016.json.",
        ],
        "evidence": {
            "g1_evidence_sha256": evidence["aggregate_sha256"],
            "independent_recompute_sha256": evidence["independent_recompute_sha256"],
            "negative_battery_sha256": evidence["negative_battery_sha256"],
            "release_sha256": evidence["release_sha256"],
        },
    }
    path = acceptance_dir / "G1_signoff_draft_20261016.json"
    write_json(path, draft)
    return {"draft": str(path), "draft_sha256": sha256_file(path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--stage", required=True, choices=["g0", "g1"])
    args = parser.parse_args()
    if args.stage == "g0":
        print(json.dumps(write_g0_draft(args.run_root), ensure_ascii=False))
    else:
        print(json.dumps(write_g1_draft(args.run_root), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
