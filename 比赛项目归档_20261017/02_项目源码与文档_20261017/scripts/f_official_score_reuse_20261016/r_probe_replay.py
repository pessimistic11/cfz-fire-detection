# -*- coding: utf-8 -*-
"""Replay of the reviewer's cache-identity probe against the FIXED revision.

Reproduces the exact malformed fixture of the independent G0 review
(``reviews/f_official_g0_review_20261016/attempt1_20261016/cache_probe_20261016.py``):
a shard with a correct ``state.identity`` and a correct raw-CSV hash, but a receipt
mutated to wrong model sha, seed 999, state ``NOT_VERIFIED`` and an invalid self-hash.
Pre-fix ``run_shard`` returned ``reused=True``; post-fix the unified validator must
REJECT the fixture (StateError) and no worker may run.  CPU only; every fixture lives in
an automatically removed TemporaryDirectory.

Also re-checks the comparison-hash semantics of the new signing format against the real
run root when ``--run-root`` is given: the draft carries the FILE sha and OBJECT sha under
explicit names, and the signoff conversion binds the FILE sha (what validate_g0 compares).

Run: python -m scripts.f_official_score_reuse_20261016.r_probe_replay --out <receipt.json> [--run-root <dir>]
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from . import score_stage as s
from .common import (
    YN_MODELS,
    StateError,
    object_sha,
    read_json,
    sha256_file,
    utc_now,
    write_json,
)

DEFAULT_ATTEMPT2 = Path(
    "F:/AI/fire_project/runs/competition_six_slots_20261016/F_official/attempt2_20261016")


def _write_fixture(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def cache_probe() -> dict:
    with tempfile.TemporaryDirectory(prefix="f_revision_cache_replay_") as temp:
        run = Path(temp)
        _write_fixture(run / "inputs/environment_20261016.json", {})
        manifest = {
            "pack_verify": {"pack_sha256": "p" * 64},
            "sealed_inputs": {"pack_manifest": {"sha256": "s" * 64}},
            "members_file_sha256": "m" * 64,
            "visual_bridge": {"sha256": "v" * 64},
        }
        members = {"members_sha256": "i" * 64}
        meta = {
            "name": "shard_00", "names": ["a.jpg", "b.jpg"],
            "paths": ["a.jpg", "b.jpg"], "names_sha256": "n" * 64,
        }
        seed, model = 20260721, YN_MODELS[0]
        expected = s._shard_identity(
            run, seed=seed, slice_meta=meta, g0=None,
            model_sha=model["sha256"], inputs_manifest=manifest,
            members_identity=members, g0_sha="g" * 64,
        )
        shard = run / "scores" / f"seed{seed}" / "shard_00"
        attempt = shard / "attempt1_20261016"
        attempt.mkdir(parents=True)
        raw = attempt / "scores_raw.csv"
        raw.write_text("file_name,score\na.jpg,0.5\nb.jpg,0.6\n", encoding="utf-8")
        malformed = {
            "identity": {**expected, "model_sha256": "0" * 64, "seed": 999},
            "scores_sha256": sha256_file(raw),
            "receipt_sha256": "invalid", "state": "NOT_VERIFIED",
        }
        _write_fixture(attempt / "shard_receipt_20261016.json", malformed)
        _write_fixture(shard / "state.json", {
            "state": "VERIFIED", "identity": expected,
            "attempts": [{"dir": attempt.name, "status": "VERIFIED"}],
        })
        workers = {"n": 0}
        saved = s.run_yn_worker

        def counting_worker(*args, **kwargs):
            workers["n"] += 1
            raise AssertionError("a worker must never start for a rejected cache")

        try:
            s.run_yn_worker = counting_worker
            outcome: dict
            try:
                result = s.run_shard(
                    run, seed=seed, slice_meta=meta, g0_sha="g" * 64, device=0,
                    inputs_manifest=manifest, members_identity=members)
                outcome = {"rejected": False, "reused": result.get("reused")}
            except StateError as exc:
                outcome = {"rejected": True, "error": str(exc)[:500]}
        finally:
            s.run_yn_worker = saved
        return {
            "fixture_mutations": {
                "model_sha256": malformed["identity"]["model_sha256"],
                "seed": 999, "state": "NOT_VERIFIED", "receipt_sha256": "invalid",
            },
            "outcome": outcome,
            "worker_calls": workers["n"],
            "verdict": ("REJECTED_BY_UNIFIED_VALIDATOR" if outcome["rejected"] and workers["n"] == 0
                        else "DEFECT_STILL_PRESENT"),
        }


def signing_format_check(run_root: Path) -> dict:
    from .review_materials import signoff_anchor_from_draft

    comparison_path = run_root / "engineering" / "anchor_comparison_20261016.json"
    draft_path = run_root / "release" / "G0_draft_unsigned_20261016.json"
    comparison = read_json(comparison_path)
    draft = read_json(draft_path)
    file_sha = sha256_file(comparison_path)
    object_sha_value = object_sha({k: v for k, v in comparison.items() if k != "comparison_sha256"})
    anchor = signoff_anchor_from_draft(draft)
    return {
        "comparison_file_sha256": file_sha,
        "comparison_object_sha256": object_sha_value,
        "draft_comparison_file_sha256": draft["anchor"]["comparison_file_sha256"],
        "draft_comparison_object_sha256": draft["anchor"]["comparison_object_sha256"],
        "signoff_anchor_comparison_sha256": anchor["comparison_sha256"],
        "signoff_anchor_comparison_object_sha256": anchor.get("comparison_object_sha256"),
        "draft_carries_both_fields": ("comparison_file_sha256" in draft["anchor"]
                                      and "comparison_object_sha256" in draft["anchor"]),
        "signoff_binds_file_sha": anchor["comparison_sha256"] == file_sha,
        "object_sha_retained": anchor.get("comparison_object_sha256") == object_sha_value,
        "file_and_object_differ": file_sha != object_sha_value,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--run-root", default=None,
                        help="real (attempt2) run root for the signing-format section; "
                             "skipped when the root has no draft yet")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite: {out}")

    result = {
        "schema_version": 1,
        "scope": "f_official_score_reuse_20261016_reviewer_cache_probe_replay",
        "created_at_utc": utc_now(),
        "no_GPU": True,
        "model_loaded": False,
        "fixture_policy": "Malformed artifacts existed only in an automatically removed TemporaryDirectory.",
        "cache_probe": cache_probe(),
    }
    run_root = Path(args.run_root) if args.run_root else DEFAULT_ATTEMPT2
    if (run_root / "release" / "G0_draft_unsigned_20261016.json").is_file():
        result["signing_format"] = {"run_root": str(run_root), **signing_format_check(run_root)}
    else:
        result["signing_format"] = {"run_root": str(run_root), "skipped": "draft not written yet"}
    result["probe_script_sha256"] = sha256_file(Path(__file__))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    ok = result["cache_probe"]["verdict"] == "REJECTED_BY_UNIFIED_VALIDATOR"
    print(json.dumps({"cache_probe": result["cache_probe"]["verdict"],
                      "signing_format": result["signing_format"].get("signoff_binds_file_sha"),
                      "out": str(out)}, ensure_ascii=False))
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
