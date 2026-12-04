"""Atomic, resumable score-shard writing with the frozen cache identity.

A shard directory holds ``scores_20261016.jsonl`` (frozen member order, one row per image)
and ``shard_receipt_20261016.json``.  State machine: RUNNING -> SCORED -> VERIFIED; a
failed or interrupted attempt never leaves a usable completion marker.

Resume rules (no silent trust, no overwrite of evidence):
- VERIFIED receipt with matching identity and matching file sha  -> reuse;
- SCORED receipt (verified pass interrupted)                     -> re-verify, promote;
- final file without receipt, or a leftover partial ``.tmp``     -> move to
  ``logs/interrupted/`` with the file sha recorded, then rewrite;
- any identity mismatch with existing artifacts                  -> hard stop.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from .common import (
    StateError,
    ensure_dir,
    object_sha,
    sha256_file,
    utc_now,
    write_json,
    write_jsonl_atomic,
)
from .bounded_predictor import N3ChunkedReferenceSource, extract_result, run_bounded_batches
from .labels import validate_seed_score

SHARD_FILE_NAME = "scores_20261016.jsonl"
SHARD_RECEIPT_NAME = "shard_receipt_20261016.json"


def shard_identity(
    *,
    protocol_sha256: str,
    source_sha256: str,
    environment_sha256: str,
    model_sha256: str,
    input_members_sha256: str,
    configured_microbatch: int,
    global_same_shapes: bool,
    precision_profile: str,
) -> dict:
    return {
        "protocol_sha256": protocol_sha256,
        "source_sha256": source_sha256,
        "environment_sha256": environment_sha256,
        "model_sha256": model_sha256,
        "input_members_sha256": input_members_sha256,
        "configured_microbatch": int(configured_microbatch),
        "global_same_shapes": bool(global_same_shapes),
        "precision_profile": precision_profile,
    }


def identity_sha(identity: dict) -> str:
    return object_sha(identity)


def _interrupted_dir(shard_dir: Path) -> Path:
    return shard_dir.parent.parent.parent / "logs" / "interrupted"


def _quarantine(path: Path, note: str) -> dict:
    target_dir = ensure_dir(_interrupted_dir(path.parent))
    stamp = utc_now().replace(":", "").replace("-", "")
    target = target_dir / f"{path.parent.name}__{path.name}__{stamp}"
    record = {"moved_from": str(path), "moved_to": str(target), "sha256": sha256_file(path), "note": note, "at_utc": utc_now()}
    shutil.move(str(path), str(target))
    return record


def _validate_rows(rows: list[dict], members: list[dict], *, seed: int) -> None:
    if len(rows) != len(members):
        raise StateError(f"shard row count {len(rows)} != members {len(members)}")
    for row, member in zip(rows, members):
        if row["file_name"] != member["file_name"] or row["image_sha256"] != member["sha256"]:
            raise StateError(f"shard member/order mismatch at {member['file_name']}")
        score = validate_seed_score(row["seed_score"], where=f"({member['file_name']}, seed {seed})")
        boxes = row.get("boxes")
        if not isinstance(boxes, list):
            raise StateError(f"shard boxes missing for {member['file_name']}")
        for box in boxes:
            if len(box) != 6:
                raise StateError(f"shard box shape drift for {member['file_name']}: {box}")
        if boxes and abs(max(box[4] for box in boxes) - score) > 1e-12:
            raise StateError(f"shard score is not the max retained box confidence for {member['file_name']}")


def try_reuse_shard(shard_dir: Path, expected_identity: dict) -> dict | None:
    """Return a verified receipt for reuse, or None when the shard must be (re)computed."""
    receipt_path = Path(shard_dir) / SHARD_RECEIPT_NAME
    scores_path = Path(shard_dir) / SHARD_FILE_NAME
    if not receipt_path.is_file():
        return None
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("identity") != expected_identity:
        raise StateError(f"shard identity drift at {shard_dir}; preserve and start a new attempt")
    if receipt.get("state") not in ("SCORED", "VERIFIED"):
        return None
    if not scores_path.is_file():
        return None
    actual = sha256_file(scores_path)
    if actual != receipt.get("scores_sha256"):
        raise StateError(f"shard file sha mismatch against receipt at {shard_dir}")
    if receipt.get("state") == "VERIFIED":
        return receipt
    return receipt  # SCORED: caller re-verifies and promotes


def promote_scored_to_verified(shard_dir: Path, members: list[dict], *, seed: int, verifier: str) -> dict:
    receipt_path = Path(shard_dir) / SHARD_RECEIPT_NAME
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("state") == "VERIFIED":
        return receipt
    if receipt.get("state") != "SCORED":
        raise StateError(f"shard not in SCORED state: {shard_dir}")
    from .common import read_jsonl

    rows = read_jsonl(Path(shard_dir) / SHARD_FILE_NAME)
    _validate_rows(rows, members, seed=seed)
    actual = sha256_file(Path(shard_dir) / SHARD_FILE_NAME)
    if actual != receipt["scores_sha256"]:
        raise StateError(f"shard file changed during verification: {shard_dir}")
    receipt["state"] = "VERIFIED"
    receipt["verification"] = {
        "verified_at_utc": utc_now(),
        "verifier": verifier,
        "rows": len(rows),
        "scores_sha256": actual,
        "checks": ["row_count", "member_order_and_sha", "score_finite_0_1", "score_is_max_box_conf", "boxes_well_formed"],
    }
    write_json(receipt_path, receipt)
    return receipt


def execute_shard(
    *,
    shard_dir: Path,
    seed: int,
    members: list[dict],
    predictor,
    source: N3ChunkedReferenceSource,
    identity: dict,
    verifier: str,
    stop_after_microbatch: int | None = None,
    progress=None,
) -> dict:
    """Produce one shard (or stop early for a recovery harness), atomically."""
    shard_dir = Path(shard_dir)
    ensure_dir(shard_dir)
    scores_path = shard_dir / SHARD_FILE_NAME
    receipt_path = shard_dir / SHARD_RECEIPT_NAME
    quarantined: list[dict] = []

    if receipt_path.exists():
        existing = json.loads(receipt_path.read_text(encoding="utf-8"))
        if existing.get("state") not in ("RUNNING", "PARTIAL_STOP"):
            raise StateError(f"shard receipt in state {existing.get('state')!r} blocks a rewrite at {shard_dir}")
        quarantined.append(_quarantine(receipt_path, f"stale {existing.get('state')} receipt from an interrupted attempt"))
    if scores_path.exists():
        quarantined.append(_quarantine(scores_path, "scores file without a usable verified receipt"))
    leftover_tmp = scores_path.with_name(scores_path.name + ".tmp")
    if leftover_tmp.exists():
        quarantined.append(_quarantine(leftover_tmp, "leftover partial write"))

    write_json(receipt_path, {"state": "RUNNING", "started_at_utc": utc_now(), "identity": identity, "seed": seed})

    produced: list[dict] = []
    truncated_after = None

    def _on_image(index: int, member: dict, extraction: dict) -> None:
        produced.append(
            {
                "index": index,
                "file_name": member["file_name"],
                "image_sha256": member["sha256"],
                "seed": seed,
                "seed_score": extraction["score"],
                "boxes": extraction["boxes"],
                "width": extraction["width"],
                "height": extraction["height"],
            }
        )
        if progress is not None:
            progress(index, member)

    stats = run_bounded_batches(predictor, source, on_image=_on_image)

    if stop_after_microbatch is not None and source.batch_count >= stop_after_microbatch and len(produced) < len(members):
        truncated_after = source.batch_count
        write_json(
            receipt_path,
            {
                "state": "PARTIAL_STOP",
                "stopped_at_utc": utc_now(),
                "identity": identity,
                "seed": seed,
                "batches_done": source.batch_count,
                "produced_rows_discarded": len(produced),
                "stats": stats,
                "quarantined": quarantined,
            },
        )
        return {"state": "PARTIAL_STOP", "batches_done": source.batch_count, "quarantined": quarantined}

    _validate_rows(produced, members, seed=seed)
    write_jsonl_atomic(scores_path, produced)
    scores_sha = sha256_file(scores_path)
    receipt = {
        "schema_version": 1,
        "state": "SCORED",
        "seed": seed,
        "scored_at_utc": utc_now(),
        "identity": identity,
        "identity_sha256": identity_sha(identity),
        "members": len(members),
        "first_member": members[0]["file_name"],
        "last_member": members[-1]["file_name"],
        "scores_file": str(scores_path),
        "scores_sha256": scores_sha,
        "stats": stats,
        "quarantined": quarantined,
    }
    write_json(receipt_path, receipt)
    return promote_scored_to_verified(shard_dir, members, seed=seed, verifier=verifier)
