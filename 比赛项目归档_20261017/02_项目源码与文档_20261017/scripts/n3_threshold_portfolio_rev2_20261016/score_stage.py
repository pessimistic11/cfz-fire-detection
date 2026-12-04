"""P2 formal 5313-image scoring: one shared three-seed pass, eleven shards per seed.

- refuses to start without a valid independently signed G0 engineering release whose
  identities match the current protocol/source/environment/models/inputs and whose
  approved configured microbatch is the one actually used here;
- one model load per seed (three loads total, serial), eleven shards of 512 members
  (last shard 193) written atomically with RUNNING -> SCORED -> VERIFIED receipts;
- a rerun resumes: VERIFIED shards with matching identity are reused, SCORED shards are
  re-verified, interrupted leftovers are quarantined with their sha recorded;
- the merge stage re-reads every shard, re-hashes every test image byte stream a second
  time, and writes ``n3_scores_20261016.csv`` with exactly 5313 rows.
"""
from __future__ import annotations

import csv
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .common import (
    MICROBATCH_ALTERNATIVE,
    MICROBATCH_DEFAULT,
    MODELS,
    PRECISION_PROFILE,
    SCOPE,
    SEEDS,
    SHARD_SIZE,
    StateError,
    ensure_dir,
    object_sha,
    read_json,
    sha256_file,
    sha256_text,
    utc_now,
    write_json,
    write_stage_state,
    write_text_atomic,
)
from .bounded_predictor import N3ChunkedReferenceSource, apply_precision_profile, build_predictor
from .labels import ensemble_score, threshold_value, validate_seed_score
from .prepare_stage import load_members, source_release_sha256
from .protocol_io import load_chunk_plan, load_protocol
from .shard_engine import (
    SHARD_FILE_NAME,
    execute_shard,
    promote_scored_to_verified,
    shard_identity,
    try_reuse_shard,
)

RELEASE_SCOPE = f"{SCOPE}_engineering_release"
MERGED_CSV_NAME = "n3_scores_20261016.csv"
MERGED_COLUMNS = ("file_name", "image_sha256", "seed20260721", "seed20260722", "seed20260723", "ensemble_score")

RELEASE_EVIDENCE_FILES = (
    "engineering/anchor_rev2_comparison_20261016.json",
    "engineering/evidence_reuse_bridge_20261016.json",
    "engineering/source_diff_rev2_20261016.json",
    "engineering/replay_reeval_rev2_20261016.json",
    "engineering/pytest_receipt_20261016.json",
    "engineering/environment_20261016.json",
    "engineering/reused_from_attempt1_20261016/preprocess_battery_20261016.json",
    "engineering/reused_from_attempt1_20261016/oof_diagnostics_20261016.json",
)


def _bound_sha(run_root: Path, relative: str) -> str | None:
    path = Path(run_root) / relative
    return sha256_file(path) if path.is_file() else None


def build_current_identities(run_root: Path, members_identity: dict) -> dict:
    protocol, protocol_file_sha, protocol_object_sha = load_protocol()
    env_path = Path(run_root) / "engineering" / "environment_20261016.json"
    if not env_path.is_file():
        raise StateError("environment report missing; run envprobe before scoring")
    env = read_json(env_path)
    return {
        "protocol_file_sha256": protocol_file_sha,
        "protocol_object_sha256": protocol_object_sha,
        "source_release_sha256": source_release_sha256(),
        "environment_sha256": env["environment_sha256"],
        "model_sha256": {str(model["seed"]): model["sha256"] for model in MODELS},
        "input_members_sha256": members_identity["members_sha256"],
        "member_identity_sha256": members_identity["member_identity_sha256"],
        "global_same_shapes": bool(members_identity["global_same_shapes"]),
        "precision_profile": PRECISION_PROFILE,
    }


def validate_release(run_root: Path, release_path: Path, members_identity: dict) -> dict:
    run_root = Path(run_root)
    release = read_json(release_path)
    if release.get("scope") != RELEASE_SCOPE:
        raise StateError("release scope mismatch")
    if release.get("pass") is not True or release.get("allow_formal_scoring") is not True:
        raise StateError("release does not allow formal scoring")
    reviewer = release.get("reviewer", {})
    if reviewer.get("independent") is not True or not reviewer.get("id") or not reviewer.get("signed_at_utc"):
        raise StateError("release reviewer block invalid or not independent")
    if reviewer.get("id") == release.get("executor", {}).get("id"):
        raise StateError("executor cannot sign its own engineering release")

    identities = release.get("identities", {})
    current = build_current_identities(run_root, members_identity)
    for key, expected in current.items():
        if identities.get(key) != expected:
            raise StateError(f"release identity mismatch on {key}: {identities.get(key)!r} != {expected!r}")

    approved = release.get("approved", {})
    microbatch = approved.get("configured_microbatch")
    if microbatch not in (MICROBATCH_DEFAULT, MICROBATCH_ALTERNATIVE):
        raise StateError(f"release approved microbatch invalid: {microbatch!r}")
    if approved.get("global_same_shapes") != current["global_same_shapes"]:
        raise StateError("release approved global_same_shapes mismatch")
    if approved.get("precision_profile") != PRECISION_PROFILE:
        raise StateError("release approved precision profile mismatch")

    for relative in RELEASE_EVIDENCE_FILES:
        expected_sha = release.get("evidence", {}).get(relative)
        actual = _bound_sha(run_root, relative)
        if actual is None or expected_sha != actual:
            raise StateError(f"release evidence sha mismatch for {relative}")
    if release.get("evidence", {}).get("anchor_pass") is not True:
        raise StateError("release anchor evidence is not passing")

    release_sha = sha256_file(release_path)
    return {"release": release, "release_sha256": release_sha, "microbatch": int(microbatch), "identities": current}


def _shard_identity_for_seed(identities: dict, seed: int, microbatch: int) -> dict:
    return shard_identity(
        protocol_sha256=identities["protocol_object_sha256"],
        source_sha256=identities["source_release_sha256"],
        environment_sha256=identities["environment_sha256"],
        model_sha256=identities["model_sha256"][str(seed)],
        input_members_sha256=identities["input_members_sha256"],
        configured_microbatch=microbatch,
        global_same_shapes=identities["global_same_shapes"],
        precision_profile=identities["precision_profile"],
    )


def run_score(run_root: Path, *, release_path: Path, device: str = "0") -> dict:
    run_root = Path(run_root)
    members_identity, members_path = load_members(run_root)
    members = members_identity["records"]
    plan, _ = load_chunk_plan()
    shard_slices = []
    cursor = 0
    for shard in plan["shards"]:
        count = int(shard["count"])
        shard_slices.append((str(shard["name"]), cursor, cursor + count))
        cursor += count
    if cursor != len(members):
        raise StateError("chunk plan and members disagree")

    validation = validate_release(run_root, Path(release_path), members_identity)
    microbatch = validation["microbatch"]
    identities = validation["identities"]
    release_sha = validation["release_sha256"]
    apply_precision_profile()

    write_stage_state(run_root, "scores", "RUNNING", {
        "release_sha256": release_sha, "device": device, "configured_microbatch": microbatch,
        "global_same_shapes": identities["global_same_shapes"],
    })

    seed_receipts = []
    for seed in SEEDS:
        expected_identity = _shard_identity_for_seed(identities, seed, microbatch)
        seed_dir = ensure_dir(run_root / "scores" / f"seed{seed}")
        weight = next(model for model in MODELS if int(model["seed"]) == seed)
        if sha256_file(weight["path"]) != weight["sha256"]:
            raise StateError(f"weight sha mismatch before scoring seed {seed}")

        pending = []
        for shard_name, start, stop in shard_slices:
            shard_dir = seed_dir / shard_name
            existing = try_reuse_shard(shard_dir, expected_identity)
            if existing is not None and existing.get("state") == "VERIFIED":
                continue
            pending.append((shard_name, start, stop))

        predictor = None
        if pending:
            _, predictor = build_predictor(weight["path"], device=device, microbatch=microbatch,
                                           global_same_shapes=identities["global_same_shapes"])
        for shard_name, start, stop in pending:
            shard_dir = seed_dir / shard_name
            slice_members = members[start:stop]
            existing = try_reuse_shard(shard_dir, expected_identity)
            if existing is not None and existing.get("state") == "SCORED":
                promote_scored_to_verified(shard_dir, slice_members, seed=seed, verifier="score_stage_resume")
                continue
            source = N3ChunkedReferenceSource(slice_members, microbatch, verify_pixel_sha=True)
            receipt = execute_shard(
                shard_dir=shard_dir, seed=seed, members=slice_members, predictor=predictor,
                source=source, identity=expected_identity, verifier="score_stage",
            )
            receipt["release_sha256"] = release_sha
            receipt["release_path"] = str(release_path)
            write_json(shard_dir / "shard_receipt_20261016.json", receipt)

        # aggregate seed state: all eleven shards must be VERIFIED with matching identity
        verified = []
        for shard_name, start, stop in shard_slices:
            receipt = try_reuse_shard(seed_dir / shard_name, expected_identity)
            if receipt is None or receipt.get("state") != "VERIFIED":
                raise StateError(f"seed {seed} shard {shard_name} not VERIFIED after scoring")
            verified.append(receipt["scores_sha256"])
        seed_receipt = {
            "schema_version": 1, "scope": f"{SCOPE}_seed",
            "seed": seed, "state": "VERIFIED", "shards": len(verified),
            "total_members": sum(stop - start for _, start, stop in shard_slices),
            "shard_scores_sha256": verified,
            "identity": expected_identity, "identity_sha256": object_sha(expected_identity),
            "release_sha256": release_sha, "at_utc": utc_now(),
        }
        write_json(seed_dir / "seed_receipt_20261016.json", seed_receipt)
        seed_receipts.append(seed_receipt)
        print(f"seed {seed}: {len(verified)} shards VERIFIED")

    write_stage_state(run_root, "scores", "VERIFIED", {
        "release_sha256": release_sha,
        "seed_receipts": [{"seed": r["seed"], "shards": r["shards"]} for r in seed_receipts],
    })
    merged = run_merge(run_root, members_identity, identities, release_sha)
    return {"seed_receipts": seed_receipts, "merged": merged}


def _rehash_image_bytes(members: list[dict], *, workers: int = 8) -> dict:
    failures: list[dict] = []

    def one(member: dict) -> None:
        actual = sha256_file(member["path"])
        if actual != member["sha256"]:
            failures.append({"file_name": member["file_name"], "actual": actual, "expected": member["sha256"]})

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, members))
    return {"members": len(members), "failures": failures}


def run_merge(run_root: Path, members_identity: dict, identities: dict, release_sha: str) -> dict:
    run_root = Path(run_root)
    members = members_identity["records"]
    merged_dir = ensure_dir(run_root / "merged")
    csv_path = merged_dir / MERGED_CSV_NAME
    if csv_path.exists():
        raise StateError(f"merged csv already exists: {csv_path}")

    seed_rows: dict[int, dict[str, float]] = {}
    for seed in SEEDS:
        from .common import read_jsonl

        shard_payloads = []
        observed_microbatches = set()
        for shard_dir in sorted((run_root / "scores" / f"seed{seed}").glob("shard_*")):
            receipt = read_json(shard_dir / "shard_receipt_20261016.json")
            if receipt.get("state") != "VERIFIED":
                raise StateError(f"shard not VERIFIED for merge: {shard_dir}")
            if receipt.get("release_sha256") not in (None, release_sha):
                raise StateError(f"shard release binding mismatch: {shard_dir}")
            if sha256_file(shard_dir / SHARD_FILE_NAME) != receipt["scores_sha256"]:
                raise StateError(f"shard file drift: {shard_dir}")
            observed_microbatches.add(int(receipt["identity"]["configured_microbatch"]))
            shard_payloads.append((shard_dir, receipt))
        if not shard_payloads:
            raise StateError(f"no shards found for seed {seed}")
        if len(observed_microbatches) != 1:
            raise StateError(f"mixed configured microbatches across shards for seed {seed}: {sorted(observed_microbatches)}")
        microbatch = observed_microbatches.pop()
        if microbatch not in (MICROBATCH_DEFAULT, MICROBATCH_ALTERNATIVE):
            raise StateError(f"unexpected configured microbatch in shards: {microbatch}")
        expected_identity = _shard_identity_for_seed(identities, seed, microbatch)
        rows: dict[str, float] = {}
        for shard_dir, receipt in shard_payloads:
            if receipt.get("identity") != expected_identity:
                raise StateError(f"shard identity inconsistent within seed {seed}: {shard_dir}")
            for row in read_jsonl(shard_dir / SHARD_FILE_NAME):
                if row["file_name"] in rows:
                    raise StateError(f"duplicate member across shards: {row['file_name']}")
                rows[row["file_name"]] = float(row["seed_score"])
        if set(rows) != {m["file_name"] for m in members}:
            raise StateError(f"seed {seed} shard member set differs from the frozen input set")
        seed_rows[seed] = rows

    rehash = _rehash_image_bytes(members)
    if rehash["failures"]:
        raise StateError(f"merge image-byte rehash failures: {rehash['failures'][:5]}")

    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(MERGED_COLUMNS)
    boundary_watch: list[dict] = []
    for member in members:
        name = member["file_name"]
        seed_scores = [validate_seed_score(seed_rows[seed][name], where=f"({name}, seed {seed})") for seed in SEEDS]
        ensemble = ensemble_score(seed_scores)
        writer.writerow([name, member["sha256"], repr(seed_scores[0]), repr(seed_scores[1]), repr(seed_scores[2]), repr(ensemble)])
        for candidate_id in ("N3_LOW", "N3_BASE", "N3_HIGH"):
            threshold = threshold_value(candidate_id)
            if abs(ensemble - threshold) <= 1e-5:
                boundary_watch.append({"file_name": name, "candidate": candidate_id, "ensemble_score": ensemble, "distance": abs(ensemble - threshold)})
    write_text_atomic(csv_path, buffer.getvalue())

    rows_written = len(members)
    receipt = {
        "schema_version": 1, "scope": f"{SCOPE}_merged", "state": "VERIFIED",
        "at_utc": utc_now(),
        "rows": rows_written,
        "columns": list(MERGED_COLUMNS),
        "csv": str(csv_path), "csv_sha256": sha256_file(csv_path),
        "names_sha256": sha256_text(json.dumps([m["file_name"] for m in members], ensure_ascii=False)),
        "members_sha256": members_identity["members_sha256"],
        "member_identity_sha256": members_identity["member_identity_sha256"],
        "image_bytes_rehashed": rehash["members"],
        "image_bytes_rehash_failures": 0,
        "boundary_watch_members": boundary_watch[:20],
        "boundary_watch_count": len(boundary_watch),
        "seed_shards_verified": {str(seed): len(seed_rows[seed]) for seed in SEEDS},
        "release_sha256": release_sha,
        "notes": [
            "ensemble_score = math.fsum(seed scores)/3.0, unrounded; per-threshold labels are derived later on CPU.",
            "every image byte stream was re-hashed during merge (second full pass after prepare).",
        ],
    }
    receipt["receipt_sha256"] = object_sha(receipt)
    write_json(merged_dir / "merged_receipt_20261016.json", receipt)
    write_stage_state(run_root, "merged", "VERIFIED", {"rows": rows_written, "csv_sha256": receipt["csv_sha256"]})
    return receipt
