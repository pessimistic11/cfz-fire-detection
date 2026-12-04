"""CPU unit and negative battery for the N3 three-threshold rev2 package (no GPU needed).

Adapted from the attempt1 suite plus rev2 additions: single-seed 2e-6 / ensemble 1e-6
exact-boundary behaviour, label-change rejection under tiny numeric diffs, decoded-pixel
and shape fingerprint rejection, rev2 protocol pin/revision mutations, and the real-tree
source-diff numeric byte-identity assertion.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODULE = "scripts.n3_threshold_portfolio_rev2_20261016"

from scripts.n3_threshold_portfolio_rev2_20261016.common import (  # noqa: E402
    ENSEMBLE_TOLERANCE,
    SINGLE_SEED_TOLERANCE,
    THRESHOLD_DECIMALS,
    THRESHOLD_IDS,
    InputError,
    StateError,
    object_sha,
    sha256_file,
    write_json,
)
from scripts.n3_threshold_portfolio_rev2_20261016.labels import (  # noqa: E402
    boundary_checks,
    check_boundaries,
    ensemble_score,
    label_of,
    labels_for_candidate,
    strict_labels,
    threshold_value,
    validate_seed_score,
)


# --------------------------------------------------------------------------------------
# threshold boundaries


@pytest.mark.parametrize("candidate_id", THRESHOLD_IDS)
def test_boundary_values_exact(candidate_id):
    check_boundaries(candidate_id)
    for item in boundary_checks(candidate_id):
        assert item["label"] == item["expected"], item


def test_nextafter_sides():
    for candidate_id in THRESHOLD_IDS:
        threshold = threshold_value(candidate_id)
        below = math.nextafter(threshold, -math.inf)
        above = math.nextafter(threshold, math.inf)
        assert label_of(below, threshold) == 0
        assert label_of(threshold, threshold) == 1
        assert label_of(above, threshold) == 1


def test_decimal_strings_are_the_source_of_truth():
    assert THRESHOLD_DECIMALS["N3_BASE"] == "0.03267567345"
    assert THRESHOLD_DECIMALS["N3_LOW"] == "0.016337836725"
    assert THRESHOLD_DECIMALS["N3_HIGH"] == "0.06535134690"
    assert threshold_value("N3_BASE") == float("0.03267567345")
    assert threshold_value("N3_LOW") == float("0.016337836725")
    assert threshold_value("N3_HIGH") == float("0.06535134690")


# --------------------------------------------------------------------------------------
# score validation and ensembles


def test_non_finite_and_bad_types_rejected():
    for bad in (float("nan"), float("inf"), float("-inf"), True, False, "0.5", None, [0.5]):
        with pytest.raises(StateError):
            validate_seed_score(bad)
    for bad in (-0.001, 1.0000001):
        with pytest.raises(StateError):
            validate_seed_score(bad)
    assert validate_seed_score(0.0) == 0.0
    assert validate_seed_score(1) == 1.0
    assert validate_seed_score(0.5) == 0.5


def test_ensemble_uses_fsum():
    a, b, c = 0.0029125647, 0.0151875, 0.0486997291
    assert ensemble_score([a, b, c]) == math.fsum([a, b, c]) / 3.0
    assert (a + b + c) / 3.0 != math.fsum([a, b, c]) / 3.0  # the corpus-documented divergence
    d, e, f = 0.8022189736, 0.6328704357, 0.7703595161
    assert ensemble_score([d, e, f]) == math.fsum([d, e, f]) / 3.0
    assert (d + e + f) / 3.0 != math.fsum([d, e, f]) / 3.0


def test_ensemble_requires_three_valid_scores():
    with pytest.raises(StateError):
        ensemble_score([0.1, 0.2])
    with pytest.raises(StateError):
        ensemble_score([0.1, 0.2, float("nan")])


def test_duplicate_scores_get_identical_labels():
    threshold = threshold_value("N3_BASE")
    score = threshold
    assert label_of(score, threshold) == 1
    assert label_of(score, threshold) == label_of(0.5 - 0.5 + score, threshold)


def test_labels_for_candidate_order_and_missing():
    order = ["a.jpg", "b.jpg", "c.jpg"]
    scores = {"a.jpg": 0.9, "b.jpg": 0.0, "c.jpg": threshold_value("N3_BASE")}
    labels = labels_for_candidate(scores, "N3_BASE", order)
    assert labels == {"a.jpg": 1, "b.jpg": 0, "c.jpg": 1}
    with pytest.raises(StateError):
        labels_for_candidate(scores, "N3_BASE", order + ["d.jpg"])


# --------------------------------------------------------------------------------------
# strict label-map validation


def test_strict_labels_rejections():
    expected = ["a.jpg", "b.jpg", "c.jpg"]
    ok = strict_labels({"a.jpg": 0, "b.jpg": 1, "c.jpg": 0}, expected, source="t")
    assert ok == {"a.jpg": 0, "b.jpg": 1, "c.jpg": 0}
    with pytest.raises(StateError):
        strict_labels({"a.jpg": 0, "b.jpg": 1}, expected, source="t")  # missing
    with pytest.raises(StateError):
        strict_labels({"a.jpg": 0, "b.jpg": 1, "c.jpg": 0, "d.jpg": 1}, expected, source="t")  # extra
    with pytest.raises(StateError):
        strict_labels({"a.jpg": True, "b.jpg": 1, "c.jpg": 0}, expected, source="t")  # bool
    with pytest.raises(StateError):
        strict_labels({"a.jpg": 1.0, "b.jpg": 1, "c.jpg": 0}, expected, source="t")  # float
    with pytest.raises(StateError):
        strict_labels({"a.jpg": "1", "b.jpg": 1, "c.jpg": 0}, expected, source="t")  # string
    with pytest.raises(StateError):
        strict_labels({"a.jpg": 2, "b.jpg": 1, "c.jpg": 0}, expected, source="t")  # out of range
    with pytest.raises(StateError):
        strict_labels({"a.jpg": 0, "b.jpg": 1, "c.jpg": 0}, ["a.jpg", "a.jpg", "b.jpg"], source="t")  # dup expected


# --------------------------------------------------------------------------------------
# official validator duplicate-key behaviour


def test_official_duplicate_key_rejected(tmp_path):
    from scripts.school_selection.official_json import SubmissionError, read_submission

    path = tmp_path / "dup.json"
    path.write_text('{"a.jpg": 0, "a.jpg": 1}', encoding="utf-8")
    with pytest.raises(SubmissionError):
        read_submission(path)
    path2 = tmp_path / "ok.json"
    path2.write_text('{"a.jpg": 0}', encoding="utf-8")
    assert read_submission(path2) == {"a.jpg": 0}


# --------------------------------------------------------------------------------------
# rev2 tolerances and the anchor comparison core


def _block(member_ref: float, member_bound: float, **kwargs) -> dict:
    from scripts.n3_threshold_portfolio_rev2_20261016.anchor_stage import evaluate_block

    ref = {seed: {"a.jpg": member_ref} for seed in (20260721, 20260722, 20260723)}
    bound = {seed: {"a.jpg": member_bound} for seed in (20260721, 20260722, 20260723)}
    return evaluate_block(set_id="T", mode="bounded16", ref_seeds=ref, bound_seeds=bound, member_names=["a.jpg"], **kwargs)


def test_rev2_tolerances_are_the_published_constants():
    assert SINGLE_SEED_TOLERANCE == 2e-6
    assert ENSEMBLE_TOLERANCE == 1e-6


def test_single_seed_tolerance_boundary():
    # a per-seed diff of exactly 2e-6 is inside the rev2 tolerance (<=)
    at = _block(0.0, 2e-6)
    assert at["max_single_seed_error"] == SINGLE_SEED_TOLERANCE
    assert at["single_seed_within_tolerance"] is True
    assert at["single_seed_label_differences_zero"] is True
    # ... but 2e-6 already breaks the ensemble tolerance, so the block must not pass
    assert at["ensemble_within_tolerance"] is False
    assert at["pass"] is False
    # one ulp above 2e-6 must be rejected by the single-seed criterion
    over = _block(0.0, math.nextafter(2e-6, math.inf))
    assert over["single_seed_within_tolerance"] is False
    assert over["pass"] is False


def test_ensemble_tolerance_boundary():
    # a per-seed diff of exactly 1e-6 stays at/below both tolerances and the ensemble
    # recompute (fsum([1e-6]*3)/3) is exactly 1e-6 on this platform
    at = _block(0.0, 1e-6)
    assert at["max_ensemble_error"] == ENSEMBLE_TOLERANCE
    assert at["ensemble_within_tolerance"] is True
    assert at["single_seed_within_tolerance"] is True
    assert at["pass"] is True
    # one ulp above 1e-6 must be rejected by the ensemble criterion
    over = _block(0.0, math.nextafter(1e-6, math.inf))
    assert over["ensemble_within_tolerance"] is False
    assert over["pass"] is False


def test_tolerance_parameter_exact_binary_boundaries():
    # binary-exact values prove the <= boundary semantics independent of float rounding
    at = _block(0.0, 0.5, single_tol=0.5, ensemble_tol=0.5)
    assert at["max_single_seed_error"] == 0.5 and at["single_seed_within_tolerance"] is True
    assert at["max_ensemble_error"] == 0.5 and at["ensemble_within_tolerance"] is True
    over = _block(0.0, math.nextafter(0.5, math.inf), single_tol=0.5, ensemble_tol=0.5)
    assert over["single_seed_within_tolerance"] is False
    assert over["ensemble_within_tolerance"] is False
    assert over["pass"] is False


def test_label_change_with_tiny_numeric_diff_is_rejected():
    # the discriminating negative: a score moves across a threshold by one ulp
    # (numeric diff ~7e-18, far inside every tolerance) - labels changed, block fails
    threshold = threshold_value("N3_BASE")
    block = _block(math.nextafter(threshold, -math.inf), threshold)
    assert block["max_single_seed_error"] < SINGLE_SEED_TOLERANCE
    assert block["single_seed_label_differences_zero"] is False
    assert block["per_seed"]["20260721"]["threshold_label_differences"]["N3_BASE"] == 1
    assert block["pass"] is False


def test_anchor_eval_member_set_mismatch_rejected():
    from scripts.n3_threshold_portfolio_rev2_20261016.anchor_stage import evaluate_block

    ref = {seed: {"a.jpg": 0.0} for seed in (20260721, 20260722, 20260723)}
    bound = {seed: {"a.jpg": 0.0} for seed in (20260721, 20260722, 20260723)}
    bound[20260722] = {"b.jpg": 0.0}
    with pytest.raises(StateError):
        evaluate_block(set_id="T", mode="bounded16", ref_seeds=ref, bound_seeds=bound, member_names=["a.jpg"])


# --------------------------------------------------------------------------------------
# pixel / shape fingerprint negatives (bounded source)


def test_source_pixel_and_shape_verification(tmp_path):
    from PIL import Image

    from scripts.n3_threshold_portfolio_rev2_20261016.bounded_predictor import N3ChunkedReferenceSource
    from scripts.n3_threshold_portfolio_rev2_20261016.reference_io import decoded_pixel_sha, reference_load_bgr

    path = tmp_path / "a.png"
    Image.new("RGB", (6, 4), (10, 20, 30)).save(path)
    array = reference_load_bgr(path)
    member = {
        "file_name": "a.png", "path": str(path), "sha256": sha256_file(path),
        "width": 6, "height": 4, "decoded_pixel_sha256": decoded_pixel_sha(array),
    }
    names, images, _ = next(N3ChunkedReferenceSource([member], 1))
    assert names == [str(path)]
    assert images[0].shape[0] == 4 and images[0].shape[1] == 6
    with pytest.raises(StateError):  # traced pixel fingerprint mismatch
        next(N3ChunkedReferenceSource([dict(member, decoded_pixel_sha256="f" * 64)], 1))
    with pytest.raises(StateError):  # prepared shape mismatch
        next(N3ChunkedReferenceSource([dict(member, width=7)], 1))


# --------------------------------------------------------------------------------------
# cache / state negatives (shard engine) and weight identity


def _member(name: str, tmp: Path) -> dict:
    path = tmp / name
    path.write_bytes(name.encode())
    return {"file_name": name, "path": str(path), "sha256": sha256_file(path), "width": 4, "height": 4,
            "decoded_pixel_sha256": "0" * 64}


def test_try_reuse_shard_states(tmp_path):
    from scripts.n3_threshold_portfolio_rev2_20261016.shard_engine import (
        SHARD_FILE_NAME,
        SHARD_RECEIPT_NAME,
        try_reuse_shard,
    )

    identity = {"protocol_sha256": "p", "configured_microbatch": 16}
    shard = tmp_path / "shard"
    shard.mkdir()
    assert try_reuse_shard(shard, identity) is None  # nothing there
    # RUNNING receipt -> not reusable
    write_json(shard / SHARD_RECEIPT_NAME, {"state": "RUNNING", "identity": identity})
    (shard / SHARD_FILE_NAME).write_text('{"a": 1}\n', encoding="utf-8")
    assert try_reuse_shard(shard, identity) is None
    # identity drift -> hard stop
    drift = dict(identity)
    drift["configured_microbatch"] = 8
    with pytest.raises(StateError):
        try_reuse_shard(shard, drift)
    # SCORED + matching sha -> reusable for promotion
    (shard / SHARD_FILE_NAME).write_text('{"a": 1}\n', encoding="utf-8")
    write_json(shard / SHARD_RECEIPT_NAME, {
        "state": "SCORED", "identity": identity, "scores_sha256": sha256_file(shard / SHARD_FILE_NAME),
    })
    receipt = try_reuse_shard(shard, identity)
    assert receipt is not None and receipt["state"] == "SCORED"
    # corrupted cache (sha mismatch) -> StateError
    (shard / SHARD_FILE_NAME).write_text('{"a": 2}\n', encoding="utf-8")
    with pytest.raises(StateError):
        try_reuse_shard(shard, identity)
    # verified receipt but missing file -> None (cannot trust)
    write_json(shard / SHARD_RECEIPT_NAME, {
        "state": "VERIFIED", "identity": identity, "scores_sha256": "deadbeef",
    })
    (shard / SHARD_FILE_NAME).unlink()
    assert try_reuse_shard(shard, identity) is None


def test_wrong_weight_sha_rejected(tmp_path):
    from scripts.n3_threshold_portfolio_rev2_20261016.bounded_predictor import run_bounded_scores

    weight = tmp_path / "fake.pt"
    weight.write_bytes(b"not a model")
    member = _member("a.jpg", tmp_path)
    with pytest.raises(InputError):
        run_bounded_scores(weight, "0" * 64, [member], microbatch=2, global_same_shapes=False, device="cpu")


def test_shard_row_validation_accepts_produced_rows(tmp_path):
    from scripts.n3_threshold_portfolio_rev2_20261016.shard_engine import _validate_rows

    member = _member("a.jpg", tmp_path)
    rows = [{
        "index": 0,
        "file_name": "a.jpg",
        "image_sha256": member["sha256"],
        "seed": 20260721,
        "seed_score": 0.5,
        "boxes": [[0.0, 0.0, 1.0, 1.0, 0.5, 0.0]],
        "width": 4,
        "height": 4,
    }]
    _validate_rows(rows, [member], seed=20260721)  # must not raise
    bad = [dict(rows[0], seed_score=float("nan"))]
    with pytest.raises(StateError):
        _validate_rows(bad, [member], seed=20260721)
    bad = [dict(rows[0], boxes=[[0.0, 0.0, 1.0, 1.0, 0.4, 0.0]])]
    with pytest.raises(StateError):
        _validate_rows(bad, [member], seed=20260721)


# --------------------------------------------------------------------------------------
# protocol pin / rev2 validation mutations


def test_changed_protocol_rejected(tmp_path):
    from scripts.n3_threshold_portfolio_rev2_20261016.protocol_io import load_protocol, validate_protocol

    protocol = json.loads(
        (PROJECT_ROOT / "configs" / "n3_threshold_portfolio_rev2_20261016" / "protocol_rev2_20261016.json").read_text(encoding="utf-8")
    )
    validate_protocol(json.loads(json.dumps(protocol)))
    load_protocol()  # pin check on the real file must pass
    for mutate in (
        lambda doc: doc["thresholds"][0].__setitem__("value_decimal", "0.0326756734"),
        lambda doc: doc["predict"].__setitem__("conf", 0.25),
        lambda doc: doc["predict"].__setitem__("microbatch_default", 32),
        lambda doc: doc["predict"].__setitem__("cudnn_allow_tf32", True),
        lambda doc: doc["seed_order"].reverse(),
        lambda doc: doc["acceptance"].__setitem__("current_platform_reference_max_abs_score_error", 1e-6),
        lambda doc: doc["acceptance"].__setitem__("ensemble_reference_max_abs_score_error", 2e-6),
        lambda doc: doc["acceptance"].__setitem__("ensemble_three_threshold_anchor_label_differences", 1),
        lambda doc: doc["revision"].__setitem__("base_protocol_sha256", "0" * 64),
        lambda doc: doc["revision"].__setitem__("base_stop_release_sha256", "0" * 64),
        lambda doc: doc["revision"].__setitem__("post_engineering_revision_disclosed", False),
        lambda doc: doc["revision"].__setitem__("formal_scoring_requires_fresh_rev2_G0", False),
        lambda doc: doc["revision"].__setitem__("raw_evidence_recheck_sha256", "0" * 64),
    ):
        doc = json.loads(json.dumps(protocol))
        mutate(doc)
        with pytest.raises(InputError):
            validate_protocol(doc)


def test_old_protocol_document_rejected():
    # the base protocol (single-seed acceptance 1e-6, no revision block) must not validate
    from scripts.n3_threshold_portfolio_rev2_20261016.protocol_io import validate_protocol

    old_protocol = json.loads(
        (PROJECT_ROOT / "configs" / "n3_threshold_portfolio_20261016" / "protocol_20261016.json").read_text(encoding="utf-8")
    )
    with pytest.raises(InputError):
        validate_protocol(old_protocol)


def test_release_validation_requires_independence(tmp_path, monkeypatch):
    from scripts.n3_threshold_portfolio_rev2_20261016 import score_stage

    # minimal fixture: release with reviewer == executor identity must be refused before any
    # filesystem lookups happen
    run_root = tmp_path / "run"
    (run_root / "inputs").mkdir(parents=True)
    members_file = run_root / "inputs" / "members_20261016.json"
    write_json(members_file, {"count": 0, "records": [], "members_sha256": "x", "member_identity_sha256": "y", "global_same_shapes": False})
    release = {
        "scope": score_stage.RELEASE_SCOPE,
        "pass": True,
        "allow_formal_scoring": True,
        "reviewer": {"id": "same", "independent": True, "signed_at_utc": "t"},
        "executor": {"id": "same"},
        "identities": {},
        "approved": {},
    }
    release_path = tmp_path / "release.json"
    write_json(release_path, release)
    members_identity = {"records": [], "members_sha256": "x", "member_identity_sha256": "y", "global_same_shapes": False}
    with pytest.raises(StateError):
        score_stage.validate_release(run_root, release_path, members_identity)


def test_release_wrong_scope_rejected(tmp_path):
    from scripts.n3_threshold_portfolio_rev2_20261016 import score_stage

    run_root = tmp_path / "run"
    (run_root / "inputs").mkdir(parents=True)
    write_json(run_root / "inputs" / "members_20261016.json",
               {"count": 0, "records": [], "members_sha256": "x", "member_identity_sha256": "y", "global_same_shapes": False})
    release = {
        "scope": "n3_threshold_portfolio_20261016_engineering_release",  # base scope, not rev2
        "pass": True,
        "allow_formal_scoring": True,
        "reviewer": {"id": "rev", "independent": True, "signed_at_utc": "t"},
        "executor": {"id": "exec"},
        "identities": {},
        "approved": {},
    }
    release_path = tmp_path / "release.json"
    write_json(release_path, release)
    members_identity = {"records": [], "members_sha256": "x", "member_identity_sha256": "y", "global_same_shapes": False}
    with pytest.raises(StateError):
        score_stage.validate_release(run_root, release_path, members_identity)


# --------------------------------------------------------------------------------------
# prepare member-identity conventions and the real-tree source diff


def test_member_concat_sha_stability():
    names = ["b.jpg", "a.jpg"]
    members = [["b.jpg", "11"], ["a.jpg", "22"]]
    from scripts.n3_threshold_portfolio_rev2_20261016.protocol_io import member_concat_sha

    first = member_concat_sha(names, members)
    assert first == member_concat_sha(list(names), [list(m) for m in members])
    assert first != member_concat_sha(list(reversed(names)), list(reversed(members)))
    assert first == object_sha({"names_sha256": __import__("hashlib").sha256(json.dumps(names, ensure_ascii=False).encode()).hexdigest(), "members": members})


def test_source_diff_real_tree_numeric_identity():
    from scripts.n3_threshold_portfolio_rev2_20261016.source_diff_stage import build_source_diff

    diff = build_source_diff()
    assert diff["numeric_files_byte_identical"] is True
    assert diff["unclassified_changes"] == []
    assert diff["pass"] is True
    assert diff["counts"]["added"] >= 2  # bridge_stage.py + source_diff_stage.py


def test_strict_battery_full_formal_member_list(tmp_path):
    from scripts.n3_threshold_portfolio_rev2_20261016.accept_stage import _accepted_negative_battery

    members = [f"formal_{index:05d}.jpg" for index in range(5313)]
    receipt = _accepted_negative_battery(tmp_path, members)
    assert receipt["pass"] is True
    assert receipt["cases"]["valid_control"]["outcome"] == "accepted"
    for name in ("value_float", "value_bool", "value_string", "value_two"):
        reason = receipt["cases"][name]["rejection_reason"]
        assert "integer 0 or 1" in reason
        assert "filename mismatch" not in reason


@pytest.mark.parametrize("recheck_pass", [True, False])
def test_package_delivery_readiness_requires_offline_pass(tmp_path, monkeypatch, recheck_pass):
    from scripts.n3_threshold_portfolio_rev2_20261016 import package_stage

    monkeypatch.setattr(package_stage, "load_members", lambda root: ({}, None))
    monkeypatch.setattr(package_stage, "validate_g1_signoff", lambda root: {
        "signoff": {"reviewer": {"id": "independent-reviewer"}}, "signoff_sha256": "a" * 64,
    })
    monkeypatch.setattr(package_stage, "_copy_accepted_jsons", lambda root, signoff: {"entries": []})
    monkeypatch.setattr(package_stage, "_build_pack", lambda root: (tmp_path / "pack", {
        "archive": {"path": "fixture.tar", "sha256": "b" * 64}, "pack_sha256": "c" * 64,
    }))
    monkeypatch.setattr(package_stage, "_offline_recheck", lambda root, pack: {
        "pass": recheck_pass, "sets": {"fixture": {"max_abs_per_seed_score_diff": 0.0}},
    })
    if recheck_pass:
        result = package_stage.run_package(tmp_path)
        assert result["state"] == "DELIVERY_READY_AWAITING_USER_UPLOAD"
        assert (tmp_path / "delivery/delivery_receipt_20261016.json").is_file()
    else:
        with pytest.raises(StateError, match="offline package recheck failed"):
            package_stage.run_package(tmp_path)
        assert (tmp_path / "delivery/offline_recheck_failure_20261016.json").is_file()
        assert not (tmp_path / "delivery/delivery_receipt_20261016.json").exists()
        state = json.loads((tmp_path / "state/state_delivery_20261016.json").read_text(encoding="utf-8"))
        assert state["state"] == "FAILED_OFFLINE_RECHECK"
