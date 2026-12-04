"""CPU unit and negative battery for the N3 three-threshold package (no GPU needed)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.n3_threshold_portfolio_20261016.common import (
    THRESHOLD_DECIMALS,
    THRESHOLD_IDS,
    InputError,
    StateError,
    object_sha,
    sha256_file,
    write_json,
)
from scripts.n3_threshold_portfolio_20261016.labels import (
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
# cache / state negatives (shard engine)


def _member(name: str, tmp: Path) -> dict:
    path = tmp / name
    path.write_bytes(name.encode())
    return {"file_name": name, "path": str(path), "sha256": sha256_file(path), "width": 4, "height": 4,
            "decoded_pixel_sha256": "0" * 64}


def test_try_reuse_shard_states(tmp_path):
    from scripts.n3_threshold_portfolio_20261016.shard_engine import (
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
    from scripts.n3_threshold_portfolio_20261016.bounded_predictor import run_bounded_scores

    weight = tmp_path / "fake.pt"
    weight.write_bytes(b"not a model")
    member = _member("a.jpg", tmp_path)
    with pytest.raises(InputError):
        run_bounded_scores(weight, "0" * 64, [member], microbatch=2, global_same_shapes=False, device="cpu")


def test_shard_row_validation_accepts_produced_rows(tmp_path):
    from scripts.n3_threshold_portfolio_20261016.shard_engine import _validate_rows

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


def test_merged_scores_reads_shard_rows_seed_score_not_score():
    # shard-engine rows carry seed_score; a stray "score" key must be ignored (regression:
    # the extras merged-vs-reference comparison once read row["score"] and crashed)
    from scripts.n3_threshold_portfolio_20261016.anchor_stage import _merged_scores

    rows = [
        {"file_name": "a.jpg", "seed_score": 0.5, "score": 0.99},
        {"file_name": "b.jpg", "seed_score": 0.0},
    ]
    assert _merged_scores(rows) == {"a.jpg": 0.5, "b.jpg": 0.0}
    with pytest.raises(KeyError):
        _merged_scores([{"file_name": "c.jpg", "score": 0.5}])


def test_changed_protocol_rejected(tmp_path):
    from scripts.n3_threshold_portfolio_20261016.protocol_io import load_protocol, validate_protocol

    protocol = json.loads(Path(PROJECT_ROOT / "configs" / "n3_threshold_portfolio_20261016" / "protocol_20261016.json").read_text(encoding="utf-8"))
    ok = json.loads(json.dumps(protocol))
    validate_protocol(ok)
    for mutate in (
        lambda doc: doc["thresholds"][0].__setitem__("value_decimal", "0.0326756734"),
        lambda doc: doc["predict"].__setitem__("conf", 0.25),
        lambda doc: doc["predict"].__setitem__("microbatch_default", 32),
        lambda doc: doc["predict"].__setitem__("cudnn_allow_tf32", True),
        lambda doc: doc["seed_order"].reverse(),
    ):
        doc = json.loads(json.dumps(protocol))
        mutate(doc)
        with pytest.raises(InputError):
            validate_protocol(doc)


def test_release_validation_requires_independence(tmp_path, monkeypatch):
    from scripts.n3_threshold_portfolio_20261016 import score_stage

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


# --------------------------------------------------------------------------------------
# prepare member-identity conventions


def test_member_concat_sha_stability():
    names = ["b.jpg", "a.jpg"]
    members = [["b.jpg", "11"], ["a.jpg", "22"]]
    from scripts.n3_threshold_portfolio_20261016.protocol_io import member_concat_sha

    first = member_concat_sha(names, members)
    assert first == member_concat_sha(list(names), [list(m) for m in members])
    assert first != member_concat_sha(list(reversed(names)), list(reversed(members)))
    assert first == object_sha({"names_sha256": __import__("hashlib").sha256(json.dumps(names, ensure_ascii=False).encode()).hexdigest(), "members": members})
