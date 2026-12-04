import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts.image_classifier_20261001.common import complete_stage, default_protocol, new_stage, verified_stage
from scripts.image_classifier_20261001.evaluation import comparison, head_record, nested_oof, record_scores, fit_head
from scripts.image_classifier_20261001.features import canvas, pixel_array
from scripts.image_classifier_20261001.metrics import choose_threshold, summarize
from scripts.school_selection.official_json import SubmissionError, validate_submission


@pytest.fixture
def protocol():
    return default_protocol()


def test_all_negative_source_is_not_a_zero_f1():
    r = summarize([0, 0, 0], [.1, .8, .2], .5)
    assert r["f1"] is None and r["recall"] is None and r["roc_auc"] is None and r["pr_auc"] is None
    assert r["fp"] == 1 and r["tn"] == 2 and r["specificity"] == pytest.approx(2/3)


def test_threshold_is_inclusive_and_ties_are_grouped():
    assert summarize([1, 0], [.5, .5], .5)["positive_rate"] == 1
    c = choose_threshold([1, 1, 0, 0], [.8, .8, .2, .2])
    assert c["threshold"] == .5 and c["plateau_width"] == pytest.approx(.6)
    assert c["metrics"]["f1"] == 1 and c["metrics"]["recall"] == 1


def test_all_positive_strategy_is_valid_not_training_collapse():
    c = choose_threshold([1, 1, 0], [0, .1, .9], 1)
    assert c["threshold"] == 0 and c["metrics"]["fp"] == 1


@pytest.mark.parametrize("scores", [[float("nan"), .1], [.2, float("inf")], [-.1, .1], [.2]])
def test_invalid_probabilities_rejected(scores):
    with pytest.raises(ValueError): summarize([1, 0], scores, .5)


@pytest.mark.parametrize("shape", [(200, 50), (50, 200), (100, 100)])
def test_full_image_preserved_and_pad_centered(tmp_path, protocol, shape):
    path = tmp_path/"image.png"
    image = Image.new("RGB", shape, (255, 0, 0))
    image.putpixel((0, 0), (0, 255, 0))
    image.putpixel((shape[0]-1, shape[1]-1), (0, 0, 255))
    image.save(path)
    result = canvas(path, protocol["preprocessing"])
    assert result.size == (518, 518)
    a = np.asarray(result)
    assert a[..., 1].max() > 150 and a[..., 2].max() > 150  # both far corners survive
    assert pixel_array(path, protocol["preprocessing"]).shape == (3, 518, 518)


def test_grayscale_and_exif_rotation(tmp_path, protocol):
    gray = tmp_path/"gray.png"; Image.new("L", (30, 80), 128).save(gray)
    assert canvas(gray, protocol["preprocessing"]).mode == "RGB"
    rotated = tmp_path/"rotated.jpg"
    im = Image.new("RGB", (100, 20), (255, 0, 0)); exif = Image.Exif(); exif[274] = 6; im.save(rotated, exif=exif)
    a = np.asarray(canvas(rotated, protocol["preprocessing"]))
    assert np.array_equal(a[259, 0], protocol["preprocessing"]["pad_rgb"])
    assert a[0, 259, 0] > 200


def test_completed_stage_reuse_and_corruption(tmp_path):
    folder = new_stage(tmp_path/"stage"); (folder/"data.txt").write_text("original")
    complete_stage(folder, {"input": "fixed"}); verified_stage(folder, {"input": "fixed"})
    with pytest.raises(FileExistsError): new_stage(folder)
    with pytest.raises(ValueError): verified_stage(folder, {"input": "changed"})
    (folder/"data.txt").write_text("corrupt")
    with pytest.raises(ValueError, match="damaged"): verified_stage(folder)


def synthetic():
    rows, vectors = [], []
    rng = np.random.default_rng(7)
    for fold in range(5):
        for i in range(12):
            label = 0 if fold == 0 else i % 2
            rows.append({"file_name": f"fold{fold}_{i}.jpg", "source_family": f"source{fold}", "fold": fold, "label": label})
            vector = rng.normal(size=6)
            vector[0] += 5*label
            vector[1] += 20*fold  # source shift exposes scaler leakage
            vectors.append(vector)
    return rows, np.asarray(vectors)


def test_nested_members_scaler_and_threshold_isolation(protocol):
    rows, features = synthetic(); protocol["feature_dim"] = 6
    predictions, fits = nested_oof(features, rows, protocol)
    assert len(fits) == 25 and len(predictions) == len(rows)
    assert len({r["file_name"] for r in predictions}) == len(rows)
    by_name = {r["file_name"]: i for i, r in enumerate(rows)}
    for fit in fits:
        train, held = set(fit["train_names"]), set(fit["validation_names"])
        assert not train & held
        assert all(rows[by_name[name]]["fold"] != fit["outer"] for name in train)
        if fit["inner"] is not None:
            assert all(rows[by_name[name]]["fold"] != fit["inner"] for name in train)
            assert all(rows[by_name[name]]["fold"] != fit["outer"] for name in held)
        np.testing.assert_allclose(fit["head"]["mean"], features[[by_name[n] for n in fit["train_names"]]].mean(axis=0), atol=1e-12)


def test_outer_labels_do_not_change_that_folds_threshold_or_scores(protocol):
    rows, features = synthetic(); protocol["feature_dim"] = 6
    original, _ = nested_oof(features, rows, protocol)
    changed = [dict(r) for r in rows]
    for row in changed:
        if row["fold"] == 2: row["label"] = 1-row["label"]
    replay, _ = nested_oof(features, changed, protocol)
    a = [(r["score"], r["threshold"]) for r in original if r["fold"] == 2]
    b = [(r["score"], r["threshold"]) for r in replay if r["fold"] == 2]
    assert a == b


def test_serialized_head_scores_match_sklearn(protocol):
    rows, x = synthetic(); y = [r["label"] for r in rows]
    model = fit_head(x, y, protocol["head"])
    saved = json.loads(json.dumps(head_record(model)))
    np.testing.assert_allclose(model.predict_proba(x)[:, 1], record_scores(x, saved), atol=1e-12, rtol=0)


def test_comparison_all_negative_source_excluded(protocol):
    rows, _ = synthetic()
    pred = [{"file_name": r["file_name"], "true_label": r["label"], "source_family": r["source_family"], "fold": r["fold"], "score": .9 if r["label"] else .1, "pred": r["label"]} for r in rows]
    baseline = [{**r, "ensemble_score": r["score"]} for r in pred]
    verdict = comparison(pred, baseline, protocol, resamples=30)
    assert not verdict["families"][0]["gate_applicable"]
    assert verdict["nonworse_mixed_families"] == 4


@pytest.mark.parametrize("value", [True, .0, "1", 2])
def test_submit_reuses_strict_integer_validator(value):
    with pytest.raises(SubmissionError): validate_submission({"a.jpg": value}, ["a.jpg"])


def test_submit_members_and_duplicates_rejected():
    with pytest.raises(SubmissionError): validate_submission({"a.jpg": 1}, ["a.jpg", "b.jpg"])
    with pytest.raises(SubmissionError): validate_submission({"a.jpg": 1}, ["a.jpg", "a.jpg"])


def test_budget_reserves_result_recovery(monkeypatch):
    from scripts.image_classifier_20261001.cloud import require_time
    monkeypatch.setattr("time.time", lambda: 1000)
    require_time(10000, 2400)
    with pytest.raises(TimeoutError): require_time(4000, 2400)


def test_unsafe_archive_is_rejected(tmp_path):
    import io, tarfile
    from scripts.image_classifier_20261001.bundle import unpack_bundle
    archive = tmp_path/"unsafe.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        member = tarfile.TarInfo("../outside.txt"); member.size = 1
        tar.addfile(member, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="unsafe"): unpack_bundle(archive, tmp_path/"out")
    assert not (tmp_path/"outside.txt").exists()


def test_archive_valid_roundtrip_and_duplicate_entry(tmp_path, monkeypatch):
    import io, tarfile
    from scripts.image_classifier_20261001 import bundle
    source = tmp_path/"source"; source.mkdir()
    (source/"nested").mkdir(); (source/"nested/data.txt").write_bytes(b"preserved")
    monkeypatch.setattr(bundle, "verify_bundle", lambda p: {"verified": (Path(p)/"nested/data.txt").read_bytes() == b"preserved"})
    bundle.pack_bundle(source, tmp_path/"safe.tar.gz")
    assert bundle.unpack_bundle(tmp_path/"safe.tar.gz", tmp_path/"restored")["verified"]
    with pytest.raises(FileExistsError): bundle.unpack_bundle(tmp_path/"safe.tar.gz", tmp_path/"restored")
    with tarfile.open(tmp_path/"duplicate.tar.gz", "w:gz") as tar:
        for _ in range(2):
            member = tarfile.TarInfo("same.txt"); member.size = 1; tar.addfile(member, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="duplicate"): bundle.unpack_bundle(tmp_path/"duplicate.tar.gz", tmp_path/"bad")


def test_feature_cache_member_hash_and_corruption(tmp_path, protocol):
    from scripts.image_classifier_20261001.common import protocol_hash, sha256, write_json
    from scripts.image_classifier_20261001.evaluation import load_features
    bundle = tmp_path/"bundle"; (bundle/"model").mkdir(parents=True)
    (bundle/"model/model.safetensors").write_bytes(b"test encoder")
    write_json(bundle/"protocol.json", protocol)
    rows = [{"file_name": "image.jpg", "sha256": "abc"}]
    write_json(bundle/"image_manifest.json", rows)
    cache = new_stage(tmp_path/"cache")
    np.save(cache/"features.npy", np.zeros((1, 768), dtype=np.float32), allow_pickle=False)
    write_json(cache/"members.json", rows)
    complete_stage(cache, {"protocol": protocol_hash(protocol), "manifest": sha256(bundle/"image_manifest.json"), "model": sha256(bundle/"model/model.safetensors")})
    assert load_features(bundle, cache)[0].shape == (1, 768)
    with (cache/"features.npy").open("ab") as out: out.write(b"corrupt")
    with pytest.raises(ValueError, match="damaged"): load_features(bundle, cache)


def test_local_result_reconstruction_and_wrong_outer_threshold(tmp_path, protocol, monkeypatch):
    from scripts.image_classifier_20261001.common import protocol_hash, sha256, write_csv, write_json
    from scripts.image_classifier_20261001 import bundle
    from scripts.image_classifier_20261001.verify_results import verify_results
    rows, features = synthetic(); protocol["feature_dim"] = 6
    # No synthetic result may qualify as a model: deliberately impossible gate.
    protocol["gate_f1"] = 2
    root = tmp_path/"bundle"; (root/"model").mkdir(parents=True)
    (root/"model/model.safetensors").write_bytes(b"test encoder")
    for row in rows: row["sha256"] = row["file_name"]
    write_json(root/"protocol.json", protocol); write_json(root/"image_manifest.json", rows)
    results = tmp_path/"results"; cache = new_stage(results/"features")
    np.save(cache/"features.npy", features, allow_pickle=False)
    write_json(cache/"members.json", [{"file_name": r["file_name"], "sha256": r["sha256"]} for r in rows])
    complete_stage(cache, {"protocol": protocol_hash(protocol), "manifest": sha256(root/"image_manifest.json"), "model": sha256(root/"model/model.safetensors")})
    evaluation = new_stage(results/"evaluation")
    pred, fits = nested_oof(features, rows, protocol, evaluation)
    base = [{**r, "ensemble_score": r["score"]} for r in pred]
    write_csv(root/"baseline.csv", base); write_csv(evaluation/"outer_predictions.csv", pred)
    write_json(evaluation/"fit_audit.json", fits); write_json(evaluation/"verdict.json", comparison(pred, base, protocol))
    inputs = {"protocol": protocol_hash(protocol), "features": sha256(cache/"features.npy"), "baseline": sha256(root/"baseline.csv")}
    complete_stage(evaluation, inputs)
    monkeypatch.setattr(bundle, "verify_bundle", lambda p: None)
    result = verify_results(root, results, tmp_path/"verified")
    assert result["verified"] and result["fits"] == 25 and result["verdict"] == "KEEP_N3"
    pred[0]["threshold"] += .01
    write_csv(evaluation/"outer_predictions.csv", pred); complete_stage(evaluation, inputs)
    with pytest.raises(ValueError, match="decision"): verify_results(root, results, tmp_path/"wrong")


def test_duplicate_json_keys_and_extra_names_rejected(tmp_path):
    from scripts.school_selection.official_json import read_submission
    file = tmp_path/"submission.json"; file.write_text('{"a.jpg": 0, "a.jpg": 1}')
    with pytest.raises(SubmissionError, match="duplicate"): read_submission(file)
    with pytest.raises(SubmissionError, match="mismatch"): validate_submission({"a.jpg": 0, "extra.jpg": 1}, ["a.jpg"])


def test_stdlib_unpack_checks_hash_before_creating_output(tmp_path):
    from scripts.image_classifier_20261001.safe_unpack import unpack
    archive = tmp_path/"invalid.tar.gz"; archive.write_bytes(b"damaged upload")
    with pytest.raises(ValueError, match="SHA256"): unpack(archive, "0"*64, tmp_path/"not_created")
    assert not (tmp_path/"not_created").exists()
