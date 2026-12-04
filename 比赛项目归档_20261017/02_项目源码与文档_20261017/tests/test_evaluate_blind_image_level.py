"""Tests for blind-pool split routing and final prediction logic."""
import json
import sys

sys.path.insert(0, ".")

from scripts.evaluate_blind_image_level import (
    final_prediction,
    load_saved_prediction_scores,
    resolve_pool_paths,
    split_name_for_pool,
    split_pool_filter,
)


def test_pool_name_maps_to_manifest_split():
    cfg = {"dev_split": "dev", "lockbox_split": "lockbox"}
    assert split_name_for_pool("blind_val_v1_dev", cfg) == "dev"
    assert split_name_for_pool("blind_val_v1_lockbox", cfg) == "lockbox"
    assert split_name_for_pool("stress_blind_v1", cfg) == ""


def test_split_pool_filter_uses_manifest_split_value():
    rows = [
        {"file_name": "a.jpg", "split": "dev"},
        {"file_name": "b.jpg", "split": "lockbox"},
    ]
    got = split_pool_filter(rows, "dev")
    assert [r["file_name"] for r in got] == ["a.jpg"]


def test_resolve_pool_paths_uses_private_lockbox_files():
    cfg = {
        "images": "shared/images",
        "labels": "dev_labels.json",
        "manifest": "dev_manifest.csv",
        "labels_by_split": {"lockbox": "private/labels.json"},
        "manifests_by_split": {"lockbox": "private/manifest.csv"},
    }
    images, labels, manifest = resolve_pool_paths(cfg, "lockbox")
    assert str(images).replace("\\", "/") == "shared/images"
    assert str(labels).replace("\\", "/") == "private/labels.json"
    assert str(manifest).replace("\\", "/") == "private/manifest.csv"


def test_triggered_slice_final_prediction_uses_candidate_thresholds():
    final, promoted = final_prediction(
        "triggered_slice",
        base=0.13,
        threshold=0.14,
        trigger=0.12,
        slice_score_value=0.31,
        trigger_low=0.11,
        trigger_high=0.15,
        slice_threshold=0.30,
    )
    assert final == 1
    assert promoted is True


def test_triggered_slice_does_not_promote_outside_trigger_band():
    final, promoted = final_prediction(
        "triggered_slice",
        base=0.13,
        threshold=0.14,
        trigger=0.20,
        slice_score_value=0.80,
        trigger_low=0.11,
        trigger_high=0.15,
        slice_threshold=0.30,
    )
    assert final == 0
    assert promoted is False


def test_load_saved_prediction_scores_mapping(tmp_path):
    path = tmp_path / "predictions.json"
    path.write_text(json.dumps({"a.jpg": 1, "b.jpg": 0}), encoding="utf-8")
    assert load_saved_prediction_scores(path) == {"a.jpg": 1.0, "b.jpg": 0.0}


def test_load_saved_prediction_scores_preds_list(tmp_path):
    path = tmp_path / "predictions.json"
    path.write_text(
        json.dumps({"f1": 0.8, "preds": [{"file_name": "a.jpg", "pred": 1}]}),
        encoding="utf-8",
    )
    assert load_saved_prediction_scores(path) == {"a.jpg": 1.0}


def test_load_saved_prediction_scores_rejects_list(tmp_path):
    path = tmp_path / "predictions.json"
    path.write_text("[]", encoding="utf-8")
    try:
        load_saved_prediction_scores(path)
    except ValueError as exc:
        assert "不支持的已保存预测格式" in str(exc)
    else:
        raise AssertionError("expected ValueError")
