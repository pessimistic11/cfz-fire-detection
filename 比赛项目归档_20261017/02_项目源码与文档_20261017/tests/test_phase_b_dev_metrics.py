from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.phase_b_dev_metrics import (
    _aggregate_predictions,
    _bbox_bucket_recall,
    _iter_image_files,
    _paired_image_bootstrap,
    _run_predict,
    _seed_disagreement,
)


def test_iter_image_files_includes_png_and_jpg(tmp_path: Path) -> None:
    for name in ("b.png", "a.jpg", "c.jpeg", "ignore.txt"):
        (tmp_path / name).write_bytes(b"x")

    assert [path.name for path in _iter_image_files(tmp_path)] == [
        "a.jpg", "b.png", "c.jpeg",
    ]


def test_aggregate_predictions_counts_mixed_extensions(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "predict" / "labels"
    gt_labels = tmp_path / "gt"
    images.mkdir()
    labels.mkdir(parents=True)
    gt_labels.mkdir()
    jpg = images / "positive.jpg"
    png = images / "negative.png"
    jpg.write_bytes(b"jpg")
    png.write_bytes(b"png")
    (labels / "positive.txt").write_text("0 0.5 0.5 0.2 0.2 0.9\n", encoding="utf-8")
    (gt_labels / "positive.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    (gt_labels / "negative.txt").write_text("", encoding="utf-8")

    result = _aggregate_predictions(
        tmp_path / "predict",
        0.11,
        image_paths=_iter_image_files(images),
        gt_index={"positive.jpg": 1, "negative.png": 0},
        gt_label_dir=gt_labels,
        expected_count=2,
    )

    assert result["n"] == 2
    assert (result["tp"], result["tn"]) == (1, 1)
    by_name = {row["file_name"]: row for row in result["per_image"]}
    assert by_name["positive.jpg"]["min_bbox_area"] == pytest.approx(0.01)


def test_aggregate_predictions_rejects_unknown_gt(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "predict" / "labels"
    images.mkdir()
    labels.mkdir(parents=True)
    image = images / "unknown.png"
    image.write_bytes(b"x")

    result = _aggregate_predictions(
        tmp_path / "predict",
        0.11,
        image_paths=[image],
        gt_index={},
        expected_count=1,
    )

    assert "missing from GT" in result["error"]


def test_aggregate_predictions_rejects_wrong_member_count(tmp_path: Path) -> None:
    labels = tmp_path / "predict" / "labels"
    labels.mkdir(parents=True)
    result = _aggregate_predictions(
        tmp_path / "predict", 0.11, image_paths=[], gt_index={}, expected_count=220,
    )
    assert result["error"] == "dev member count must be 220, got 0"


def test_run_predict_refuses_existing_directory(tmp_path: Path) -> None:
    output = tmp_path / "existing"
    output.mkdir()
    result = _run_predict(tmp_path / "best.pt", output)
    assert result["exit_code"] == 2
    assert "refuse existing" in result["stderr_tail"]


def test_run_predict_passes_explicit_inference_imgsz(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_run(cmd: list[str], **kwargs: object) -> SimpleNamespace:
        captured["cmd"] = cmd
        return SimpleNamespace(returncode=0, stderr="", stdout="")

    monkeypatch.setattr("scripts.phase_b_dev_metrics.subprocess.run", fake_run)
    result = _run_predict(tmp_path / "best.pt", tmp_path / "predict", imgsz=896)

    assert result["exit_code"] == 0
    assert "imgsz=896" in str(captured["cmd"][2])


def test_paired_bootstrap_requires_aligned_members() -> None:
    first = [{"file_name": "a.jpg", "true_label": 1, "pred": 1}]
    second = [{"file_name": "b.jpg", "true_label": 1, "pred": 1}]
    with pytest.raises(ValueError, match="identical ordered"):
        _paired_image_bootstrap([first, second], n_resamples=10)


def test_paired_bootstrap_reports_image_unit() -> None:
    rows = [
        {"file_name": "a.jpg", "true_label": 1, "pred": 1},
        {"file_name": "b.png", "true_label": 0, "pred": 0},
    ]
    result = _paired_image_bootstrap([rows, list(rows)], n_resamples=20)
    assert result["f1"]["unit"] == "paired_image"
    assert result["f1"]["n_resamples"] == 20


def test_seed_disagreement_lists_only_changed_predictions() -> None:
    first = [
        {"file_name": "a.jpg", "pred": 1},
        {"file_name": "b.jpg", "pred": 0},
    ]
    second = [
        {"file_name": "a.jpg", "pred": 0},
        {"file_name": "b.jpg", "pred": 0},
    ]
    result = _seed_disagreement([first, second])
    assert result == {"count": 1, "items": [{"file_name": "a.jpg", "predictions": [1, 0]}]}


def test_bbox_bucket_recall_uses_minimum_area() -> None:
    rows = [
        {"true_label": 1, "pred": 1, "min_bbox_area": 0.0005},
        {"true_label": 1, "pred": 0, "min_bbox_area": 0.003},
        {"true_label": 1, "pred": 1, "min_bbox_area": 0.01},
    ]
    result = _bbox_bucket_recall(rows)
    assert result["le_0.001"] == {"n": 1, "recall": 1.0}
    assert result["0.001_to_0.005"] == {"n": 1, "recall": 0.0}
    assert result["gt_0.005"] == {"n": 1, "recall": 1.0}
