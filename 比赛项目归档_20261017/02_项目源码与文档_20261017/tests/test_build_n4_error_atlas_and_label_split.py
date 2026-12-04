from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from PIL import Image

from scripts.build_n4_error_atlas_and_label_split import main


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_builds_error_atlas_and_independent_label_split(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    names = ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]
    labels = {"a.jpg": 1, "b.jpg": 1, "c.jpg": 0, "d.jpg": 0}
    for index, name in enumerate(names):
        Image.new("RGB", (80, 60), (index * 40, 20, 10)).save(images / name)

    labels_path = tmp_path / "labels.json"
    labels_path.write_text(json.dumps(labels), encoding="utf-8")
    coco = {
        "categories": [{"id": 0, "name": "fire"}],
        "images": [
            {"id": index + 1, "file_name": name, "width": 80, "height": 60}
            for index, name in enumerate(names)
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 0, "bbox": [10, 10, 20, 20]},
            {"id": 2, "image_id": 2, "category_id": 0, "bbox": [5, 5, 10, 10]},
        ],
    }
    coco_path = tmp_path / "coco.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")
    folds = [
        {
            "file_name": name,
            "label": labels[name],
            "source_family": f"source{index % 2}",
            "fold": index % 2,
            "sha256": _sha(images / name),
            "phash64": "0",
            "width": 80,
            "height": 60,
            "bytes": (images / name).stat().st_size,
        }
        for index, name in enumerate(names)
    ]
    folds_path = tmp_path / "folds.csv"
    _write_csv(folds_path, folds)
    scores = [0.8, 0.2, 0.7, 0.1]
    predictions = [
        {
            "file_name": name,
            "true_label": labels[name],
            "fold": index % 2,
            "source_family": f"source{index % 2}",
            "seed20260721": scores[index],
            "seed20260722": scores[index],
            "seed20260723": scores[index],
            "ensemble_score": scores[index],
            "pred": int(scores[index] >= 0.5),
        }
        for index, name in enumerate(names)
    ]
    predictions_path = tmp_path / "predictions.csv"
    _write_csv(predictions_path, predictions)
    calibration_path = tmp_path / "calibration.json"
    calibration_path.write_text(json.dumps({"threshold": 0.5}), encoding="utf-8")
    error_output = tmp_path / "errors"
    split_output = tmp_path / "split"

    assert main(
        [
            "--images-dir", str(images),
            "--labels", str(labels_path),
            "--coco", str(coco_path),
            "--fold-manifest", str(folds_path),
            "--predictions", str(predictions_path),
            "--calibration", str(calibration_path),
            "--error-output", str(error_output),
            "--split-output", str(split_output),
            "--expected-fp", "1",
            "--expected-fn", "1",
            "--expected-members", "4",
            "--expected-fire", "2",
            "--expected-no-fire", "2",
        ]
    ) == 0

    summary = json.loads((error_output / "错误图谱摘要.json").read_text(encoding="utf-8"))
    assert summary["fp"] == 1
    assert summary["fn"] == 1
    assert (error_output / "错误图片" / "FP_误报" / "c.jpg").exists()
    assert (error_output / "错误图片" / "FN_漏报" / "b.jpg").exists()
    assert len(list((error_output / "联系表").glob("*.jpg"))) == 2

    fire_images = list((split_output / "有火" / "images").iterdir())
    no_fire_images = list((split_output / "无火" / "images").iterdir())
    assert {path.name for path in fire_images} == {"a.jpg", "b.jpg"}
    assert {path.name for path in no_fire_images} == {"c.jpg", "d.jpg"}
    assert _sha(split_output / "有火" / "images" / "a.jpg") == _sha(images / "a.jpg")
    fire_coco = json.loads(
        (split_output / "有火" / "coco_annotations.json").read_text(encoding="utf-8")
    )
    no_fire_coco = json.loads(
        (split_output / "无火" / "coco_annotations.json").read_text(encoding="utf-8")
    )
    assert len(fire_coco["images"]) == 2
    assert len(fire_coco["annotations"]) == 2
    assert len(no_fire_coco["images"]) == 2
    assert len(no_fire_coco["annotations"]) == 0
