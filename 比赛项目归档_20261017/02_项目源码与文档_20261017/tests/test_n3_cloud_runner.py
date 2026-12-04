import csv
import json
from pathlib import Path

from scripts.n3_cloud_runner import completed_oof_run, completed_run, prepare_data_yaml


def test_prepare_data_yaml_keeps_source_families_disjoint(tmp_path):
    bundle = tmp_path / "bundle"
    output = tmp_path / "output"
    manifest = bundle / "manifests" / "official1100_grouped_folds.csv"
    manifest.parent.mkdir(parents=True)
    image_dir = bundle / "dataset" / "images" / "all"
    image_dir.mkdir(parents=True)
    rows = []
    for index in range(1100):
        fold = index % 5
        rows.append({"file_name": f"{index}.jpg", "label": index % 2, "source_family": f"family{fold}", "fold": fold})
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    yaml_path, val_rows = prepare_data_yaml(bundle, output, 2)
    assert yaml_path.is_file()
    assert len(val_rows) == 220
    assert {row["source_family"] for row in val_rows} == {"family2"}


def test_completed_run_requires_matching_weight_hash(tmp_path):
    run_dir = tmp_path / "run"
    weight = run_dir / "weights" / "last.pt"
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b"weight")
    import hashlib
    digest = hashlib.sha256(b"weight").hexdigest()
    (run_dir / "train_complete.json").write_text(json.dumps({"exit_code": 0, "weight_sha256": digest}), encoding="utf-8")
    assert completed_run(run_dir, "last.pt")
    weight.write_bytes(b"changed")
    assert not completed_run(run_dir, "last.pt")


def test_completed_oof_requires_matching_prediction_hash(tmp_path):
    run_dir = tmp_path / "run"
    weight = run_dir / "weights" / "last.pt"
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b"weight")
    prediction = tmp_path / "prediction.csv"
    prediction.write_bytes(b"prediction")
    import hashlib
    payload = {
        "exit_code": 0,
        "weight_sha256": hashlib.sha256(b"weight").hexdigest(),
        "prediction_sha256": hashlib.sha256(b"prediction").hexdigest(),
    }
    (run_dir / "train_complete.json").write_text(json.dumps(payload), encoding="utf-8")
    assert completed_oof_run(run_dir, prediction)
    prediction.write_bytes(b"changed")
    assert not completed_oof_run(run_dir, prediction)
