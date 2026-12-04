import csv
from pathlib import Path

from scripts.n5_cloud_runner import prepare_data_yaml


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_hard_negative_runtime_list_repeats_only_training_members(tmp_path):
    bundle = tmp_path / "bundle"
    output = tmp_path / "output"
    official = []
    for fold in range(5):
        official.append(
            {"file_name": f"{fold}.jpg", "label": fold % 2, "source_family": f"family{fold}", "fold": fold}
        )
    # The production loader requires 1100 members; repeat unique names within each isolated source.
    official = []
    for index in range(1100):
        fold = index % 5
        official.append(
            {"file_name": f"{index}.jpg", "label": index % 2, "source_family": f"family{fold}", "fold": fold}
        )
    write_csv(bundle / "manifests" / "official1100_grouped_folds.csv", official)
    training = []
    for row in official:
        if int(row["fold"]) != 2:
            training.append({**row, "repeat_count": 2 if row["file_name"] == "0.jpg" else 1})
    write_csv(bundle / "n5_data" / "fold_manifests" / "fold2_train_h.csv", training)
    (bundle / "dataset" / "images" / "all").mkdir(parents=True)
    yaml_path, val_rows, effective = prepare_data_yaml(bundle, output, "N5.H", 2)
    assert yaml_path.is_file()
    assert len(val_rows) == 220
    assert effective == 881
    train_lines = (output / "runtime_splits" / "N5_H" / "fold2_train.txt").read_text(encoding="utf-8").splitlines()
    assert sum(line.endswith("/0.jpg") for line in train_lines) == 2
    assert not any(line.endswith("/2.jpg") for line in train_lines)
