import csv

from scripts.n3_calibrate_oof import SEEDS, calibrate, choose_threshold, metrics, threshold_plateaus


def test_metrics_competition_definition():
    result = metrics([1, 1, 0, 0], [0.9, 0.4, 0.6, 0.1], 0.5)
    assert result["tp"] == 1
    assert result["fp"] == 1
    assert result["fn"] == 1
    assert result["tn"] == 1
    assert result["f1"] == 0.5


def test_choose_threshold_maximizes_f1_and_uses_plateau_midpoint():
    result = choose_threshold([0, 1, 1, 0], [0.1, 0.8, 0.9, 0.2])["selected"]
    assert result["f1"] == 1.0
    assert 0.2 < result["threshold"] < 0.8
    assert result["threshold"] == 0.5


def test_threshold_plateaus_cover_extremes():
    candidates = threshold_plateaus([0.2, 0.8])
    assert candidates[0]["plateau_lower_exclusive"] == 0.0
    assert candidates[-1]["plateau_upper_inclusive"] == 1.0


def test_calibrate_strict_1100_member_end_to_end(tmp_path):
    manifest = tmp_path / "folds.csv"
    prediction_dir = tmp_path / "predictions"
    prediction_dir.mkdir()
    rows = []
    for index in range(1100):
        rows.append({
            "file_name": f"image_{index:04d}.jpg", "label": int(index % 4 != 0),
            "source_family": f"family{index % 5}", "fold": index % 5,
        })
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for fold in range(5):
        subset = [row for row in rows if row["fold"] == fold]
        for seed in SEEDS:
            path = prediction_dir / f"fold{fold}_seed{seed}.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["file_name", "true_label", "max_conf"])
                writer.writeheader()
                for row in subset:
                    writer.writerow({
                        "file_name": row["file_name"], "true_label": row["label"],
                        "max_conf": 0.9 if row["label"] else 0.1,
                    })
    payload, pooled = calibrate(manifest, prediction_dir, bootstrap_samples=10)
    assert len(pooled) == 1100
    assert payload["pooled_oof_metrics"]["f1"] == 1.0
    assert 0.1 < payload["threshold"] < 0.9
