"""Test bootstrap CI correctness on synthetic predictions."""
import csv
import json
import tempfile
from pathlib import Path
import sys

sys.path.insert(0, ".")
from scripts.bootstrap_metric_ci import bootstrap_ci


def make_scores_csv(rows: list[dict], p: Path) -> None:
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file_name", "true_label", "pred"])
        w.writeheader()
        for r in rows:
            w.writerow(r)


def test_perfect_separation_ci_brackets_point():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "scores.csv"
        make_scores_csv([{"file_name": f"img_{i}", "true_label": 1, "pred": 1}
                         for i in range(50)] +
                        [{"file_name": f"img_{i+50}", "true_label": 0, "pred": 0}
                         for i in range(50)], p)
        r = bootstrap_ci(p, n_resamples=500, seed=42)
    assert r["n"] == 100
    assert r["point"]["f1"] == 1.0
    assert r["f1_ci"][0] >= 0.99
    assert r["f1_ci"][1] <= 1.01


def test_all_wrong_ci_brackets_near_zero():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "scores.csv"
        make_scores_csv([{"file_name": f"img_{i}", "true_label": 1, "pred": 0}
                         for i in range(50)] +
                        [{"file_name": f"img_{i+50}", "true_label": 0, "pred": 1}
                         for i in range(50)], p)
        r = bootstrap_ci(p, n_resamples=500, seed=42)
    assert r["point"]["f1"] == 0.0
    assert r["f1_ci"][1] <= 0.01


def test_imbalanced_with_some_fp_wider_ci():
    """With imbalance + some noise, the 95% CI is non-zero.

    (Pure 90%-pos + all-TP → no variance. We add 10 FPs to introduce CI spread.)
    """
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "scores.csv"
        # 90% positive with some FPs to add variance
        rows = ([{"file_name": f"p_{i}", "true_label": 1, "pred": 1}
                 for i in range(80)] +
                [{"file_name": f"n_{i}", "true_label": 0, "pred": 1}
                 for i in range(10)] +
                [{"file_name": f"m_{i}", "true_label": 1, "pred": 0}
                 for i in range(10)])
        make_scores_csv(rows, p)
        r = bootstrap_ci(p, n_resamples=500, seed=42)
    width = r["f1_ci"][1] - r["f1_ci"][0]
    # CI should be non-zero (has variance due to FPs and FNs).
    assert width > 0.0


if __name__ == "__main__":
    test_perfect_separation_ci_brackets_point()
    test_all_wrong_ci_brackets_near_zero()
    test_imbalanced_with_some_fp_wider_ci()
    print("all tests passed")