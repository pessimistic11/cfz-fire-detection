"""Test compare_candidates_blind: side-by-side + overlap vs base."""
import sys
import csv
import json
import tempfile
from pathlib import Path

sys.path.insert(0, ".")
from scripts.compare_candidates_blind import compare, overlap_stats


def _write_scores(p: Path, rows: list[dict]) -> None:
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file_name", "true_label", "final_pred"])
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _write_report(p: Path, candidate: str) -> None:
    p.write_text(json.dumps({
        "candidate": candidate,
        "eval_pool": "blind_val_v1_dev",
        "n_total": 100, "n_pos": 50, "n_neg": 50,
        "overall": {"f1": 0.85, "precision": 0.9, "recall": 0.8,
                    "tp": 40, "fp": 5, "fn": 10, "tn": 45, "n": 100},
        "per_category": {},
    }, indent=2))


def test_compare_keeps_all_filenames_from_any_candidate():
    """compare() should retain every filename that appears in any candidate's scores."""
    with tempfile.TemporaryDirectory() as td:
        rep_a = Path(td) / "rep_a"; rep_b = Path(td) / "rep_b"
        rep_a.mkdir(); rep_b.mkdir()
        _write_report(rep_a / "report.json", "A")
        _write_report(rep_b / "report.json", "B")
        _write_scores(rep_a / "per_image_scores.csv", [
            {"file_name": "shared.jpg", "true_label": 1, "final_pred": 0},
            {"file_name": "only_a.jpg", "true_label": 1, "final_pred": 1},
        ])
        _write_scores(rep_b / "per_image_scores.csv", [
            {"file_name": "shared.jpg", "true_label": 1, "final_pred": 1},
            {"file_name": "only_b.jpg", "true_label": 0, "final_pred": 0},
        ])
        reports = {"A": json.loads((rep_a / "report.json").read_text()),
                   "B": json.loads((rep_b / "report.json").read_text())}
        paths = {"A": rep_a / "report.json", "B": rep_b / "report.json"}
        per_image = compare(reports, paths)
    # All three files should be present (union semantics), with the missing
    # candidate's score filled in by compare() via setdefault.
    assert "shared.jpg" in per_image
    assert "only_a.jpg" in per_image
    assert "only_b.jpg" in per_image
    # For "only_a.jpg" candidate B has no record; should be absent from
    # per_image["only_a.jpg"]["B"].
    assert "B" not in per_image["only_a.jpg"]
    assert "A" not in per_image["only_b.jpg"]


def test_overlap_counts_recovered_and_lost():
    per_image = {
        "x.jpg": {"A": {"pred": 0, "true": 1}, "B": {"pred": 1, "true": 1}},  # A NO → B YES → recovered
        "y.jpg": {"A": {"pred": 1, "true": 1}, "B": {"pred": 0, "true": 1}},  # A YES → B NO → lost
        "z.jpg": {"A": {"pred": 0, "true": 0}, "B": {"pred": 1, "true": 0}},  # new FP
        "w.jpg": {"A": {"pred": 0, "true": 0}, "B": {"pred": 0, "true": 0}},  # TN agree
    }
    ov = overlap_stats(per_image, base="A", others=["B"])
    assert ov["B"]["recovered_fns"] == 1
    assert ov["B"]["lost_tps"] == 1
    assert ov["B"]["new_fps"] == 1
    assert ov["B"]["true_neg_agree"] == 1


if __name__ == "__main__":
    test_compare_aligns_predictions_by_filename()
    test_overlap_counts_recovered_and_lost()
    print("all tests passed")