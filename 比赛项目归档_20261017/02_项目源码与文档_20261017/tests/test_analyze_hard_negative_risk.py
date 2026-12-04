"""Test analyze_hard_negative_risk categorization."""
import sys
import csv
import tempfile
from pathlib import Path

sys.path.insert(0, ".")
from scripts.analyze_hard_negative_risk import main as _mod_main
import argparse


def _write_scores(rows: list[dict], p: Path) -> None:
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file_name", "true_label", "pred", "category"])
        w.writeheader()
        for r in rows:
            w.writerow(r)


def test_no_high_risk_fp_writes_safe_message():
    with tempfile.TemporaryDirectory() as td:
        scores = Path(td) / "scores.csv"
        out = Path(td) / "out.md"
        rows = [{"file_name": "a.jpg", "true_label": 0, "pred": 1,
                 "category": "smoke_with_flame"}] * 3
        _write_scores(rows, scores)
        from scripts.analyze_hard_negative_risk import main as _main
        import sys
        sys.argv = ["analyze_hard_negative_risk", "--scores", str(scores), "--out", str(out)]
        _main()
        # Assert BEFORE tempdir is destroyed.
        text = out.read_text(encoding="utf-8")
        assert "✅" in text
        assert "⚠️" not in text


def test_high_risk_fp_triggers_warning():
    with tempfile.TemporaryDirectory() as td:
        scores = Path(td) / "scores.csv"
        out = Path(td) / "out.md"
        rows = [{"file_name": "a.jpg", "true_label": 0, "pred": 1,
                 "category": "smoke_no_flame"}] * 2
        _write_scores(rows, scores)
        from scripts.analyze_hard_negative_risk import main as _main
        import sys
        sys.argv = ["analyze_hard_negative_risk", "--scores", str(scores), "--out", str(out)]
        _main()
        text = out.read_text(encoding="utf-8")
        assert "⚠️" in text


def test_per_category_counts():
    with tempfile.TemporaryDirectory() as td:
        scores = Path(td) / "scores.csv"
        out = Path(td) / "out.md"
        rows = ([{"file_name": f"p_{i}", "true_label": 1, "pred": 1,
                  "category": "clear_flame"} for i in range(3)] +
                [{"file_name": f"n_{i}", "true_label": 0, "pred": 1,
                  "category": "smoke_no_flame"} for i in range(2)] +
                [{"file_name": f"f_{i}", "true_label": 1, "pred": 0,
                  "category": "small_far_fire"} for i in range(4)])
        _write_scores(rows, scores)
        from scripts.analyze_hard_negative_risk import main as _main
        import sys
        sys.argv = ["analyze_hard_negative_risk", "--scores", str(scores), "--out", str(out)]
        _main()
        text = out.read_text(encoding="utf-8")
        assert "clear_flame" in text
        assert "smoke_no_flame" in text
        assert "small_far_fire" in text


if __name__ == "__main__":
    test_no_high_risk_fp_writes_safe_message()
    test_high_risk_fp_triggers_warning()
    test_per_category_counts()
    print("all tests passed")