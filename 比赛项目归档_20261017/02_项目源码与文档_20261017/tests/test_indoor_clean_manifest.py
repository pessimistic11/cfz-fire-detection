"""Unit tests for scripts.indoor_clean.manifest."""
from __future__ import annotations

import json

from scripts.indoor_clean.manifest import (
    CSV_HEADER,
    ManifestRow,
    build_csv_line,
    write_manifest_csv,
    write_split_summary,
)
from scripts.indoor_clean.sha import stream_sha256


def _row(path: str = "images/a__b.jpg") -> ManifestRow:
    return ManifestRow(
        relative_path=path,
        sha256="a" * 64,
        dhash64="0" * 16,
        label=1,
        source_id="abc" + "0" * 13,
        family="indoor",
        split="train",
        width=200,
        height=100,
        box_count=2,
    )


def test_csv_header_order() -> None:
    assert CSV_HEADER == (
        "relative_path",
        "sha256",
        "dhash64",
        "label",
        "source_id",
        "family",
        "split",
        "imgsz",
        "box_count",
    )


def test_build_csv_line_quoting_disabled() -> None:
    line = build_csv_line(_row())
    parts = line.split(",")
    assert len(parts) == 9
    assert parts[0] == "images/a__b.jpg"
    assert parts[3] == "1"  # label


def test_build_csv_line_includes_imgsz_wxh() -> None:
    line = build_csv_line(_row())
    assert "200x100" in line


def test_write_manifest_csv_sorts_by_relative_path(tmp_path: Path) -> None:
    rows = [
        ManifestRow(
            relative_path="images/z__a.jpg",
            sha256="a" * 64, dhash64="0" * 16, label=0,
            source_id="0" * 16, family="indoor", split="holdout",
            width=100, height=100, box_count=0,
        ),
        _row("images/a__b.jpg"),
    ]
    digest, count = write_manifest_csv(tmp_path / "m.csv", rows)
    assert count == 2
    text = (tmp_path / "m.csv").read_text(encoding="utf-8").splitlines()
    assert text[0] == ",".join(CSV_HEADER)
    assert text[1].startswith("images/a__b.jpg,")
    assert text[2].startswith("images/z__a.jpg,")
    assert digest == stream_sha256(tmp_path / "m.csv")
    assert (tmp_path / "m.csv.sha256").exists()


def test_write_manifest_csv_quarantine_label_emitted_as_string(tmp_path: Path) -> None:
    rows = [ManifestRow(
        relative_path="images/q.jpg",
        sha256="b" * 64, dhash64="1" * 16, label="quarantine",
        source_id="0" * 16, family="indoor", split="quarantine",
        width=64, height=64, box_count=0,
    )]
    write_manifest_csv(tmp_path / "q.csv", rows)
    text = (tmp_path / "q.csv").read_text(encoding="utf-8")
    assert ",quarantine," in text


def test_write_split_summary_round_trip(tmp_path: Path) -> None:
    rows_train = [_row("images/t__a.jpg"), _row("images/t__b.jpg")]
    rows_holdout = [_row("images/h__a.jpg")]
    summary = write_split_summary(
        tmp_path / "summary.json",
        source_pool="F:/pool",
        salt="indoor_clean_2026_07_26",
        extracted_at_utc="2026-07-26T00:00:00Z",
        counts={"train": 2, "holdout": 1, "quarantine": 0, "total": 3},
        train_rows=rows_train,
        holdout_rows=rows_holdout,
        train_manifest_sha256="t" * 64,
        holdout_manifest_sha256="h" * 64,
        quarantined=[],
    )
    body = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert body["train_manifest_sha256"] == "t" * 64
    assert body["holdout_manifest_sha256"] == "h" * 64
    assert body["counts"] == {"train": 2, "holdout": 1, "quarantine": 0, "total": 3}
    assert summary["schema"] == "indoor_clean.v1"