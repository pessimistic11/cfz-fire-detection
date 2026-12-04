from pathlib import Path

import pytest

from scripts.n3_prepare_grouped_oof import (
    fold_summary,
    hamming_hex,
    source_family,
)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("20250526_firesmoke_00019.jpg", "20250526_firesmoke"),
        ("20260116_fs_sjt_00356.jpg", "20260116_fs_sjt"),
        ("20260320_sjt_fs_1605.jpg", "20260320_sjt_fs"),
        ("raw_fire_relabel_dp_20597.png", "raw_fire_relabel_dp"),
        ("0ceaac62c19eb77b75d3d34475d3615e_07500.jpg", "0ceaac62c19eb77b75d3d34475d3615e"),
    ],
)
def test_source_family(name, expected):
    assert source_family(name) == expected


def test_unknown_family_rejected():
    with pytest.raises(ValueError, match="unrecognized"):
        source_family("mystery.jpg")


def test_hamming_hex():
    assert hamming_hex("0000000000000000", "000000000000000f") == 4


def test_fold_summary_keeps_family_whole():
    rows = [
        {"file_name": "a", "label": 1, "source_family": "x", "fold": 0},
        {"file_name": "b", "label": 0, "source_family": "x", "fold": 0},
        {"file_name": "c", "label": 1, "source_family": "y", "fold": 1},
    ]
    summary = fold_summary(rows)
    assert summary[0]["held_out_source_families"] == ["x"]
    assert summary[0]["val_n"] == 2
    assert summary[1]["held_out_source_families"] == ["y"]
