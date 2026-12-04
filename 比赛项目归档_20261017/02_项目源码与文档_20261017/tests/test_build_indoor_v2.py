import pytest

from scripts.build_indoor_v2 import (
    assign_isolated_splits,
    clip_box,
    visual_components_for_stem,
    write_data_yaml,
)
from scripts.indoor_clean.labels import YoloBox


def _row(row_id: str, stem: str, phash: str, dhash: str):
    return {
        "row_id": row_id,
        "source_stem": stem,
        "phash64": phash,
        "dhash64": dhash,
    }


def test_clip_box_clips_edges_and_rejects_empty() -> None:
    clipped = clip_box(YoloBox(0, 0.05, 0.5, 0.2, 0.4))
    assert clipped is not None
    assert (clipped.cx, clipped.cy, clipped.w, clipped.h) == pytest.approx(
        (0.075, 0.5, 0.15, 0.4)
    )
    assert clip_box(YoloBox(0, 0.0, 0.0, 0.0, 0.0)) is None
    in_bounds = YoloBox(0, 0.5, 0.5, 0.2, 0.4)
    assert clip_box(in_bounds) is in_bounds


def test_visual_components_split_same_stem_visual_collision() -> None:
    rows = [
        _row("a", "same", "0000000000000000", "0000000000000000"),
        _row("b", "same", "0000000000000001", "0000000000000001"),
        _row("c", "same", "ffffffffffffffff", "ffffffffffffffff"),
    ]
    components = visual_components_for_stem(rows)
    assert sorted(sorted(row["row_id"] for row in group) for group in components) == [["a", "b"], ["c"]]


def test_assign_isolated_splits_keeps_hash_neighbors_and_stems_together() -> None:
    rows = [
        _row("a", "x", "0000000000000000", "0000000000000000"),
        _row("b", "y", "0000000000000001", "ffffffffffffffff"),
        _row("c", "x", "ffffffffffffffff", "ffffffffffffffff"),
    ]
    splits, components = assign_isolated_splits(rows, salt="test")
    assert len(set(splits.values())) == 1
    assert components["a"] == components["b"] == components["c"]


def test_write_data_yaml_uses_final_absolute_root(tmp_path) -> None:
    path = tmp_path / "data.yaml"
    write_data_yaml(path, dataset_root=tmp_path / "final")
    assert f"path: {(tmp_path / 'final').resolve().as_posix()}" in path.read_text(
        encoding="utf-8"
    )
