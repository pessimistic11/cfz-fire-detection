from __future__ import annotations

from pathlib import Path

from PIL import Image

from scripts.prepare_dfs_reliability import (
    BKTree,
    deterministic_component_splits,
    near_components,
    negative_subtype,
    parse_voc,
)


def test_negative_subtype() -> None:
    assert negative_subtype(["smoke"]) == "smoke-only"
    assert negative_subtype(["other"]) == "other-only"
    assert negative_subtype(["smoke", "other"]) == "smoke+other"
    assert negative_subtype(["fire", "smoke"]) == ""


def test_parse_voc_reports_oob_and_tiny(tmp_path: Path) -> None:
    xml = tmp_path / "sample.xml"
    xml.write_text(
        """<annotation><filename>sample.jpg</filename><size><width>100</width><height>80</height></size>
        <object><name>smoke</name><bndbox><xmin>-1</xmin><ymin>2</ymin><xmax>10</xmax><ymax>8</ymax></bndbox></object>
        </annotation>""",
        encoding="utf-8",
    )
    row = parse_voc(xml, "sample.jpg", 100, 80)
    assert row["xml_parse_ok"] is True
    assert row["xml_filename_match"] is True
    assert row["xml_size_match"] is True
    assert row["out_of_bounds_bbox_count"] == 1
    assert row["tiny_bbox_count"] == 1


def test_bktree_finds_hamming_neighbors() -> None:
    tree = BKTree()
    tree.add(0, 10)
    tree.add(0b1111, 11)
    tree.add((1 << 63), 12)
    assert tree.query(0b0011, 2) == [(10, 2), (11, 2)]
    assert tree.query(0, 0) == [(10, 0)]


def test_near_components_use_transitive_closure() -> None:
    # A-B=4, B-C=4, A-C=8: all three must be one component.
    hashes = ["0000000000000000", "000000000000000f", "00000000000000ff"]
    roots, edges = near_components(hashes, threshold=4)
    assert len(set(roots)) == 1
    assert len(edges) == 2


def test_component_split_is_deterministic_and_component_isolated() -> None:
    rows = {
        f"pc_{index:03d}": [{"negative_subtype": "smoke-only"}]
        for index in range(20)
    }
    first = deterministic_component_splits(rows, seed=20260829)
    second = deterministic_component_splits(dict(reversed(list(rows.items()))), seed=20260829)
    assert first == second
    assert list(first.values()).count("stress") == 6
    assert set(first) == set(rows)
