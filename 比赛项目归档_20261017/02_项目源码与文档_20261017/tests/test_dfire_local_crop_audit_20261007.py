"""Synthetic-only crop retrieval checks; no dataset or model is opened."""

import hashlib
import random

import numpy as np
from PIL import Image
import pytest

from scripts.dfire_local_preparation_20261007.crop import (
    CropCandidateIndex,
    crop_hashes,
    hamming64,
    phash_image,
)


def reference(name, value, kind="official", view="full"):
    return {
        "kind": kind,
        "file_name": name,
        "sha256": hashlib.sha256(name.encode()).hexdigest(),
        "phash64": f"{value:016x}",
        "view": view,
    }


def synthetic_image(seed=7107, size=(320, 240)):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8))


def test_matches_existing_dct_protocol_on_synthetic_path(tmp_path):
    from scripts.external_data_audit_20261007.run import phash

    image = synthetic_image()
    path = tmp_path / "synthetic.png"
    image.save(path)
    assert phash_image(image) == phash(path)


def test_fixed_six_original_coordinate_boxes_without_exif_transpose():
    image = synthetic_image(size=(101, 67))
    image.getexif()[274] = 6
    rows = crop_hashes(image)
    assert [(row["view"], row["box"]) for row in rows] == [
        ("center_80", [10, 7, 90, 60]),
        ("center_60", [20, 13, 80, 53]),
        ("top_left_60", [0, 0, 60, 40]),
        ("top_right_60", [41, 0, 101, 40]),
        ("bottom_left_60", [0, 27, 60, 67]),
        ("bottom_right_60", [41, 27, 101, 67]),
    ]
    assert image.size == (101, 67)
    for row in rows:
        assert row["phash64"] == phash_image(image.crop(row["box"]))


def test_crop_pair_found_when_full_image_distance_exceeds_eight(tmp_path):
    original = synthetic_image()
    original_path = tmp_path / "original.png"
    original.save(original_path)
    crop = crop_hashes(original)[1]
    cropped = original.crop(crop["box"])
    crop_path = tmp_path / "center_crop.png"
    cropped.save(crop_path)
    assert hamming64(phash_image(original), phash_image(cropped)) > 8
    ref = reference("synthetic_original.png", int(crop["phash64"], 16), view=crop["view"])
    match = CropCandidateIndex([ref]).query(phash_image(cropped))
    assert len(match) == 1
    assert match[0]["distance"] == 0
    assert match[0]["reference_view"] == "center_60"
    assert match[0]["review_required"] is True
    assert match[0]["decision"] == "pending"
    assert "training_allowed" not in match[0]
    assert "is_duplicate" not in match[0]


def test_four_five_boundary_and_band_collision_filter():
    # Both refs share several bands with query zero; exact filtering must reject 5.
    index = CropCandidateIndex([reference("four.png", 0b1111), reference("five.png", 0b11111)])
    assert [(m["reference_file_name"], m["distance"]) for m in index.query("0000000000000000")] == [("four.png", 4)]


def test_index_matches_exhaustive_search_for_near_pairs_and_arbitrary_pairs():
    rng = random.Random(7107)
    query_values = [rng.getrandbits(64) for _ in range(16)]
    values = [rng.getrandbits(64) for _ in range(32)]
    for query in query_values:
        for distance in range(6):
            value = query
            for bit in rng.sample(range(64), distance):
                value ^= 1 << bit
            values.append(value)
    refs = [reference(f"image_{i:03}.png", value) for i, value in enumerate(values)]
    index = CropCandidateIndex(refs)
    for value in query_values:
        expected = {
            (ref["file_name"], (value ^ int(ref["phash64"], 16)).bit_count())
            for ref in refs if (value ^ int(ref["phash64"], 16)).bit_count() <= 4
        }
        assert {(m["reference_file_name"], m["distance"]) for m in index.query(f"{value:016x}")} == expected


def test_duplicate_references_and_input_order_are_stable():
    refs = [reference("z.png", 0), reference("a.png", 0), reference("a.png", 0), reference("a.png", 0, view="center_60")]
    first = CropCandidateIndex(refs)
    second = CropCandidateIndex(list(reversed(refs)))
    assert len(first) == len(second) == 3
    assert first.query("0000000000000000") == second.query("0000000000000000")
    assert [(m["reference_file_name"], m["reference_view"]) for m in first.query("0000000000000000")] == [
        ("a.png", "center_60"), ("a.png", "full"), ("z.png", "full")
    ]


def test_tiny_grayscale_keeps_six_views_and_no_release_interface():
    rows = crop_hashes(Image.new("L", (1, 1), 127))
    assert len(rows) == 6
    assert all(row["box"] == [0, 0, 1, 1] for row in rows)
    assert len({row["phash64"] for row in rows}) == 1
    index = CropCandidateIndex([reference("flat.png", int(rows[0]["phash64"], 16))])
    assert not hasattr(index, "release")
    assert not hasattr(index, "publish")
    assert all(match["decision"] == "pending" for match in index.query(rows[0]["phash64"]))


@pytest.mark.parametrize("bad", ["0", "f" * 17, "x" * 16, 0, True])
def test_invalid_query_hash_rejected(bad):
    with pytest.raises(ValueError):
        CropCandidateIndex([]).query(bad)


@pytest.mark.parametrize("field,bad", [("sha256", "bad"), ("phash64", "bad"), ("kind", ""), ("file_name", None), ("view", "")])
def test_invalid_reference_rejected(field, bad):
    ref = reference("synthetic.png", 0)
    ref[field] = bad
    with pytest.raises(ValueError):
        CropCandidateIndex([ref])


@pytest.mark.parametrize("box", [[0, 0, 0, 1], [-1, 0, 1, 1], [0, 0, 1], [0, 0, True, 1]])
def test_invalid_query_box_rejected(box):
    with pytest.raises(ValueError):
        CropCandidateIndex([]).query("0000000000000000", query_box=box)
