import pytest

from scripts.build_qwen_pilot_manifest import (
    derive_family,
    image_names_from_dir,
    select_stratified_pilot,
)


def _records():
    records = []
    for label in (0, 1):
        for family in ("family_a", "family_b", "family_c"):
            for index in range(4):
                records.append({
                    "file_name": f"{family}_{label}_{index}.jpg",
                    "label": label,
                    "family": family,
                    "source": "official_train",
                })
    return records


def test_derive_family_for_official_prefixes():
    assert derive_family({"file_name": "20250526_firesmoke_00001.jpg"}) == "20250526_firesmoke"
    assert derive_family({"file_name": "raw_fire_relabel_dp_20369.jpg"}) == "raw_fire_relabel_dp"


def test_select_stratified_pilot_is_balanced_and_deterministic():
    first, summary = select_stratified_pilot(
        _records(), positive_count=6, negative_count=6, seed=17,
    )
    second, _ = select_stratified_pilot(
        _records(), positive_count=6, negative_count=6, seed=17,
    )

    assert [row["file_name"] for row in first] == [row["file_name"] for row in second]
    assert summary["selected_by_label"] == {"0": 6, "1": 6}
    assert all(
        summary["selected_by_label_family"][f"label={label}|family={family}"] == 2
        for label in (0, 1)
        for family in ("family_a", "family_b", "family_c")
    )


def test_select_stratified_pilot_honors_exclusions():
    excluded = {"family_a_1_0.jpg", "family_b_0_0.jpg"}

    selected, summary = select_stratified_pilot(
        _records(),
        positive_count=3,
        negative_count=3,
        seed=3,
        excluded_files=excluded,
    )

    assert not excluded.intersection(row["file_name"] for row in selected)
    assert summary["excluded_records"] == 2


def test_select_stratified_pilot_does_not_overweight_small_family():
    records = []
    for index in range(90):
        records.append({"file_name": f"large_1_{index}.jpg", "label": 1, "family": "large"})
    for index in range(10):
        records.append({"file_name": f"small_1_{index}.jpg", "label": 1, "family": "small"})
    for index in range(50):
        records.append({"file_name": f"neg_0_{index}.jpg", "label": 0, "family": "negative"})

    _, summary = select_stratified_pilot(
        records, positive_count=20, negative_count=10, seed=8,
    )

    small_count = summary["selected_by_label_family"]["label=1|family=small"]
    assert 1 <= small_count <= 3


def test_select_stratified_pilot_rejects_insufficient_label():
    with pytest.raises(ValueError, match="可用样本不足"):
        select_stratified_pilot(
            _records(), positive_count=20, negative_count=2, seed=1,
        )


def test_select_stratified_pilot_rejects_duplicate_file_names():
    records = _records()
    records.append(dict(records[0]))

    with pytest.raises(ValueError, match="重复文件名"):
        select_stratified_pilot(
            records, positive_count=2, negative_count=2, seed=1,
        )


def test_image_names_from_dir_uses_only_supported_image_files(tmp_path):
    (tmp_path / "keep.jpg").write_bytes(b"jpg")
    (tmp_path / "keep.PNG").write_bytes(b"png")
    (tmp_path / "ignore.txt").write_text("x", encoding="utf-8")

    assert image_names_from_dir(tmp_path) == {"keep.jpg", "keep.PNG"}


def test_image_names_from_dir_rejects_missing_directory(tmp_path):
    with pytest.raises(ValueError, match="不是目录"):
        image_names_from_dir(tmp_path / "missing")
