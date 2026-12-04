from pathlib import Path

from scripts.build_cloud_qwen_mixed_bundle import collect_members


def test_collect_members_includes_only_selected_indoor_images(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts" / "a.py").write_text("pass\n", encoding="utf-8")
    for relative in (
        "data/training/qwen_mixed_pilot_v1_20260813/manifest.jsonl",
        "data/training/qwen_mixed_pilot_v1_20260813/summary.json",
        "data/derived/fire_yolo_val/manifest.csv",
        "requirements-train-cloud.txt",
    ):
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n" if path.suffix != ".jsonl" else '{"source":"indoor","file_name":"images/i.jpg"}\n', encoding="utf-8")
    official = tmp_path / "official"
    for split in ("train", "val"):
        (official / split).mkdir(parents=True)
        (official / split / f"{split}.jpg").write_bytes(b"image")
    indoor = tmp_path / "indoor"
    (indoor / "images").mkdir(parents=True)
    (indoor / "images" / "i.jpg").write_bytes(b"selected")
    (indoor / "images" / "unused.jpg").write_bytes(b"unused")

    members = collect_members(repo, official, indoor, repo / "data/training/qwen_mixed_pilot_v1_20260813/manifest.jsonl")
    names = {name for _, name in members}
    assert "data/indoor_v2_20260810/train/images/i.jpg" in names
    assert "data/indoor_v2_20260810/train/images/unused.jpg" not in names
