"""Build a self-contained /root-relative upload ZIP for Qwen mixed pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_ROOT = Path(r"F:\AI\fire_project\datasets\fire_yolo\images")
INDOOR_ROOT = Path(r"F:\AI\fire_project\datasets\indoor_v2_20260810\train")
MIXED_MANIFEST = REPO_ROOT / "data" / "training" / "qwen_mixed_pilot_v1_20260813" / "manifest.jsonl"
OUTPUT = Path(r"F:\AI\fire_project\cloud_upload\qwen_mixed_pilot_v1_20260813.zip")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_members(repo_root: Path, official_root: Path, indoor_root: Path, manifest: Path) -> list[tuple[Path, str]]:
    records = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    members: list[tuple[Path, str]] = []
    for path in sorted((repo_root / "scripts").rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix in {".py", ".sh"}:
            members.append((path, f"fire_project/{path.relative_to(repo_root).as_posix()}"))
    for relative in (
        Path("data/training/qwen_mixed_pilot_v1_20260813/manifest.jsonl"),
        Path("data/training/qwen_mixed_pilot_v1_20260813/summary.json"),
        Path("data/derived/fire_yolo_val/manifest.csv"),
        Path("requirements-train-cloud.txt"),
    ):
        path = repo_root / relative
        members.append((path, f"fire_project/{relative.as_posix()}"))
    for split in ("train", "val"):
        for path in sorted((official_root / split).iterdir(), key=lambda item: item.name.casefold()):
            if path.is_file():
                members.append((path, f"data/fire_yolo/images/{split}/{path.name}"))
    indoor_names = sorted({row["file_name"] for row in records if row["source"] == "indoor"})
    for name in indoor_names:
        path = indoor_root / name
        members.append((path, f"data/indoor_v2_20260810/train/{Path(name).as_posix()}"))
    missing = [str(path) for path, _ in members if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"bundle inputs missing: {missing[:10]}")
    archive_names = [name for _, name in members]
    if len(archive_names) != len(set(archive_names)):
        raise ValueError("bundle archive paths are not unique")
    return members


def build_bundle(output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"refuse existing output: {output}")
    members = collect_members(REPO_ROOT, OFFICIAL_ROOT, INDOOR_ROOT, MIXED_MANIFEST)
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for source, archive_name in members:
            archive.write(source, archive_name)
    counts = {
        "official_train_images": sum(name.startswith("data/fire_yolo/images/train/") for _, name in members),
        "official_val_images": sum(name.startswith("data/fire_yolo/images/val/") for _, name in members),
        "indoor_selected_images": sum(name.startswith("data/indoor_v2_20260810/train/images/") for _, name in members),
    }
    summary = {
        "kind": "qwen_mixed_pilot_cloud_upload_bundle",
        "zip": str(output), "zip_size": output.stat().st_size,
        "zip_sha256": sha256_file(output), "member_count": len(members),
        **counts,
        "extract_command": f"cd /root && unzip -q {output.name}",
        "server_syntax_check": "bash -n /root/fire_project/scripts/cloud/qwen2vl_mixed_pilot_dual_seed_runner.sh && bash -n /root/fire_project/scripts/cloud/monitor_qwen_runs_5min.sh",
    }
    summary_path = output.with_suffix(".manifest.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    print(json.dumps(build_bundle(args.output), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
