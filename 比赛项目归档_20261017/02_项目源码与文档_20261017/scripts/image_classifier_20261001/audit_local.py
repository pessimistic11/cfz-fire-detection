"""Final local preservation audit, never recurse into protected/external roots."""
from __future__ import annotations

import subprocess
from pathlib import Path

from .common import complete_stage, new_stage, read_csv, read_json, sha256, verified_stage, write_json


def audit(project, snapshot, output):
    project, snapshot = Path(project), Path(snapshot)
    stored = read_json(snapshot/"snapshot_manifest.json")
    if not stored["verified"]:
        raise ValueError("unverified snapshot")
    approved = {"README.md", "CLAUDE.md", "docs/PROJECT_STRUCTURE.md", "docs/coordination/项目当前状态.md", "scripts/school_selection/official_json.py"}
    migrations = read_json(snapshot/"migrations.json")
    approved.update(r["old_path"] for r in migrations)
    differences = []
    for row in stored["files"]:
        backup, original = snapshot/"files"/row["path"], project/row["path"]
        if backup.stat().st_size != row["bytes"] or sha256(backup) != row["sha256"]:
            raise ValueError("snapshot damaged: "+row["path"])
        if not original.is_file():
            raise ValueError("original asset missing: "+row["path"])
        if sha256(original) != row["sha256"]:
            cache = "__pycache__" in row["path"] or ".pytest_cache" in row["path"]
            differences.append({"path": row["path"], "expected_change": row["path"] in approved or cache})
    if any(not r["expected_change"] for r in differences):
        raise ValueError("unexplained original file changes: "+str(differences))
    for move in migrations:
        if sha256(project/move["new_path"]) != move["sha256"]:
            raise ValueError("archived original changed: "+move["new_path"])
    frozen_path = project/"configs/frozen_candidates/20260830_n3_submission_baseline.json"
    frozen = read_json(frozen_path)
    hashes = {}
    for row in frozen["weights"]+frozen["configs"]:
        path = row.get("repo_path", row.get("path"))
        hashes[path] = sha256(project/path)
        if hashes[path] != row["sha256"]:
            raise ValueError("frozen asset changed: "+path)
    rows = read_csv(project/"data/n3_20260820/official1100_grouped_folds.csv")
    labels = read_json(project/"train/train_image.json")
    if len(rows) != 1100 or set(labels) != {r["file_name"] for r in rows}:
        raise ValueError("official coverage changed")
    for row in rows:
        if sha256(project/"train/images"/row["file_name"]) != row["sha256"] or labels[row["file_name"]] != int(row["label"]):
            raise ValueError("official image/label changed")
    verified_stage("F:/AI/fire_project/runs/diagnosis_20261001_final")
    verified_stage("F:/AI/fire_project/runs/dino_engineering_smoke_20261001")
    stage = new_stage(output)
    current = subprocess.check_output(["git", "status", "--porcelain=v1", "-z"], cwd=project)
    (stage/"git_status_after.bin").write_bytes(current)
    record = {"snapshot_files_verified": len(stored["files"]), "original_assets_preserved": True, "official_images_verified": len(rows),
              "official_positive": sum(labels.values()), "official_negative": len(labels)-sum(labels.values()),
              "n3_hashes": hashes, "n3_frozen_manifest_sha256": sha256(frozen_path), "migrations_verified": len(migrations),
              "known_original_changes": differences, "cleanup_stash_reset_or_staging": False,
              "git_status_before_sha256": sha256(snapshot/"git_status_before.bin"), "git_status_after_sha256": sha256(stage/"git_status_after.bin"),
              "scope": "preservation only; formal experiment and resource facts belong to the independently verified execution record"}
    write_json(stage/"preservation_audit.json", record)
    complete_stage(stage, {"snapshot": sha256(snapshot/"snapshot_manifest.json"), "migrations": sha256(snapshot/"migrations.json")})
    return record


if __name__ == "__main__":
    import argparse, json, sys
    if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--project", type=Path, default=Path.cwd())
    p.add_argument("--snapshot", type=Path, required=True); p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(); print(json.dumps(audit(a.project, a.snapshot, a.output), ensure_ascii=False, indent=2))
