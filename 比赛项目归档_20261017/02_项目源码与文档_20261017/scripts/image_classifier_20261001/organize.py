"""Conservative workspace catalog and snapshot-backed document migration."""
from __future__ import annotations

import fnmatch
import os
from collections import Counter
from pathlib import Path

from .common import new_stage, read_json, sha256, write_csv, write_json

PROTECTED = {".git", ".secrets", "private", ".venv", ".venv-school-demo", "venv", "env"}


def category(relative):
    lower = relative.lower()
    if any(part in {"__pycache__", ".pytest_cache", "node_modules", ".firecrawl", ".agent_tmp"} for part in Path(relative).parts) or lower.endswith((".pyc", ".pyo")):
        return "regenerable_cache"
    if lower.startswith(("train/", "models/n3_final/", "scripts/school_selection/", "configs/frozen_candidates/")) or relative in {"README.md", "CLAUDE.md", "AGENTS.md", "启动演示.bat"}:
        return "current_runtime"
    if lower.startswith(("scripts/image_classifier_20261001/", "configs/image_classifier_20261001", "data/n3_20260820/")) or relative == "requirements-image-classifier.txt" or relative.startswith("tests/test_image_classifier"):
        return "current_research"
    if lower.startswith("docs/coordination/") and "20261001" in lower and "/archive/" not in lower:
        return "current_research"
    if relative in {"docs/coordination/项目当前状态.md", "docs/coordination/文档索引.md", "docs/PROJECT_STRUCTURE.md"}:
        return "current_runtime"
    if lower.startswith(("docs/", "官方文件/", "configs/", "reports/", "data/training/", "data/dfs_reliability_20260829/")):
        return "historical_evidence" if not relative.startswith("官方文件/") else "current_runtime"
    return "needs_verification"


def catalog(project, output, snapshot):
    project = Path(project).resolve(); snapshot = Path(snapshot).resolve()
    old = read_json(snapshot/"snapshot_manifest.json")
    if not old["verified"] or Path(old["source_root"]).resolve() != project:
        raise ValueError("verified matching snapshot required")
    stage = new_stage(output)
    entries, opaque = [], []
    frozen = read_json(project/"configs/frozen_candidates/20260830_n3_submission_baseline.json")
    core = {r.get("repo_path", r.get("path")) for r in frozen["weights"]+frozen["configs"]}
    core.add("data/n3_20260820/official1100_grouped_folds.csv")
    for base, dirs, files in os.walk(project, followlinks=False):
        for name in list(dirs):
            folder = Path(base)/name
            linked = folder.is_symlink() or bool(getattr(folder.lstat(), "st_file_attributes", 0) & 1024)
            if name.lower() in PROTECTED or "blind" in name.lower() or "lockbox" in name.lower() or linked:
                dirs.remove(name)
                opaque.append({"path": folder.relative_to(project).as_posix(), "status": "protected_or_link_not_recursed"})
        for name in files:
            path = Path(base)/name; rel = path.relative_to(project).as_posix()
            if path.is_symlink() or name.lower() == ".env" or any(fnmatch.fnmatch(name.lower(), pattern) for pattern in ["*.key", "*.secret", "credentials*", "*token*", "sdk_keys*", "oss_creds*"]):
                opaque.append({"path": rel, "status": "protected_not_read"}); continue
            entries.append({"path": rel, "bytes": path.stat().st_size, "sha256": sha256(path), "category": "current_runtime" if rel in core else category(rel), "action": "retain_path"})
    # The known official image junction is intentionally read, independently of generic traversal.
    for path in (project/"train/images").iterdir():
        if path.is_file():
            rel = "train/images/"+path.name
            if not any(r["path"] == rel for r in entries):
                entries.append({"path": rel, "bytes": path.stat().st_size, "sha256": sha256(path), "category": "current_runtime", "action": "retain_official_link"})
    write_csv(stage/"asset_inventory.csv", sorted(entries, key=lambda r: r["path"]))
    write_csv(stage/"needs_verification.csv", [r for r in entries if r["category"] == "needs_verification"])
    summary = {"snapshot": str(snapshot), "snapshot_files": len(old["files"]), "project": str(project), "files": len(entries), "categories": dict(Counter(r["category"] for r in entries)),
               "opaque_paths": opaque, "f_drive_roots": {"runs": "F:/AI/fire_project/runs", "historical_archive": "F:/AI/fire_project/c_drive_archive_20260830", "model": "F:/AI/fire_project/models/dinov2_base_f9e44c81_20261001"},
               "external_roots_recursively_scanned": False}
    write_json(stage/"inventory_summary.json", summary)
    return summary


def archive_document(project, snapshot, source, destination):
    project, snapshot = Path(project).resolve(), Path(snapshot)
    source_path, destination_path = (project/source).resolve(), (project/destination).resolve()
    if project not in source_path.parents or project not in destination_path.parents:
        raise ValueError("document paths must stay within workspace")
    stored = {r["path"]: r for r in read_json(snapshot/"snapshot_manifest.json")["files"]}
    if source not in stored or sha256(source_path) != stored[source]["sha256"] or sha256(snapshot/"files"/source) != stored[source]["sha256"]:
        raise ValueError("document not protected by identical verified snapshot")
    if destination_path.exists():
        raise FileExistsError("document archive destination exists")
    digest = sha256(source_path)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.rename(destination_path)
    if sha256(destination_path) != digest:
        raise ValueError("migration hash mismatch")
    return {"old_path": source, "new_path": destination, "sha256": digest, "reason": "superseded authority; preserve exact historical text", "restoration": "restore archived original to old path after preserving current replacement"}
