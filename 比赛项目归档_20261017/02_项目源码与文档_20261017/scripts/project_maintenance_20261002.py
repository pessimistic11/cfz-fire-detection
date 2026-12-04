"""Read-only document naming/link checks for the project; stdlib only."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
from pathlib import Path
from urllib.parse import unquote

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POLICY = "configs/project_maintenance/naming_policy_20261002.json"
PROTECTED = {
    ".git", "blind", "lockbox", "private", ".secrets", ".ssh", ".credentials",
    ".agent_tmp", ".agents", ".claude", ".firecrawl", ".ultralytics",
    ".vscode", ".zcode", "__pycache__", ".pytest_cache", "node_modules",
}


def protected_name(name: str) -> bool:
    name = name.lower()
    return (name in PROTECTED or name.startswith(".env")
            or Path(name).suffix in {".pem", ".key", ".pfx", ".p12"}
            or any(word in name for word in ("credential", "secret", "private")))


def scan(root: Path) -> tuple[list[Path], list[str]]:
    """Do not descend into protected directories, symlinks or Windows junctions."""
    files, skipped, stack = [], [], [root]
    while stack:
        directory = stack.pop()
        for entry in sorted(os.scandir(directory), key=lambda e: e.name):
            path = Path(entry.path)
            relative = path.relative_to(root).as_posix()
            if protected_name(entry.name):
                skipped.append(relative)
                continue
            attrs = getattr(entry.stat(follow_symlinks=False), "st_file_attributes", 0)
            if entry.is_symlink() or attrs & 0x400:
                skipped.append(relative)
            elif entry.is_dir(follow_symlinks=False):
                stack.append(path)
            elif entry.is_file(follow_symlinks=False):
                files.append(path)
    return sorted(files), sorted(skipped)


def dated_name(path: Path) -> bool:
    match = re.search(r"_(\d{8})$", path.stem)
    if not match:
        return False
    try:
        dt.datetime.strptime(match[1], "%Y%m%d")
    except ValueError:
        return False
    return True


def naming_errors(root: Path, files: list[Path], policy: dict) -> list[dict]:
    historical = set(policy["existing_document_paths"])
    suffixes = set(policy["document_extensions"])
    errors = []
    for path in files:
        relative = path.relative_to(root).as_posix()
        if path.suffix.lower() not in suffixes:
            continue
        if any(relative.startswith(prefix) for prefix in policy["original_document_prefixes"]):
            continue
        if relative in historical and relative not in policy["fixed_document_names"]:
            continue
        if path.name in policy["fixed_document_names"]:
            text = path.read_text(encoding="utf-8-sig")
            if not re.search(r"(?:更新|日期|Updated|Date)\s*[:：]\s*\d{4}-\d{2}-\d{2}", text[:2000]):
                errors.append({"path": relative, "reason": "fixed_name_requires_date_header"})
            continue
        if path.name.startswith("requirements") and path.suffix.lower() == ".txt":
            continue
        if not dated_name(path):
            errors.append({"path": relative, "reason": "expected_name_YYYYMMDD_before_extension"})
    return errors


def link_errors(root: Path, documents: list[str]) -> tuple[list[dict], int]:
    errors, checked = [], 0
    for relative in documents:
        document = root / relative
        if any(protected_name(part) for part in Path(relative).parts):
            errors.append({"path": relative, "reason": "protected_document_not_read"})
            continue
        if not document.is_file():
            errors.append({"path": relative, "reason": "active_document_missing"})
            continue
        text = document.read_text(encoding="utf-8-sig")
        # CommonMark links may contain balanced parentheses in filenames (e.g. PDF(1)).
        pattern = r"(?<!!)\[[^\]\n]*\]\((<[^>\n]+>|(?:[^()\n]|\([^()\n]*\))+)\)"
        for match in re.finditer(pattern, text):
            target = re.split(r'\s+"', match[1])[0].strip().strip("<>")
            if target.startswith(("#", "http://", "https://", "mailto:", "app://", "codex://")):
                continue
            target = unquote(target.split("#", 1)[0])
            if not target:
                continue
            candidate = Path(target)
            if any(protected_name(part) for part in candidate.parts):
                continue
            if not candidate.is_absolute():
                candidate = document.parent / candidate
            checked += 1
            if not candidate.exists():
                errors.append({"path": relative, "target": target, "reason": "local_link_missing"})
    return errors, checked


def check(root: Path, policy: dict, links: bool = False) -> dict:
    files, skipped = scan(root)
    errors = naming_errors(root, files, policy)
    checked = 0
    if links:
        link_failures, checked = link_errors(root, policy["active_documents"])
        errors.extend(link_failures)
    return {"ok": not errors, "files_scanned": len(files), "links_checked": checked,
            "historical_document_paths": len(policy["existing_document_paths"]),
            "skipped_entries": len(skipped), "errors": errors,
            "policy": "date suffix for new documents; existing paths grandfathered"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--links", action="store_true", help="check active entrypoints' local links")
    args = parser.parse_args()
    root = args.root.resolve()
    policy_path = args.policy or root / DEFAULT_POLICY
    policy = json.loads(policy_path.read_text(encoding="utf-8-sig"))
    result = check(root, policy, args.links)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
