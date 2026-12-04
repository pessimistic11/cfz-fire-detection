"""建立独立验证集使用的全局图像排除索引。"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Iterable

import yaml
from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def dhash64_file(path: Path) -> str:
    """返回 64 位差分感知哈希的 16 位十六进制字符串。"""
    with Image.open(path) as image:
        grayscale = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        if hasattr(grayscale, "get_flattened_data"):
            pixels = list(grayscale.get_flattened_data())
        else:
            pixels = list(grayscale.getdata())
    value = 0
    for row in range(8):
        offset = row * 9
        for column in range(8):
            value = (value << 1) | int(pixels[offset + column] > pixels[offset + column + 1])
    return f"{value:016x}"


def expand_source_roots(registry: dict, registry_path: Path) -> tuple[list[tuple[str, Path]], list[str]]:
    roots: list[tuple[str, Path]] = []
    missing: list[str] = []
    seen: set[str] = set()
    workspace_root = registry_path.resolve().parent.parent
    for source in registry.get("sources") or []:
        if not source.get("exclude_from_blind", False):
            continue
        source_id = str(source.get("id") or "unnamed")
        for raw_pattern in source.get("path_patterns") or []:
            pattern = str(raw_pattern)
            candidate = Path(pattern)
            if not candidate.is_absolute():
                pattern = str(workspace_root / candidate)
            matches = [Path(match) for match in glob.glob(pattern)]
            if not matches and Path(pattern).exists():
                matches = [Path(pattern)]
            if not matches:
                missing.append(f"{source_id}:{raw_pattern}")
            for match in matches:
                if not match.exists():
                    continue
                normalized = str(match.resolve()).casefold()
                if normalized in seen:
                    continue
                seen.add(normalized)
                roots.append((source_id, match.resolve()))
    return roots, missing


def iter_images(root: Path) -> Iterable[Path]:
    if root.is_file():
        if root.suffix.lower() in IMAGE_EXTENSIONS:
            yield root
        return
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def initialize_database(connection: sqlite3.Connection, reset: bool = False) -> None:
    if reset:
        connection.executescript("DROP TABLE IF EXISTS images; DROP TABLE IF EXISTS errors;")
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS images (
            path TEXT PRIMARY KEY,
            source_id TEXT NOT NULL,
            size INTEGER NOT NULL,
            mtime_ns INTEGER NOT NULL,
            sha256 TEXT NOT NULL,
            dhash64 TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_images_sha256 ON images(sha256);
        CREATE INDEX IF NOT EXISTS idx_images_dhash64 ON images(dhash64);
        CREATE INDEX IF NOT EXISTS idx_images_source ON images(source_id);
        CREATE TABLE IF NOT EXISTS errors (
            path TEXT PRIMARY KEY,
            source_id TEXT NOT NULL,
            error TEXT NOT NULL
        );
        """
    )


def build_index(
    registry_path: Path,
    output_path: Path,
    include_perceptual: bool = True,
    reset: bool = False,
    progress_every: int = 500,
) -> dict:
    registry = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
    if not isinstance(registry, dict):
        raise ValueError(f"来源注册表不是 YAML 映射：{registry_path}")
    roots, missing_patterns = expand_source_roots(registry, registry_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(output_path)
    initialize_database(connection, reset=reset)

    scanned = hashed = reused = failed = 0
    by_source: dict[str, int] = {}
    try:
        for source_id, root in roots:
            print(f"扫描来源 {source_id}: {root}", flush=True)
            source_count = 0
            for path in iter_images(root):
                scanned += 1
                source_count += 1
                stat = path.stat()
                normalized = str(path.resolve())
                cached = connection.execute(
                    "SELECT size, mtime_ns, source_id, dhash64 FROM images WHERE path=?",
                    (normalized,),
                ).fetchone()
                if cached and cached[0] == stat.st_size and cached[1] == stat.st_mtime_ns:
                    if cached[2] != source_id:
                        connection.execute(
                            "UPDATE images SET source_id=? WHERE path=?", (source_id, normalized)
                        )
                    if not include_perceptual or cached[3]:
                        reused += 1
                        continue
                try:
                    digest = sha256_file(path)
                    perceptual = dhash64_file(path) if include_perceptual else None
                    connection.execute(
                        """
                        INSERT OR REPLACE INTO images(path, source_id, size, mtime_ns, sha256, dhash64)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (normalized, source_id, stat.st_size, stat.st_mtime_ns, digest, perceptual),
                    )
                    connection.execute("DELETE FROM errors WHERE path=?", (normalized,))
                    hashed += 1
                except Exception as exc:
                    failed += 1
                    connection.execute(
                        "INSERT OR REPLACE INTO errors(path, source_id, error) VALUES (?, ?, ?)",
                        (normalized, source_id, str(exc)),
                    )
                if scanned % progress_every == 0:
                    connection.commit()
                    print(
                        f"  已扫描 {scanned}，新计算 {hashed}，复用 {reused}，失败 {failed}",
                        flush=True,
                    )
            by_source[source_id] = by_source.get(source_id, 0) + source_count
            connection.commit()

        total_rows = connection.execute("SELECT COUNT(*) FROM images").fetchone()[0]
        unique_sha256 = connection.execute("SELECT COUNT(DISTINCT sha256) FROM images").fetchone()[0]
        unique_dhash = connection.execute(
            "SELECT COUNT(DISTINCT dhash64) FROM images WHERE dhash64 IS NOT NULL"
        ).fetchone()[0]
        error_rows = connection.execute("SELECT COUNT(*) FROM errors").fetchone()[0]
    finally:
        connection.close()

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "registry": str(registry_path),
        "index": str(output_path),
        "roots": [{"source_id": source_id, "path": str(root)} for source_id, root in roots],
        "missing_patterns": missing_patterns,
        "scanned_paths": scanned,
        "new_or_updated_hashes": hashed,
        "reused_hashes": reused,
        "indexed_paths": total_rows,
        "unique_sha256": unique_sha256,
        "unique_dhash64": unique_dhash,
        "errors": error_rows,
        "paths_by_source": dict(sorted(by_source.items())),
    }
    summary_path = output_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=Path("configs/DATA_SOURCE_REGISTRY.yaml"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("F:/AI/fire_project/datasets/validation_control/exclusion_index.sqlite3"),
    )
    parser.add_argument("--no-perceptual", action="store_true")
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--progress-every", type=int, default=500)
    args = parser.parse_args()
    summary = build_index(
        args.registry,
        args.output,
        include_perceptual=not args.no_perceptual,
        reset=args.reset,
        progress_every=args.progress_every,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
