"""Qwen multi-source file pre-check CLI.

Pre-flight check that runs BEFORE the Qwen training script loads the
manifest. It catches the four classes of failures that §1.5 of
docs/coordination/项目执行计划.md and §7.6.10 §A-R5 expect every
training invocation to surface as a hard error:

  1. **Manifest integrity** — every record has file_name, label,
     source; file_name is a relative path with no traversal; every
     label is 0 or 1.
  2. **Source-root resolution** — every `source` value in the
     manifest has a matching `--source-root KEY=PATH` entry
     (when --source-root is supplied). Otherwise the manifest
     must rely on `--images-dir` fallback.
  3. **Path safety** — no file_name escapes its source-root, no
     blind / lockbox path is reachable from any source root,
     no path traversal (`..` segments) is allowed.
  4. **File existence** — every (source-root, file_name) pair
     resolves to a real file on disk.

Output is a JSON document on stdout with one `errors` array; the
process exits non-zero on any blocking error. The CLI never reads
image bytes — only stat() the paths — so it is safe to run on
manifests whose images live on the F drive without copying them.

Design rule: this module never imports torch / transformers / peft.
It must be runnable from a clean Python with only stdlib so it can
gate even partial / offline environments.

Usage example::

  python -m scripts.qwen_multisource_precheck \\
      --manifest data/training/qwen_official880_seed20260721/manifest.jsonl \\
      --source-root official_train=F:/AI/fire_project/datasets/fire_yolo/images/train \\
      --source-root indoor_v2_train=F:/AI/fire_project/datasets/indoor_v2_20260810/train/images \\
      --json

Exit code 0 = no blocking errors; 1 = blocking errors present;
2 = CLI argument error (manifest missing, source-root malformed, etc).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Iterable

from scripts.error_taxonomy import (
    ALL_STRATA,
    ERROR_FORBIDDEN_PATH_TRAVERSAL,
    ERROR_MANIFEST_INVALID_FILE_NAME,
    ERROR_MANIFEST_INVALID_LABEL,
    ERROR_MANIFEST_MISSING_FIELD,
    ERROR_MANIFEST_MISSING_FILE,
    ERROR_SOURCE_NOT_IN_MANIFEST,
    ERROR_SOURCE_NOT_IN_ROOT_MAP,
    ERROR_SOURCE_ROOT_BLANK_KEY,
    ERROR_SOURCE_ROOT_DUPLICATE_KEY,
    ERROR_SOURCE_ROOT_NOT_DIRECTORY,
    ERROR_SOURCE_ROOT_NOT_FOUND,
    ERROR_TAXONOMY_STRATUM_LABEL_CONFLICT,
    ERROR_TAXONOMY_UNKNOWN_STRATUM,
    ErrorRecord,
    expected_label_for_stratum,
    make_error,
    validate_stratum,
    validate_stratum_label_alignment,
)

# Forbidden path segments / prefixes. These match the project's blind
# path policy (see scripts/blind_path_guard.py + CLAUDE.md §3). The
# pre-check refuses to walk into any of them.
FORBIDDEN_PATH_SEGMENTS = (
    "blind_val_v1",
    "blind_val_v1_dev",
    "blind_val_v1_lockbox",
    "blind_val_v2",
    "blind_val_v2_lockbox",
    "lockbox",
    "openfire",
)

# Allowed label set (binary image-level).
ALLOWED_LABELS = {"0", "1", 0, 1}


def _parse_source_roots(items: list[str] | None) -> dict[str, str]:
    """Parse repeated `--source-root KEY=PATH` arguments.

    Mirrors the contract in scripts/qwen2vl_lora_train_v2.py. Raises
    argparse.ArgumentTypeError on any malformed entry.
    """
    if not items:
        return {}
    parsed: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise argparse.ArgumentTypeError(
                f"--source-root 必须使用 KEY=PATH 格式：{item!r}"
            )
        key, _, path = item.partition("=")
        key = key.strip()
        path = path.strip()
        if not key:
            raise argparse.ArgumentTypeError(
                f"--source-root KEY 不能为空：{item!r}"
            )
        if not path:
            raise argparse.ArgumentTypeError(
                f"--source-root PATH 不能为空：{item!r}"
            )
        if key in parsed:
            raise argparse.ArgumentTypeError(
                f"--source-root 重复 key：{key!r}"
            )
        parsed[key] = path
    return parsed


def _validate_file_name(value: object) -> tuple[str | None, ErrorRecord | None]:
    """Return (cleaned_relative_path, error_or_None)."""
    if value is None:
        return None, make_error(
            ERROR_MANIFEST_MISSING_FIELD,
            subject="<missing file_name>",
            detail="record missing file_name field",
        )
    name = str(value).strip()
    if not name or name == ".":
        return None, make_error(
            ERROR_MANIFEST_INVALID_FILE_NAME,
            subject=str(value),
            detail="file_name is empty or '.'",
        )
    posix = PurePosixPath(name)
    windows = PureWindowsPath(name)
    if (
        name.startswith(("/", "\\"))
        or posix.is_absolute()
        or windows.is_absolute()
        or windows.drive
        or ".." in posix.parts
        or ".." in windows.parts
    ):
        return None, make_error(
            ERROR_FORBIDDEN_PATH_TRAVERSAL,
            subject=str(value),
            detail="file_name must be a relative path with no '..' segments",
        )
    for segment in posix.parts:
        if segment in FORBIDDEN_PATH_SEGMENTS:
            return None, make_error(
                ERROR_FORBIDDEN_PATH_TRAVERSAL,
                subject=str(value),
                detail=f"file_name contains forbidden segment {segment!r}",
            )
    return name, None


def _path_has_forbidden_segment(path: Path) -> str | None:
    """Return the first forbidden segment found in any path part, else None."""
    for part in path.parts:
        lowered = part.lower()
        for forbidden in FORBIDDEN_PATH_SEGMENTS:
            if forbidden in lowered:
                return forbidden
    return None


def _validate_source_root(key: str, raw_path: str) -> tuple[Path | None, ErrorRecord | None]:
    """Resolve and validate a single source root.

    Returns (resolved_path, error_or_None). The caller decides
    whether a NotFound / NotDirectory error is blocking.
    """
    p = Path(raw_path)
    forbidden = _path_has_forbidden_segment(p)
    if forbidden is not None:
        return None, make_error(
            ERROR_FORBIDDEN_PATH_TRAVERSAL,
            subject=f"--source-root {key}",
            detail=f"path contains forbidden segment {forbidden!r}: {raw_path}",
        )
    if not p.exists():
        return None, make_error(
            ERROR_SOURCE_ROOT_NOT_FOUND,
            subject=f"--source-root {key}",
            detail=f"path does not exist: {raw_path}",
        )
    if not p.is_dir():
        return None, make_error(
            ERROR_SOURCE_ROOT_NOT_DIRECTORY,
            subject=f"--source-root {key}",
            detail=f"path is not a directory: {raw_path}",
        )
    return p.resolve(), None


def _load_manifest_records(path: Path) -> list[dict]:
    """Load records from a JSONL or CSV manifest.

    Returns the raw dict list. Field-level errors are surfaced in the
    next pass.
    """
    if not path.exists():
        raise FileNotFoundError(f"manifest not found: {path}")
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def precheck_manifest(
    records: Iterable[dict],
    *,
    source_roots: dict[str, str],
    images_dir: str | None = None,
    allow_stratum_check: bool = False,
) -> dict:
    """Run the four-class pre-check on a manifest's records.

    Parameters
    ----------
    records : iterable of dict
        Manifest rows. Must at least contain ``file_name`` and ``label``;
        ``source`` is required when ``source_roots`` is non-empty.
    source_roots : dict[str, str]
        Mapping from source key → directory path. When non-empty, the
        pre-check refuses to fall back to ``images_dir``.
    images_dir : str | None
        Fallback root when ``source_roots`` is empty. Used for legacy
        single-source manifests.
    allow_stratum_check : bool
        When true, also validates ``stratum`` and (stratum, label)
        alignment per the unified error taxonomy. Used by the Qwen
        mixed manifest paths where ``stratum`` is set.

    Returns
    -------
    dict
        Structured report with ``errors`` (list of ErrorRecord dicts),
        ``stats`` (record / source counts), and ``blocking`` (bool).
    """
    errors: list[ErrorRecord] = []
    seen_sources: set[str] = set()
    record_count = 0
    ok_count = 0
    missing_file_count = 0

    # Pre-resolve all source roots so we don't stat() the same path N times.
    resolved_roots: dict[str, Path] = {}
    for key, raw_path in source_roots.items():
        path, err = _validate_source_root(key, raw_path)
        if err is not None:
            errors.append(err)
        elif path is not None:
            resolved_roots[key] = path

    images_root: Path | None = None
    if not source_roots and images_dir:
        p, err = _validate_source_root("--images-dir", images_dir)
        if err is not None:
            errors.append(err)
        elif p is not None:
            images_root = p

    for record in records:
        record_count += 1

        # ---- 1. Manifest integrity ----
        if "file_name" not in record:
            errors.append(make_error(
                ERROR_MANIFEST_MISSING_FIELD,
                subject=f"record_{record_count}",
                detail="missing file_name",
            ))
            continue
        if "label" not in record:
            errors.append(make_error(
                ERROR_MANIFEST_MISSING_FIELD,
                subject=str(record.get("file_name", f"record_{record_count}")),
                detail="missing label",
            ))
            continue
        cleaned_name, name_err = _validate_file_name(record["file_name"])
        if name_err is not None:
            errors.append(name_err)
            continue

        # ---- 2. Label ----
        label_value = record["label"]
        if label_value not in ALLOWED_LABELS and str(label_value) not in ALLOWED_LABELS:
            errors.append(make_error(
                ERROR_MANIFEST_INVALID_LABEL,
                subject=cleaned_name,
                detail=f"label must be 0 or 1, got {label_value!r}",
            ))
            continue

        # ---- 3. Source resolution ----
        source_value = str(record.get("source", "")).strip()
        if source_value:
            seen_sources.add(source_value)
        if source_roots:
            if not source_value:
                errors.append(make_error(
                    ERROR_MANIFEST_MISSING_FIELD,
                    subject=cleaned_name,
                    detail="source_roots mode requires every record to carry a 'source' field",
                ))
                continue
            if source_value not in source_roots:
                errors.append(make_error(
                    ERROR_SOURCE_NOT_IN_ROOT_MAP,
                    subject=source_value,
                    detail=f"source {source_value!r} not in --source-root mapping (known keys: {sorted(source_roots)})",
                ))
                continue
            resolved = resolved_roots.get(source_value)
            if resolved is None:
                # Source root failed validation above; skip the file check.
                continue
            candidate_path = resolved / cleaned_name
        else:
            if images_root is None:
                # No source_roots and no images_dir → cannot resolve any file.
                errors.append(make_error(
                    ERROR_SOURCE_NOT_IN_MANIFEST,
                    subject=cleaned_name,
                    detail="no --source-root map and no --images-dir fallback provided",
                ))
                continue
            candidate_path = images_root / cleaned_name

        # ---- 4. File existence + path safety ----
        # Defense in depth: re-check forbidden segments on the resolved path.
        forbidden = _path_has_forbidden_segment(candidate_path)
        if forbidden is not None:
            errors.append(make_error(
                ERROR_FORBIDDEN_PATH_TRAVERSAL,
                subject=cleaned_name,
                detail=f"resolved path contains forbidden segment {forbidden!r}: {candidate_path}",
            ))
            continue
        if not candidate_path.is_file():
            errors.append(make_error(
                ERROR_MANIFEST_MISSING_FILE,
                subject=cleaned_name,
                detail=f"file not found at {candidate_path}",
            ))
            missing_file_count += 1
            continue

        # ---- 5. Optional stratum / label alignment ----
        if allow_stratum_check:
            stratum = str(record.get("stratum", "")).strip()
            if stratum:
                err = validate_stratum(stratum)
                if err is not None:
                    errors.append(err)
                else:
                    err = validate_stratum_label_alignment(
                        stratum, int(label_value),
                    )
                    if err is not None:
                        errors.append(err)

        ok_count += 1

    # ---- 6. Symmetric check: source_roots keys referenced? ----
    declared = set(source_roots)
    unused = declared - seen_sources
    referenced = declared & seen_sources
    unused_but_existing = sorted(unused)
    referenced_sources = sorted(referenced)
    unknown_sources = sorted(seen_sources - declared)

    blocking = any(
        e.code in {
            ERROR_MANIFEST_MISSING_FIELD,
            ERROR_MANIFEST_INVALID_FILE_NAME,
            ERROR_MANIFEST_INVALID_LABEL,
            ERROR_MANIFEST_MISSING_FILE,
            ERROR_SOURCE_NOT_IN_ROOT_MAP,
            ERROR_SOURCE_NOT_IN_MANIFEST,
            ERROR_SOURCE_ROOT_NOT_FOUND,
            ERROR_SOURCE_ROOT_NOT_DIRECTORY,
            ERROR_SOURCE_ROOT_BLANK_KEY,
            ERROR_SOURCE_ROOT_DUPLICATE_KEY,
            ERROR_FORBIDDEN_PATH_TRAVERSAL,
            ERROR_TAXONOMY_UNKNOWN_STRATUM,
            ERROR_TAXONOMY_STRATUM_LABEL_CONFLICT,
        }
        for e in errors
    )

    return {
        "blocking": blocking,
        "stats": {
            "records_total": record_count,
            "records_ok": ok_count,
            "records_missing_file": missing_file_count,
            "errors_total": len(errors),
            "sources_referenced": referenced_sources,
            "sources_unknown_to_root_map": unknown_sources,
            "source_roots_declared_but_unused": unused_but_existing,
        },
        "errors": [e.to_dict() for e in errors],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, required=True,
        help="Manifest path (.jsonl or .csv).",
    )
    parser.add_argument(
        "--source-root", action="append", default=[],
        help="source→images-dir 映射，KEY=PATH，可重复。",
    )
    parser.add_argument(
        "--images-dir", type=str, default=None,
        help="单源清单的回退根目录；当未提供任何 --source-root 时生效。",
    )
    parser.add_argument(
        "--check-stratum", action="store_true",
        help="额外校验 stratum 与 (stratum, label) 一致性（§8.1 item 6 错误分类）。",
    )
    parser.add_argument(
        "--json", action="store_true",
        help="输出 JSON 摘要到 stdout（默认就是 JSON；保留供未来扩展）。",
    )
    args = parser.parse_args(argv)

    try:
        source_roots = _parse_source_roots(args.source_root)
    except argparse.ArgumentTypeError as exc:
        sys.stderr.write(f"CLI_ERROR: {exc}\n")
        return 2

    try:
        records = _load_manifest_records(args.manifest)
    except FileNotFoundError as exc:
        sys.stderr.write(f"CLI_ERROR: {exc}\n")
        return 2

    report = precheck_manifest(
        records,
        source_roots=source_roots,
        images_dir=args.images_dir,
        allow_stratum_check=args.check_stratum,
    )

    sys.stdout.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    if report["blocking"]:
        sys.stderr.write(
            f"BLOCKED: {report['stats']['errors_total']} blocking error(s); "
            f"see JSON.\n"
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
