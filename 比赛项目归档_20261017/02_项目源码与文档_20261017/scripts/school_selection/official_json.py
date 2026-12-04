"""Create and strictly validate the competition image-level 0/1 JSON file."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class SubmissionError(ValueError):
    """Raised when a submission violates the official filename -> 0/1 contract."""


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise SubmissionError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def read_submission(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_reject_duplicate_keys)
    except json.JSONDecodeError as exc:
        raise SubmissionError(f"invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise SubmissionError("submission root must be a JSON object")
    return value


def expected_from_images(images_dir: Path) -> list[str]:
    if not images_dir.is_dir():
        raise SubmissionError(f"images directory does not exist: {images_dir}")
    names = sorted(
        path.name for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not names:
        raise SubmissionError(f"no supported images found in: {images_dir}")
    if len(names) != len(set(names)):
        raise SubmissionError("duplicate image filenames found")
    return names


def expected_from_manifest(path: Path, field: str = "file_name") -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or field not in reader.fieldnames:
            raise SubmissionError(f"manifest must contain column: {field}")
        names = [str(row[field]).strip() for row in reader]
    if not names or any(not name for name in names):
        raise SubmissionError("manifest contains no members or an empty filename")
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise SubmissionError(f"duplicate manifest filenames: {duplicates[:5]}")
    return names


def validate_submission(submission: dict[str, object], expected_names: Iterable[str]) -> dict[str, int]:
    expected = list(expected_names)
    if not expected:
        raise SubmissionError("expected image list is empty")
    expected_set = set(expected)
    if len(expected_set) != len(expected):
        raise SubmissionError("expected image list contains duplicate filenames")
    actual_set = set(submission)
    missing = sorted(expected_set - actual_set)
    extra = sorted(actual_set - expected_set)
    if missing or extra:
        raise SubmissionError(
            f"filename mismatch: missing={len(missing)} {missing[:5]}, "
            f"extra={len(extra)} {extra[:5]}"
        )
    invalid = [name for name, value in submission.items() if type(value) is not int or value not in (0, 1)]
    if invalid:
        name = sorted(invalid)[0]
        raise SubmissionError(f"value for {name} must be integer 0 or 1, got {submission[name]!r}")
    return {name: int(submission[name]) for name in sorted(expected)}


def submission_from_jsonl(path: Path, label_field: str = "final_label") -> dict[str, int]:
    result: dict[str, int] = {}
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SubmissionError(f"invalid JSONL at line {line_number}: {exc}") from exc
            if not isinstance(row, dict) or "file_name" not in row or label_field not in row:
                raise SubmissionError(f"line {line_number} must contain file_name and {label_field}")
            name = str(row["file_name"])
            if name in result:
                raise SubmissionError(f"duplicate prediction filename: {name}")
            label = row[label_field]
            if type(label) is not int or label not in (0, 1):
                raise SubmissionError(f"line {line_number} {label_field} must be integer 0 or 1")
            result[name] = label
    if not result:
        raise SubmissionError("prediction JSONL is empty")
    return result


def write_submission(path: Path, submission: dict[str, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(submission, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _expected(args: argparse.Namespace) -> list[str]:
    if args.images_dir:
        return expected_from_images(args.images_dir)
    return expected_from_manifest(args.manifest, args.manifest_field)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("validate", "export"):
        sub = subparsers.add_parser(command)
        expected = sub.add_mutually_exclusive_group(required=True)
        expected.add_argument("--images-dir", type=Path)
        expected.add_argument("--manifest", type=Path)
        sub.add_argument("--manifest-field", default="file_name")
        if command == "validate":
            sub.add_argument("--submission", required=True, type=Path)
        else:
            sub.add_argument("--predictions-jsonl", required=True, type=Path)
            sub.add_argument("--label-field", default="final_label")
            sub.add_argument("--output", required=True, type=Path)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    expected = _expected(args)
    if args.command == "validate":
        validated = validate_submission(read_submission(args.submission), expected)
        print(json.dumps({"ok": True, "members": len(validated), "positive": sum(validated.values())}))
        return
    submission = submission_from_jsonl(args.predictions_jsonl, args.label_field)
    validated = validate_submission(submission, expected)
    write_submission(args.output, validated)
    print(json.dumps({"ok": True, "members": len(validated), "positive": sum(validated.values()), "output": str(args.output)}))


if __name__ == "__main__":
    main()

