"""Offline SHA256 verification of an ordinary project archive; standard library only."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import time

META = '05_版本与清单_20261017'
MANIFEST = META + '/文件校验与原路径清单_20261017.jsonl'


def fs(path):
    value = str(Path(path).absolute())
    return '\\\\?\\' + value if os.name == 'nt' and not value.startswith('\\\\?\\') else value


def sha(path):
    with open(fs(path), 'rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def verify(root, check_originals=False):
    root = Path(root).absolute()
    started = time.monotonic()
    seen, physical = set(), {}
    errors, files, logical_bytes, distinct_bytes = [], 0, 0, 0
    manifest = root / MANIFEST
    with open(fs(manifest), encoding='utf-8') as handle:
        for number, line in enumerate(handle, 1):
            row = json.loads(line)
            relative = row['destination']
            parts = PurePosixPath(relative)
            if ('\\' in relative or ':' in relative or parts.is_absolute()
                    or any(part in {'..', '.'} for part in parts.parts) or not parts.parts):
                errors.append({'line': number, 'reason': 'unsafe_destination'})
                continue
            key = relative.casefold()
            if key in seen:
                errors.append({'line': number, 'reason': 'duplicate_destination'})
                continue
            seen.add(key)
            target = root.joinpath(*parts.parts)
            try:
                info = os.stat(fs(target), follow_symlinks=False)
                if os.path.islink(fs(target)) or getattr(info, 'st_file_attributes', 0) & 0x400:
                    errors.append({'line': number, 'reason': 'link_or_reparse_point'})
                    continue
                if not os.path.isfile(fs(target)) or info.st_size != row['bytes']:
                    errors.append({'line': number, 'reason': 'size_or_type_mismatch'})
                    continue
                inode = (info.st_dev, info.st_ino)
                if inode not in physical:
                    physical[inode] = sha(target)
                    distinct_bytes += info.st_size
                if physical[inode] != row['sha256']:
                    errors.append({'line': number, 'reason': 'sha256_mismatch'})
                    continue
                if check_originals:
                    source_info = os.stat(fs(row['path']), follow_symlinks=True)
                    if (source_info.st_size != row['bytes']
                            or source_info.st_mtime_ns != row['source_mtime_ns']):
                        errors.append({'line': number, 'reason': 'source_modified_since_copy'})
                    if (source_info.st_dev, source_info.st_ino) == inode:
                        errors.append({'line': number, 'reason': 'linked_to_original_forbidden'})
                files += 1
                logical_bytes += info.st_size
            except OSError:
                errors.append({'line': number, 'reason': 'missing_or_unreadable_file'})
            if number % 20000 == 0:
                print(json.dumps({'verified': files, 'distinct_contents_read': len(physical),
                                  'seconds': round(time.monotonic()-started, 1),
                                  'errors': len(errors)}), flush=True)
    # Reject directory links as well, without following them. Other generated control
    # documents are verified by the final control-file receipt, not this payload list.
    stack = [root]
    while stack:
        directory = stack.pop()
        for entry in os.scandir(fs(directory)):
            info = entry.stat(follow_symlinks=False)
            if entry.is_symlink() or getattr(info, 'st_file_attributes', 0) & 0x400:
                errors.append({'reason': 'archive_tree_contains_link', 'name': entry.name})
            elif entry.is_dir(follow_symlinks=False):
                stack.append(directory / entry.name)
    return {'pass': not errors, 'phase': 'INDEPENDENT_FOLDER_SHA256_VERIFIED',
            'files_verified': files, 'logical_bytes': logical_bytes,
            'distinct_file_objects': len(physical), 'distinct_file_content_bytes': distinct_bytes,
            'manifest_sha256': sha(manifest), 'check_originals': check_originals,
            'no_hardlinks_to_originals_checked': check_originals,
            'seconds': time.monotonic()-started, 'errors': errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--check-originals', action='store_true',
                        help='Only on original machine: check source metadata and no original hard links.')
    parser.add_argument('--receipt', help='Write new receipt without overwriting any existing file.')
    args = parser.parse_args()
    result = verify(args.root, args.check_originals)
    if args.receipt:
        with open(fs(args.receipt), 'x', encoding='utf-8', newline='\n') as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
            handle.write('\n')
    print(json.dumps(result, ensure_ascii=False), flush=True)
    raise SystemExit(0 if result['pass'] else 2)


if __name__ == '__main__':
    main()
