"""Verify the entire extracted release, without importing third-party packages."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath


def verify(root):
    root = Path(root).resolve()
    expected = {}
    for line in (root / 'SHA256SUMS_20261017.txt').read_text(encoding='utf-8').splitlines():
        digest, name = line.split('  ', 1)
        relative = PurePosixPath(name)
        if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Invalid hash')
        if relative.is_absolute() or '..' in relative.parts or '\\' in name or ':' in name or name in expected:
            raise ValueError('Invalid or duplicate member path')
        expected[name] = digest
    if len({name.casefold() for name in expected}) != len(expected):
        raise ValueError('Case-insensitive duplicate member')
    errors = []
    actual = set()
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError('Unexpected symlink')
        if not path.is_file():
            continue
        name = path.relative_to(root).as_posix()
        if name == 'SHA256SUMS_20261017.txt':
            continue
        actual.add(name)
        if name not in expected:
            errors.append('extra: ' + name)
            continue
        with path.open('rb') as handle:
            digest = hashlib.file_digest(handle, 'sha256').hexdigest()
        if digest != expected[name]:
            errors.append('hash: ' + name)
    errors.extend('missing: ' + name for name in sorted(set(expected) - actual))
    if errors:
        raise ValueError(json.dumps(errors, ensure_ascii=False))
    return {'pass': True, 'files_verified': len(expected), 'errors': []}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    print(json.dumps(verify(parser.parse_args().root)), flush=True)
