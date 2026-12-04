"""D6 recovery: explicit member indexes, tar building and per-member re-verification.

Models, scores, indexes, environment records, run logs, failure sites and the necessary
engineering evidence are packed explicitly with per-file size and SHA; the 74 GB
regenerable prefix cache is indexed and contract-bound but its payload is explicitly not
downloaded (stated in the index, never implied as full recovery).
"""
import tarfile
from pathlib import Path

from .common import InputError, now_utc, read, sha, write


def member_index(paths, *, root):
    """Explicit member list: repo/run-relative path, size and SHA for every file."""
    root = Path(root)
    members = []
    seen = set()
    for path in sorted(Path(p) for p in paths):
        if not path.is_file():
            raise InputError('Recovery member missing: ' + str(path))
        if not path.resolve().is_relative_to(root.resolve()):
            raise InputError('Recovery members must be within the declared root: ' + str(path))
        relative = path.resolve().relative_to(root.resolve()).as_posix()
        if relative in seen:
            raise InputError('Duplicate recovery member: ' + relative)
        seen.add(relative)
        members.append({'path': relative, 'bytes': path.stat().st_size, 'sha256': sha(path)})
    return {'schema_version': 1, 'root': str(root.resolve()), 'members': members,
            'total_bytes': sum(item['bytes'] for item in members), 'built_at_utc': now_utc()}


def build_recovery_tar(index, tar_path, *, root):
    """Build the archive from the explicit index; every member is re-hashed while packing."""
    tar_path = Path(tar_path)
    if tar_path.exists():
        raise InputError('Preserve the existing recovery tar: ' + str(tar_path))
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    root = Path(root)
    with tarfile.open(tar_path, 'x') as archive:
        for item in index['members']:
            path = root / item['path']
            if sha(path) != item['sha256']:
                raise InputError('Member changed before packing: ' + item['path'])
            archive.add(path, arcname=item['path'])
    return {'tar': str(tar_path), 'members': len(index['members']),
            'bytes': tar_path.stat().st_size, 'sha256': sha(tar_path)}


def verify_recovery_tar(tar_path, index):
    """Re-open the archive and re-hash every member against the index; mismatches are fatal."""
    import hashlib
    tar_path = Path(tar_path)
    with tarfile.open(tar_path) as archive:
        names = [member.name for member in archive.getmembers() if member.isfile()]
        if sorted(names) != sorted(item['path'] for item in index['members']):
            raise InputError('Recovery tar membership differs from the index')
        for item in index['members']:
            extracted = archive.extractfile(item['path'])
            digest = hashlib.sha256()
            while True:
                block = extracted.read(1048576)
                if not block:
                    break
                digest.update(block)
            if digest.hexdigest() != item['sha256']:
                raise InputError('Recovery member hash mismatch: ' + item['path'])
    return {'verified': len(index['members']), 'tar_sha256': sha(tar_path)}


def index_prefix_cache(cache_root, out_path, *, namespace, payload_downloaded=False, contract=None):
    """Index a prefix cache without downloading its payload; the statement is explicit."""
    cache_root = Path(cache_root)
    manifest = read(cache_root / 'manifest.json')
    items = []
    for item in manifest['items']:
        info = item['files']['prefix']
        items.append({'file_name': item['file_name'], 'path': info['path'], 'sha256': info['sha256'],
                      'bytes': info['bytes']})
    document = {'schema_version': 1, 'scope': 'external_visual_adaptation_v2_20261009_prefix_index',
                'namespace': namespace, 'cache_root': str(cache_root.resolve()),
                'manifest_sha256': sha(cache_root / 'manifest.json'), 'items': len(items),
                'payload_downloaded': bool(payload_downloaded),
                'payload_note': 'regenerable prefix payload stays on the cloud instance; this index is '
                                'the recovery evidence and does not pretend the payload was downloaded',
                'regeneration_contract': contract or {}, 'members': items, 'built_at_utc': now_utc()}
    write(Path(out_path), document)
    return document
