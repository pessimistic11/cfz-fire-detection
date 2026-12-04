"""Explicit cloud upload kit: code, official data and visual weights, with roundtrip verification.

Never package by directory glob; every member is named and hash-bound. Archives are tar
(uncompressed) so member-level SHA checks can run before and after extraction.
"""
import argparse
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path

REV2_MODULES = ('__init__.py', 'acceptance.py', 'cache.py', 'common.py', 'engineering.py',
                'evaluate.py', 'model.py', 'pack.py', 'seal.py', 'train.py')
OLD_MODULES = ('__init__.py', 'data.py', 'model.py')
BUDGET_MODULES = ('__init__.py', 'budget.py', 'protect.py')
WEIGHTS_SOURCE = Path('F:/AI/fire_project/dist/local_visual_adaptation_20261007/vision_weights')
DEFAULT_OUT = Path('F:/AI/fire_project/dist/local_visual_adaptation_rev2_20261007')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def guarded(path):
    if any(part.lower() in {'private', 'blind', 'lockbox', '.git'} for part in Path(path).parts):
        raise ValueError('Protected path refused: ' + str(path))
    return Path(path)


def code_members(project):
    root = Path(project)
    files = []
    for name in REV2_MODULES:
        files.append(root / 'scripts/local_visual_adaptation_rev2_20261007' / name)
    for name in OLD_MODULES:
        files.append(root / 'scripts/local_visual_adaptation_20261006' / name)
    for name in BUDGET_MODULES:
        files.append(root / 'scripts/metric_advancement_execution_20261007' / name)
    files += [
        root / 'tests/test_local_visual_adaptation_rev2_20261007.py',
        root / 'configs/local_visual_adaptation_20261006/protocol.json',
        root / 'configs/local_visual_adaptation_20261006/requirements.txt',
        root / 'scripts/local_visual_adaptation_rev2_20261007/RUNBOOK_20261007.md',
        root / 'docs/coordination/官方框监督局部视觉微调协议_20261006.md',
        root / 'docs/coordination/官方框监督局部视觉微调协议_工程修订1_20261007.md',
        root / 'docs/coordination/官方框监督局部视觉微调协议_执行细则_20261007.md',
        root / 'docs/coordination/官方框监督局部视觉微调协议_缓存工程修订2_20261007.md',
    ]
    return [(path, path.relative_to(root).as_posix()) for path in files]


def data_members(project):
    root = Path(project)
    names = sorted(json.loads((root / 'train/train_image.json').read_text(encoding='utf-8')))
    if len(names) != 1100:
        raise ValueError('Official membership must be 1100 images')
    files = [(root / 'train/images' / name, 'train/images/' + name) for name in names]
    files += [(root / 'train/train_image.json', 'train/train_image.json'),
              (root / 'train/train_coco.json', 'train/train_coco.json'),
              (root / 'data/n3_20260820/official1100_grouped_folds.csv', 'data/n3_20260820/official1100_grouped_folds.csv')]
    return files


def weight_members():
    return [(WEIGHTS_SOURCE / name, 'vision_weights/' + name)
            for name in ('model.safetensors', 'config.json', 'derivation_manifest.json')]


def write_requirements(out, python):
    if python is None:
        return None
    result = subprocess.run([python, '-m', 'pip', 'freeze'], capture_output=True, text=True)
    if result.returncode != 0:
        raise ValueError('pip freeze failed')
    target = out / 'requirements_frozen_20261007.txt'
    target.write_text(result.stdout, encoding='utf-8')
    return target


def build(project, out, python=None):
    out = Path(out)
    if out.exists():
        raise FileExistsError('Preserve the existing upload kit')
    out.mkdir(parents=True)
    requirements = write_requirements(out, python)
    parts = {'code': code_members(project), 'official_data': data_members(project), 'vision_weights': weight_members()}
    if requirements is not None:
        parts['code'].append((requirements, requirements.name))
    summary = {}
    for kind, files in parts.items():
        archive = out / f'{kind}_20261007.tar'
        members = []
        with tarfile.open(archive, 'x') as tar:
            for path, relative in files:
                guarded(path)
                if not path.is_file():
                    raise FileNotFoundError('Missing upload member: ' + str(path))
                members.append({'path': relative, 'size_bytes': path.stat().st_size, 'sha256': sha(path)})
            for path, relative in files:
                tar.add(path, arcname=relative, recursive=False)
        (out / f'{kind}_members_20261007.json').write_text(
            json.dumps({'members': members}, ensure_ascii=False, indent=2), encoding='utf-8')
        summary[kind] = {'archive': archive.name, 'size_bytes': archive.stat().st_size,
                         'sha256': sha(archive), 'members': len(members)}
    manifest = {'schema_version': 1, 'scope': 'local_visual_adaptation_rev2_20261007_30_fits',
                'parts': summary, 'formal_training_started': False,
                'notes': ['Verify archive SHA before extraction and every member afterwards.',
                          'Cloud must re-run prepare and compare input hashes; Windows absolute paths never become Linux dependencies.',
                          'The execution seal is created on the cloud after the complete-cache read; formal fits require a human-confirmed stage authorization and the global budget ledger.']}
    (out / 'package_manifest_20261007.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False))
    return manifest


def unpack(archive, members, expected_sha, out):
    """Verify archive SHA first, then extract and verify every explicit member."""
    archive, out = Path(archive), Path(out)
    if sha(archive) != expected_sha:
        raise ValueError('Archive SHA mismatch')
    manifest = json.loads(Path(members).read_text(encoding='utf-8'))['members']
    expected = {row['path']: row for row in manifest}
    if len(expected) != len(manifest):
        raise ValueError('Duplicate member name')
    with tarfile.open(archive) as tar:
        files = tar.getmembers()
        if len(files) != len(expected) or {member.name for member in files} != set(expected):
            raise ValueError('Archive membership mismatch')
        for member in files:
            pure = Path(member.name)
            if pure.is_absolute() or '..' in pure.parts or '\\' in member.name or ':' in member.name or not member.isfile():
                raise ValueError('Unsafe tar member: ' + member.name)
            if (out / pure).exists():
                raise FileExistsError('Extraction target exists: ' + str(out / pure))
        out.mkdir(parents=True, exist_ok=True)
        for member in files:
            target = out / Path(member.name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, target.open('xb') as destination:
                while True:
                    block = source.read(1048576)
                    if not block:
                        break
                    destination.write(block)
            row = expected[member.name]
            if target.stat().st_size != row['size_bytes'] or sha(target) != row['sha256']:
                raise ValueError('Extracted member mismatch: ' + member.name)
    return len(expected)


def verify(out, roundtrip):
    """Recompute archive bindings and perform a real extraction roundtrip."""
    out, roundtrip = Path(out), Path(roundtrip)
    manifest = json.loads((out / 'package_manifest_20261007.json').read_text(encoding='utf-8'))
    if manifest.get('formal_training_started') is not False:
        raise ValueError('Upload kit must not claim formal training')
    verified = {}
    for kind, entry in manifest['parts'].items():
        archive = out / entry['archive']
        members = out / f'{kind}_members_20261007.json'
        if sha(archive) != entry['sha256'] or archive.stat().st_size != entry['size_bytes']:
            raise ValueError('Archive binding mismatch: ' + kind)
        count = unpack(archive, members, entry['sha256'], roundtrip / kind)
        if count != entry['members']:
            raise ValueError('Member count mismatch: ' + kind)
        verified[kind] = count
    print(json.dumps({'VERIFIED_ROUNDTRIP': verified}, ensure_ascii=False))
    return verified


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--python')
    parser.add_argument('--roundtrip')
    args = parser.parse_args()
    build(args.project, args.out, args.python)
    if args.roundtrip:
        verify(args.out, args.roundtrip)


if __name__ == '__main__':
    main()
