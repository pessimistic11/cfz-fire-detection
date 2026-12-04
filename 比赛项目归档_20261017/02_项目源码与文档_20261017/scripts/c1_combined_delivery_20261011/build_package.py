"""Build the self-contained C1 combined package (local, CPU only).

Copies both frozen branch packs byte-identically, copies the wrapper code and config, and
writes the combined manifest with per-member SHAs and the combined identity. Verifies every
copied file against the source and refuses on any drift. Never modifies the source packs.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = 'scripts.c1_combined_delivery_20261011'

from .common import (BRANCHES, CONTRACT, C1_THRESHOLD, C1_THRESHOLD_REPR, InputError,
                     SCOPE_PACK, object_sha, read, sha)

CODE_MEMBERS = ('__init__.py', 'common.py', 'run_c1.py', 'selftest.py')


def build(sources, out_root, images31):
    out_root = Path(out_root)
    if out_root.exists():
        raise InputError('Preserve the existing package attempt: ' + str(out_root))
    package = out_root / 'c1_combined_20261011'
    package.mkdir(parents=True)
    code_dir = package / 'code' / 'scripts' / 'c1_combined_delivery_20261011'
    code_dir.mkdir(parents=True)
    here = Path(__file__).resolve().parent
    for name in CODE_MEMBERS:
        shutil.copyfile(here / name, code_dir / name)

    for branch_name, spec in BRANCHES.items():
        src = Path(sources[branch_name])
        src_manifest = read(src / spec['manifest_name'])
        if object_sha({'members': src_manifest['members'], 'config': src_manifest['config']}) \
                != src_manifest['pack_sha256'] or src_manifest['pack_sha256'] != spec['pack_sha256']:
            raise InputError('Source pack identity mismatch: ' + branch_name)
        dst = package / spec['pack']
        for relative, info in sorted(src_manifest['members'].items()):
            target = dst / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / relative, target)
            if target.stat().st_size != info['bytes'] or sha(target) != info['sha256']:
                raise InputError('Copied member drift: %s/%s' % (branch_name, relative))
        shutil.copyfile(src / spec['manifest_name'], dst / spec['manifest_name'])

    images = read(images31)
    if len(images['names']) != 31 or not images.get('sha256'):
        raise InputError('The fixed 31-image list must carry names and per-file SHA256')
    shutil.copyfile(images31, package / 'images31_20261011.json')
    shutil.copyfile(here / 'RUNBOOK_20261011.md', package / 'RUNBOOK_20261011.md')

    config = {
        'schema_version': 1,
        'scope': 'c1_combined_delivery_20261011',
        'candidate': 'C1',
        'definition': 'C1 = 0.5 * V_official visual probability + 0.5 * V_external visual probability; '
                      'label = int(c1_score >= threshold)',
        'formula': CONTRACT['fusion'],
        'threshold': C1_THRESHOLD,
        'threshold_repr': C1_THRESHOLD_REPR,
        'threshold_source': 'fused five-Eo source OOF selected by the pre-fixed nested rule '
                            '(S1; plan section 4)',
        'contract': CONTRACT,
        'branches': {
            name: {
                'pack': spec['pack'],
                'manifest_name': spec['manifest_name'],
                'pack_sha256': spec['pack_sha256'],
                'entry_module': spec['entry_module'],
                'predictions_file': spec['predictions_file'],
                'score_column': spec['score_column'],
                'threshold_unused': spec['threshold_unused'],
            } for name, spec in BRANCHES.items()
        },
        'images31': {'file': 'images31_20261011.json', 'count': 31,
                     'sha256': sha(package / 'images31_20261011.json')},
        'fixed_outputs_note': 'threshold, formula and both branch identities are fixed before the '
                              'acceptance run; nothing may be searched afterwards',
    }
    (package / 'combined_config.json').write_text(
        json.dumps(config, ensure_ascii=False, indent=1, sort_keys=True) + '\n', encoding='utf8')

    members = {}
    for path in sorted(package.rglob('*')):
        if not path.is_file() or path.name == 'combined_manifest_20261011.json':
            continue
        relative = path.relative_to(package).as_posix()
        members[relative] = {'bytes': path.stat().st_size, 'sha256': sha(path)}
    manifest = {'schema_version': 1, 'scope': SCOPE_PACK, 'members': members, 'config': config,
                'pack_sha256': object_sha({'members': members, 'config': config})}
    (package / 'combined_manifest_20261011.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True) + '\n', encoding='utf8')
    print(json.dumps({'package': str(package), 'members': len(members),
                      'combined_pack_sha256': manifest['pack_sha256'],
                      'manifest_sha256': sha(package / 'combined_manifest_20261011.json'),
                      'config_sha256': sha(package / 'combined_config.json')}))
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--v-official', required=True)
    parser.add_argument('--v-external', required=True)
    parser.add_argument('--images31', required=True)
    parser.add_argument('--out-root', required=True)
    args = parser.parse_args(argv)
    build({'V_official': args.v_official, 'V_external': args.v_external}, args.out_root,
          args.images31)
    return 0


if __name__ == '__main__':
    sys.exit(main())
