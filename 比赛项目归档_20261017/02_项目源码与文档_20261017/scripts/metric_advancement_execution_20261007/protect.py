"""Snapshot only named entry files; hash official and frozen assets by manifest."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from .budget import load_json, new_ledger, write_json

PROJECT = Path(__file__).resolve().parents[2]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for part in iter(lambda: handle.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def protected_table(project):
    project = Path(project)
    freeze_path = project / 'configs/frozen_candidates/20260830_n3_submission_baseline.json'
    frozen = load_json(freeze_path)
    entries = {}
    named = [freeze_path, project / 'train/train_image.json', project / 'train/train_coco.json',
             project / 'scripts/school_selection/unified_infer.py',
             project / 'scripts/school_selection/official_json.py']
    for asset in frozen['weights']:
        path = project / asset['repo_path']
        if sha(path) != asset['sha256']:
            raise ValueError('Frozen N3 weight changed')
        named.append(path)
    for asset in frozen['configs']:
        path = project / asset['path']
        if sha(path) != asset['sha256']:
            raise ValueError('Frozen N3 config changed')
        named.append(path)
    with (project / 'data/n3_20260820/official1100_grouped_folds.csv').open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    labels = load_json(project / 'train/train_image.json')
    if len(rows) != 1100 or len({r['file_name'] for r in rows}) != 1100 or set(labels) != {r['file_name'] for r in rows}:
        raise ValueError('Official membership changed')
    if sum(labels.values()) != 864 or any(type(v) is not int or v not in (0, 1) for v in labels.values()):
        raise ValueError('Official labels changed')
    for row in rows:
        path = project / 'train/images' / row['file_name']
        if int(row['label']) != labels[row['file_name']] or sha(path) != row['sha256']:
            raise ValueError('Official image/source/label mismatch')
        named.append(path)
    for path in named:
        entries[str(path.relative_to(project)).replace('\\', '/')] = {
            'sha256': sha(path), 'bytes': path.stat().st_size}
    return entries


def begin(project, out):
    project, out = Path(project), Path(out)
    if out.exists():
        raise FileExistsError('Preserve existing audit attempt')
    table = protected_table(project)
    out.mkdir(parents=True)
    write_json(out / 'protected_assets.json', table, create=True)
    named = ['README.md', 'AGENTS.md', 'CLAUDE.md',
             'docs/coordination/项目规范_20261007.md',
             'docs/coordination/项目当前状态_20261007.md',
             'docs/coordination/文档索引_20261007.md',
             'docs/coordination/项目目录与资产索引_20261007.md']
    snapshots = []
    for rel in named:
        source = project / rel
        destination = out / 'entry_snapshots' / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError('Snapshot destination exists')
        shutil.copyfile(source, destination)
        if sha(destination) != sha(source):
            raise ValueError('Snapshot SHA mismatch')
        snapshots.append({'original_path': str(source), 'snapshot_path': str(destination),
                          'bytes': source.stat().st_size, 'sha256': sha(source)})
    status = subprocess.run(['git', '-c', 'core.quotepath=false', 'status', '--porcelain=v1'],
                            cwd=project, check=True, capture_output=True, text=True, encoding='utf-8')
    (out / 'git_status_start.txt').write_text(status.stdout, encoding='utf-8')
    write_json(out / 'entry_snapshot_manifest.json', snapshots, create=True)
    new_ledger(out / 'gpu_budget.json')
    write_json(out / 'start_receipt.json', {'protected_files': len(table),
        'official_images': 1100, 'official_positive': 864,
        'entry_snapshots': len(snapshots), 'cloud_state_from_user': 'not_started',
        'cloud_connected': False, 'formal_training_started': False}, create=True)
    return {'protected_files': len(table), 'snapshot_entries': len(snapshots)}


def verify(project, out):
    original = load_json(Path(out) / 'protected_assets.json')
    current = protected_table(project)
    if current != original:
        raise ValueError('Protected asset table changed')
    return {'pass': True, 'protected_files': len(current)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('begin', 'verify'))
    parser.add_argument('--project', type=Path, default=PROJECT)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps((begin if args.stage == 'begin' else verify)(args.project, args.out)))


if __name__ == '__main__':
    main()
