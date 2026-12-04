"""FINAL_YN_seed*: the three production YOLO11n fits on all 1100 images.

The frozen P3 detector recipe is executed through its own worker module as a subprocess;
the delivery owns the state machine, seal binding, member verification and acceptance. The
old KEEP_N3 export interface and the old run verdicts are never touched.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

from .common import (CONTRACT, InputError, TrainingFailure, environment, read, sha, source_binding,
                     transitions, validate_production_prepared, write)


def _protocol():
    from scripts.metric_advancement_20261002 import protocol
    return protocol


def member_table(prepared, records):
    """Image SHA (official) plus derived-label SHA (byte-equal to the archived P3 labels)."""
    labels = read(Path(prepared) / 'yn_labels_sha256.json')
    table = {}
    for record in records:
        name = Path(record['file_name']).stem + '.txt'
        if name not in labels:
            raise InputError('Derived label manifest misses: ' + name)
        table[record['file_name']] = {'image_sha256': record['sha256'], 'label_sha256': labels[name]}
    return table


def build_dataset(out, project, prepared, records):
    """images/labels are links to read-only official sources; train.txt is absolute paths."""
    dataset = Path(out) / 'dataset'
    dataset.mkdir(parents=True, exist_ok=True)
    images_link, labels_link = dataset / 'images', dataset / 'labels'
    for target, link in ((Path(project) / 'train/images', images_link),
                         (Path(prepared) / 'yn_labels', labels_link)):
        if not link.exists():
            if os.name == 'nt':
                import _winapi
                _winapi.CreateJunction(str(target), str(link))
            else:
                os.symlink(str(target), str(link))
    members = sorted(record['file_name'] for record in records)
    train_txt = dataset / 'train.txt'
    # LF on every platform: the manifest binds this file by SHA and the cloud host re-reads it.
    train_txt.write_text('\n'.join(str((images_link / name).resolve().as_posix()) for name in members) + '\n',
                         encoding='utf-8', newline='')
    data_yaml = dataset / 'data.yaml'
    data_yaml.write_text(f"path: {dataset.as_posix()}\ntrain: {train_txt.as_posix()}\n"
                         f"val: {train_txt.as_posix()}\nnc: 1\nnames:\n  0: fire\n", encoding='utf-8', newline='')
    return {'dataset': dataset, 'train_txt': train_txt, 'members': members}


def spec_for(out, project, prepared, records, seed, yolo_initial, epochs):
    protocol = _protocol()
    built = build_dataset(out, project, prepared, records)
    overrides = dict(protocol.DETECTOR_OVERRIDES)
    overrides.update({'model': str(Path(yolo_initial).resolve()),
                      'data': str(built['dataset'] / 'data.yaml'),
                      'project': str(Path(out).resolve()), 'name': 'train', 'exist_ok': True,
                      'seed': int(seed), 'epochs': int(epochs)})
    spec = {'task_id': f'FINAL_YN_seed{seed}', 'arch': 'yolo11n', 'seed': int(seed),
            'initial_weights': str(Path(yolo_initial).resolve()),
            'initial_weights_sha256': sha(yolo_initial),
            'train_members_n': len(records), 'val_members_n': len(records),
            'train_members': built['members'], 'members': member_table(prepared, records),
            'images_dir': str((Path(project) / 'train/images').resolve()),
            'labels_dir': str((Path(prepared) / 'yn_labels').resolve()),
            'train_txt': str(built['train_txt']), 'train_txt_sha256': sha(built['train_txt']),
            'frozen_protocol_sha256': None,
            'expected_save_dir': str(Path(out).resolve() / 'train'),
            'overrides': overrides, 'run_dir': str(Path(out).resolve())}
    return spec


def _worker(spec, mode, log_path):
    spec_path = Path(log_path).parent / f'spec_{mode}.json'
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    write(spec_path, spec)
    command = [sys.executable, '-m', 'scripts.metric_advancement_20261002.detector_worker',
               '--spec', str(spec_path), '--mode', mode]
    with Path(log_path).open('w', encoding='utf-8') as log:
        return subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode


def validate_training_manifest(manifest, out, spec):
    if manifest.get('epochs_done') != spec['overrides']['epochs']:
        raise InputError('Completed epoch count')
    if manifest.get('violations'):
        raise InputError('Protocol drift recorded: ' + str(manifest['violations'][:3]))
    if manifest.get('optimizer_steps_total', 0) <= 0:
        raise InputError('Optimizer never stepped')
    if manifest.get('last_pt_sha256') != sha(Path(out) / 'train/weights/last.pt'):
        raise InputError('last.pt hash')
    if manifest.get('train_members_n') != len(spec['members']):
        raise InputError('Training membership')
    if manifest.get('train_txt_sha256') != spec['train_txt_sha256']:
        raise InputError('train.txt binding')
    return manifest


def train(out, project, prepared, records, seed, yolo_initial, *, epochs=None):
    """RUNNING -> TRAINED through the frozen P3 worker; failures preserve the site."""
    out = Path(out)
    if out.exists():
        raise TrainingFailure('Attempt directory exists; a RUNNING or failed site is never reused')
    out.mkdir(parents=True)
    epochs = int(epochs if epochs is not None else CONTRACT['yn_epochs'])
    spec = spec_for(out, project, prepared, records, seed, yolo_initial, epochs)
    state = {'phase': 'RUNNING', 'task': f'FINAL_YN_seed{seed}', 'binding': None, 'artifacts': {}}
    write(out / 'state.json', state)
    write(out / 'train_manifest_input.json', {'spec': spec, 'binding': binding(prepared, yolo_initial, seed)})
    try:
        code = _worker(spec, 'train', out / 'logs/train.log')
        if code != 0:
            failure = read(out / 'train_failed.json') if (out / 'train_failed.json').exists() else {}
            raise TrainingFailure(f'Detector worker exit={code}: ' + str(failure.get('message', ''))[:200])
        manifest = validate_training_manifest(read(out / 'train_manifest.json'), out, spec)
        state = transitions(state, 'TRAINED')
        state['artifacts'] = {name: sha(out / name) for name in ('train_manifest.json', 'train_manifest_input.json')}
        state['artifacts']['train/weights/last.pt'] = sha(out / 'train/weights/last.pt')
        state['binding'] = read(out / 'train_manifest_input.json')['binding']
        write(out / 'state.json', state, replace=True)
        print(f'FINAL_YN_seed{seed} TRAINED steps={manifest["optimizer_steps_total"]}', flush=True)
    except BaseException as exc:
        write(out / 'training_failure.json', {'error': repr(exc), 'phase': 'RUNNING',
                                              'policy': 'Preserve attempt; no incomplete production fit reuse'})
        raise
    return state


def binding(prepared, yolo_initial, seed):
    protocol = _protocol()
    return {
        'task': f'FINAL_YN_seed{seed}', 'seed': int(seed),
        'prepared_sha256': sha(Path(prepared) / 'data_manifest.json'),
        'yn_labels_sha256': sha(Path(prepared) / 'yn_labels_sha256.json'),
        'initial_weights_sha256': sha(yolo_initial),
        'detector_overrides_sha256': json.dumps(protocol.DETECTOR_OVERRIDES, sort_keys=True),
        'delivery_sources_sha256': source_binding(),
        'environment': environment('execution'),
        'contract': CONTRACT,
    }


def score_images(out_dir, last_pt, images, *, device=0, task_id='score'):
    """One score worker pass; returns {file_name: score} with the fixed inference recipe."""
    protocol = _protocol()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = {'task_id': task_id, 'last_pt': str(Path(last_pt).resolve()),
            'score_images': [str(Path(image).resolve()) for image in images],
            'inference': dict(protocol.DETECTOR_INFERENCE), 'run_dir': str(out_dir.resolve()),
            'device': device}
    code = _worker(spec, 'score', out_dir / 'score.log')
    if code != 0:
        raise TrainingFailure(f'Score worker exit={code}')
    with (out_dir / 'scores_raw.csv').open(encoding='utf-8', newline='') as handle:
        rows = list(csv.reader(handle))[1:]
    names = [row[0] for row in rows]
    if names != [Path(image).name for image in images] or len(set(names)) != len(names):
        raise InputError('Score worker membership/order mismatch')
    return {row[0]: float(row[1]) for row in rows}, rows


def accept_fit(project, prepared, out, records, seed, device=0):
    """Reload, membership re-verification and a deterministic double-score gate."""
    out = Path(out)
    state = read(out / 'state.json')
    if state['phase'] not in ('TRAINED', 'VERIFIED'):
        raise InputError('A training run alone is not a complete production fit')
    if read(out / 'train_manifest_input.json')['binding'] != state['binding']:
        raise InputError('Fit binding changed')
    for name, expected in state['artifacts'].items():
        if sha(out / name) != expected:
            raise InputError('Artifact hash mismatch: ' + name)
    manifest = read(out / 'train_manifest.json')
    if manifest['last_pt_sha256'] != sha(out / 'train/weights/last.pt'):
        raise InputError('last.pt hash')
    table = member_table(prepared, records)
    for name, expected in table.items():
        if sha(Path(project) / 'train/images' / name) != expected['image_sha256']:
            raise InputError('Acceptance image SHA: ' + name)
        label = Path(prepared) / 'yn_labels' / (Path(name).stem + '.txt')
        if sha(label) != expected['label_sha256']:
            raise InputError('Acceptance label SHA: ' + name)
    sample = [record['file_name'] for record in records if record['label'] == 1][:8] + \
             [record['file_name'] for record in records if record['label'] == 0][:8]
    paths = [Path(project) / 'train/images' / name for name in sample]
    first, rows_first = score_images(out / 'acceptance_score_attempt1', out / 'train/weights/last.pt', paths,
                                     device=device, task_id=f'FINAL_YN_seed{seed}:accept1')
    second, rows_second = score_images(out / 'acceptance_score_attempt2', out / 'train/weights/last.pt', paths,
                                       device=device, task_id=f'FINAL_YN_seed{seed}:accept2')
    if rows_first != rows_second:
        raise InputError('Detector reload double-score is not deterministic')
    if any(not 0.0 <= value <= 1.0 for value in first.values()):
        raise InputError('Detector score outside [0,1]')
    return {'pass': True, 'phase_eligible': 'VERIFIED', 'task': f'FINAL_YN_seed{seed}',
            'members_verified': len(table), 'sample_rows': len(sample),
            'deterministic_double_score': True, 'last_pt_sha256': manifest['last_pt_sha256'],
            'optimizer_steps_total': manifest['optimizer_steps_total'],
            'binding_sha256': sha(out / 'train_manifest_input.json')}


def run(project, prepared, out, seed, yolo_initial, device=0, epochs=None):
    records = validate_production_prepared(prepared)['records']
    state = train(out, project, prepared, records, seed, yolo_initial, epochs=epochs)
    index = 1
    while (Path(out) / f'acceptance_attempt{index}.json').exists():
        index += 1
    filename = f'acceptance_attempt{index}.json'
    try:
        result = accept_fit(project, prepared, out, records, seed, device)
    except BaseException as exc:
        write(Path(out) / filename, {'pass': False, 'error': repr(exc), 'phase': 'TRAINED'})
        raise
    write(Path(out) / filename, result)
    if result.get('pass') is not True:
        raise InputError('Independent acceptance failed')
    state = transitions(state, 'VERIFIED')
    state['artifacts'][filename] = sha(Path(out) / filename)
    write(Path(out) / 'state.json', state, replace=True)
    return state


def main():
    parser = argparse.ArgumentParser()
    for key in ('project', 'prepared', 'out', 'yolo-initial'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--seed', type=int, required=True, choices=CONTRACT['yn_seeds'])
    parser.add_argument('--device', type=int, default=0)
    args = parser.parse_args()
    print(run(args.project, args.prepared, args.out, args.seed, args.yolo_initial, args.device)['phase'])


if __name__ == '__main__':
    main()
