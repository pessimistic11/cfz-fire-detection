"""verify: local isolation and interface tests over prepared, environment, init and thresholds.

Local scope records the measured environment without a GPU; execution scope enforces the
frozen lock. The cloud real-engineering receipts (numerics, throughput) are separate and
are never replaced by this local receipt.
"""
import argparse
import json
from pathlib import Path

from . import checks
from .common import (CONTRACT, FROZEN, SCOPE, InputError, check_sha, environment, guarded, now_utc,
                     object_sha, read, sha, source_binding, validate_production_prepared,
                     vision_backbone_contract, write)


def run(prepared, calibration, weights, yolo_initial, out, *, project=None, env_scope='local',
        reference_prepared=None):
    out = Path(guarded(out))
    if out.exists():
        raise FileExistsError('Preserve the existing verification receipt: ' + str(out))
    manifest = validate_production_prepared(prepared)
    prepared_sha = sha(Path(prepared) / 'data_manifest.json')
    for name, expected in FROZEN.items():
        if name == 'yolo11n_sha256':
            check_sha(yolo_initial, expected, 'yolo11n.pt')
        elif name == 'official_folds_csv_sha256':
            check_sha(Path(project) / 'data/n3_20260820/official1100_grouped_folds.csv', expected, 'Official folds CSV')
    logical = manifest['logical_dependencies']
    if logical.get('vision_weights_model', {}).get('sha256') != sha(Path(weights) / 'model.safetensors'):
        raise InputError('Vision weights differ from the prepared binding')
    if logical.get('vision_weights_config', {}).get('sha256') != sha(Path(weights) / 'config.json'):
        raise InputError('Vision config differs from the prepared binding')
    backbone = vision_backbone_contract(weights)
    labels = read(Path(prepared) / 'yn_labels_sha256.json')
    if len(labels) != 1100 or sum(1 for name in labels if sha(Path(prepared) / 'yn_labels' / name) != labels[name]):
        raise InputError('Derived label set changed after preparation')
    calibration_value = read(calibration)
    if calibration_value.get('scope') != SCOPE + '_calibration' or calibration_value.get('pass') is not True:
        raise InputError('Calibration receipt')
    if calibration_value['basis']['statistics_receipt_sha256'] != FROZEN['statistics_receipt_sha256']:
        raise InputError('Calibration basis')
    thresholds = {}
    for candidate, entry in calibration_value['candidates'].items():
        value = entry['threshold_float']
        if not (0.0 < value <= 1.0) or repr(float(value)) != entry['threshold']:
            raise InputError('Threshold representation: ' + candidate)
        cross = entry.get('cross_check_independent_review', {})
        if cross.get('available') and cross.get('equal') is not True:
            raise InputError('Threshold disagrees with the independent review implementation: ' + candidate)
        thresholds[candidate] = entry['threshold']
    reference = None
    if reference_prepared:
        reference = read(Path(reference_prepared) / 'data_manifest.json')
        if json.dumps(reference['records'], sort_keys=True) != json.dumps(manifest['records'], sort_keys=True):
            raise InputError('Records differ from the recovered rev2 prepared manifest')
    for path in manifest['dependencies']:
        guarded(path)
    results = checks.run_all()
    if not all(item['pass'] for item in results):
        raise InputError('Interface checks failed: ' + ','.join(item['name'] for item in results if not item['pass']))
    receipt = {
        'schema_version': 1, 'scope': SCOPE + '_verification', 'pass': True,
        'prepared_manifest_sha256': prepared_sha, 'calibration_sha256': sha(calibration),
        'yn_labels_sha256': sha(Path(prepared) / 'yn_labels_sha256.json'),
        'vision_weights_model_sha256': sha(Path(weights) / 'model.safetensors'),
        'vision_weights_config_sha256': sha(Path(weights) / 'config.json'),
        'yolo11n_sha256': sha(yolo_initial),
        'thresholds': thresholds, 'tasks': [task['task'] for task in manifest['tasks']],
        'vision_backbone': backbone,
        'sources': source_binding(), 'sources_sha256': object_sha(source_binding()),
        'environment': environment(env_scope), 'environment_scope': env_scope,
        'interface_checks': results,
        'reference_prepared_compared': bool(reference_prepared),
        'reference_prepared_manifest_sha256': sha(Path(reference_prepared) / 'data_manifest.json') if reference else None,
        'isolation': {'protected_paths_refused': True, 'no_test_images_read': True,
                      'official_membership': 1100, 'excluded_folds': []},
        'finished_at_utc': now_utc(),
    }
    write(out, receipt)
    print(json.dumps({'VERIFIED_LOCAL': True, 'thresholds': thresholds,
                      'checks': len(results)}, ensure_ascii=False))
    return receipt


def main():
    parser = argparse.ArgumentParser()
    for key in ('prepared', 'calibration', 'weights', 'yolo-initial', 'out'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--project')
    parser.add_argument('--environment-scope', default='local', choices=['local', 'execution'])
    parser.add_argument('--reference-prepared')
    args = parser.parse_args()
    run(args.prepared, args.calibration, args.weights, args.yolo_initial, args.out,
        project=args.project, env_scope=args.environment_scope, reference_prepared=args.reference_prepared)


if __name__ == '__main__':
    main()
