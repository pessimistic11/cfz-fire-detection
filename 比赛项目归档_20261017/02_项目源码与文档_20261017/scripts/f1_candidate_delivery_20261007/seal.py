"""seal: the independent execution seal, binding code/environment/data/init/threshold/qualification.

Admission requires a passing local verification and a new human-confirmed budget range; the
seal is created once and never rewritten. Exit code 4 is returned when the paid range or the
global budget envelope is not satisfied, exactly like the plan's A-stage stop condition.
"""
import argparse
from pathlib import Path

from .common import (CONTRACT, FROZEN, SCOPE, TASKS, InputError, budget_range_admission, guarded,
                     now_utc, object_sha, read, sha, source_binding, validate_production_prepared,
                     validate_verification, write)


def run(prepared, calibration, verification, out, *, budget_range=None, ledger=None):
    out = Path(guarded(out))
    if out.exists():
        raise FileExistsError('Preserve the existing execution seal: ' + str(out))
    manifest = validate_production_prepared(prepared)
    prepared_sha = sha(Path(prepared) / 'data_manifest.json')
    calibration_value = read(calibration)
    if calibration_value.get('scope') != SCOPE + '_calibration' or calibration_value.get('pass') is not True:
        raise InputError('Calibration receipt')
    if sorted(calibration_value['production_ready']) != ['F_official', 'V_official']:
        raise InputError('Both production thresholds must be frozen before sealing')
    receipt = validate_verification(verification)
    if receipt['prepared_manifest_sha256'] != prepared_sha:
        raise InputError('Verification was produced against a different prepared manifest')
    if receipt['calibration_sha256'] != sha(calibration):
        raise InputError('Verification was produced against a different calibration')
    live_sources = object_sha(source_binding())
    if receipt['sources_sha256'] != live_sources:
        raise InputError('Delivery sources changed after verification; re-run verify')
    admission = budget_range_admission(budget_range, ledger)
    logical = manifest['logical_dependencies']
    seal = {
        'schema_version': 1, 'scope': SCOPE + '_execution', 'pass': True, 'tasks': list(TASKS),
        'prepared_sha256': prepared_sha, 'calibration_sha256': sha(calibration),
        'calibration_thresholds': {name: entry['threshold'] for name, entry in calibration_value['candidates'].items()},
        'verification_sha256': sha(verification),
        'sources': source_binding(), 'sources_sha256': live_sources,
        'environment_lock': {key: CONTRACT[key] for key in
                             ('locked_python', 'locked_torch', 'locked_transformers', 'locked_cuda',
                              'locked_ultralytics', 'locked_opencv', 'siglip_revision')},
        'environment_recorded': receipt['environment'],
        'initialization': {
            'yolo11n_sha256': logical['yolo11n_pt']['sha256'],
            'vision_weights_model_sha256': logical['vision_weights_model']['sha256'],
            'vision_weights_config_sha256': logical['vision_weights_config']['sha256'],
            'warm_initialization': None,
            'seed': CONTRACT['seed'],
        },
        'qualification': {'statistics_receipt_sha256': FROZEN['statistics_receipt_sha256'],
                          'statistics_gate_f1_min': CONTRACT['gate_f1_min'],
                          'review_attempt2': 'F:/AI/fire_project/reviews/rev2_full_review_20261007/attempt2/statistics',
                          'official_members': 1100},
        'budget': admission, 'formal_training_started': False, 'created_at_utc': now_utc(),
    }
    write(out, seal)
    print('SEALED ' + seal['scope'])
    return seal


def main():
    parser = argparse.ArgumentParser()
    for key in ('prepared', 'calibration', 'verification', 'out'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--budget-range', help='Human-confirmed stage range JSON (required for a real seal)')
    parser.add_argument('--ledger', help='Global gpu_budget.json ledger path')
    args = parser.parse_args()
    run(args.prepared, args.calibration, args.verification, args.out,
        budget_range=args.budget_range, ledger=args.ledger)


if __name__ == '__main__':
    main()
