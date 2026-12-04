"""fit-final: run one sealed production task; RUNNING -> TRAINED -> VERIFIED, never auto-retrained.

The seal is re-validated against the live sources, prepared manifest, calibration and
thresholds before any task starts, so a code or data change after sealing stops the run
instead of silently producing a differently-bound model.
"""
import argparse
from pathlib import Path

from . import detector, visual
from .common import (SCOPE, TASKS, VISUAL_TASK, YN_TASKS, InputError, guarded, object_sha, read, sha,
                     source_binding)


def validate_seal(seal_path, prepared, calibration):
    seal = read(seal_path)
    if seal.get('scope') != SCOPE + '_execution' or seal.get('pass') is not True:
        raise InputError('Execution seal scope')
    if seal['prepared_sha256'] != sha(Path(prepared) / 'data_manifest.json'):
        raise InputError('Seal/prepared mismatch')
    if seal['calibration_sha256'] != sha(calibration):
        raise InputError('Seal/calibration mismatch')
    if seal['sources_sha256'] != object_sha(source_binding()):
        raise InputError('Delivery sources changed after sealing')
    if sorted(seal.get('tasks', [])) != sorted(TASKS):
        raise InputError('Seal task set')
    return seal


def run(task, seal_path, out, *, project, weights=None, yolo_initial, prepared, calibration,
        cache_root=None, old_prepared=None, ledger=None, device=0, cache_verify_limit=None):
    seal = validate_seal(seal_path, prepared, calibration)
    if task not in seal['tasks']:
        raise InputError('Task outside the sealed set: ' + task)
    out = Path(guarded(out))
    if task == VISUAL_TASK:
        if not cache_root or not old_prepared:
            raise InputError('FINAL_VISUAL needs the verified prefix cache and the old prepared manifest')
        return visual.run(project, weights, prepared, cache_root, old_prepared, out, calibration, seal_path,
                          ledger=ledger, limit=cache_verify_limit)
    if task not in YN_TASKS:
        raise InputError('Unknown production task: ' + task)
    seed = int(task.replace('FINAL_YN_seed', ''))
    return detector.run(project, prepared, out, seed, yolo_initial, device=device)


def main():
    parser = argparse.ArgumentParser()
    for key in ('seal', 'task', 'out', 'project', 'prepared', 'calibration', 'yolo-initial'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--weights')
    parser.add_argument('--cache')
    parser.add_argument('--old-prepared')
    parser.add_argument('--ledger')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--cache-verify-limit', type=int)
    args = parser.parse_args()
    print(run(args.task, args.seal, args.out, project=args.project, weights=args.weights,
              yolo_initial=args.yolo_initial, prepared=args.prepared, calibration=args.calibration,
              cache_root=args.cache, old_prepared=args.old_prepared, ledger=args.ledger,
              device=args.device, cache_verify_limit=args.cache_verify_limit)['phase'])


if __name__ == '__main__':
    main()
