"""D6 scheduling: single owner, atomic claims, effective-phase skip and dry-run dispatch.

One owner and one dispatcher per run root; each task is claimed atomically with an
exclusive file, so a second scheduler can never start the same task. A task is skipped
only when its state is VERIFIED and its binding plus every artifact hash still match;
RUNNING/TRAINED/SCORED sites are preserved for a new attempt instead of being rerun.
`dispatch` is dry-run by default: it prints the allowed task list and starts nothing.
"""
import os
from contextlib import contextmanager
import time
from pathlib import Path

from .common import (EXTERNAL_TASK, PILOT_TASKS, PRODUCTION_TASK, REST_TASKS, TASK_TABLE,
                     InputError, TrainingFailure, now_utc, read, sha, write)


@contextmanager
def single_training_slot(runs_root, owner_id, task_id):
    """Single path before a new-init dual benchmark passes."""
    with training_slot(runs_root, owner_id, task_id, maximum=1):
        yield


@contextmanager
def training_slot(runs_root, owner_id, task_id, *, maximum=1, admission_sha256=None):
    """Atomic one/two-slot admission; conflicting modes or receipts cannot mix."""
    if maximum not in (1, 2) or (maximum == 2 and not admission_sha256):
        raise InputError('Two slots require the accepted actual benchmark SHA')
    root=Path(runs_root); arbiter=root/'slot_arbiter.json'
    locked=False
    for _ in range(20):
        try:
            with arbiter.open('x',encoding='utf8') as handle:
                import json
                json.dump({'owner':owner_id,'pid':os.getpid()},handle)
            locked=True; break
        except FileExistsError:
            time.sleep(.025)
    if not locked:
        raise InputError('Slot arbiter occupied; inspect the other dispatcher without overwriting')
    paths=[root/'active_training.json',root/'active_training_slot2.json']
    selected=None
    try:
        occupied=[read(path) for path in paths if path.exists()]
        if any(item.get('maximum')!=maximum or item.get('admission_sha256')!=admission_sha256 for item in occupied):
            raise InputError('Cannot mix serial/unreviewed dual paths or benchmark identities')
        for path in paths[:maximum]:
            if not path.exists():
                write(path,{'owner':owner_id,'task':task_id,'pid':os.getpid(), 'maximum':maximum,
                    'admission_sha256':admission_sha256,'started_at_utc':now_utc()})
                selected=path; break
        if selected is None:
            raise InputError('All admitted training slots are occupied')
    finally:
        arbiter.unlink()
    try:
        yield
    finally:
        if selected:
            selected.unlink()


def validate_dual_receipt(path, *, project, external_encoder, reference_head, cache_root):
    from .lifecycle import identity
    if not path:
        return {'maximum':1,'admission_sha256':None}
    receipt=read(path)
    if receipt.get('scope')!='external_visual_adaptation_v2_20261009_dual_benchmark' \
            or receipt.get('pass') is not True or receipt.get('admitted') is not True:
        raise InputError('An actual passing dual benchmark is required; slow runs use serial without this flag')
    expected={**identity(project),'external_encoder_sha256':sha(external_encoder),
        'reference_head_sha256':sha(reference_head),'cache_manifest_sha256':sha(Path(cache_root)/'manifest.json')}
    if any(receipt.get(key)!=value for key,value in expected.items()):
        raise InputError('Dual benchmark initialization/source/cache binding changed')
    times=receipt.get('dual_wall_seconds',[]); baseline=receipt.get('serial_wall_seconds',0)
    import math
    if len(times)!=3 or not math.isfinite(baseline) or baseline<=0 \
            or any(not math.isfinite(t) or t<=0 or baseline/t<1.20 for t in times) \
            or receipt.get('task_pair')!=['D02','D12'] or receipt.get('image_count_per_task')!=96 \
            or receipt.get('updates_per_task')!=12 or len(receipt.get('comparisons',[]))!=3:
        raise InputError('Dual benchmark actual measurements contract')
    limits={'loss':1e-5,'gradient':1e-6,'parameter':1e-6,'logit':1e-4}
    for measured in receipt['comparisons']:
        if set(measured)!=set(receipt['task_pair']):
            raise InputError('Dual numerical evidence is missing a paired task')
        for differences in measured.values():
            if set(differences)!=set(limits) or any(not math.isfinite(v) or v<0 or v>limits[k]
                for k,v in differences.items()):
                raise InputError('Dual numerical evidence violates the frozen tolerance')
    return {'maximum':2,'admission_sha256':sha(path)}


def owner_guard(runs_root, owner_id, *, force=False):
    """One owner per run root; a different owner is refused unless the run root is empty."""
    runs_root = Path(runs_root)
    path = runs_root / 'owner.json'
    if path.exists():
        owner = read(path)
        if owner.get('owner') != owner_id and not force:
            raise InputError('Run root already owned by %s since %s'
                             % (owner.get('owner'), owner.get('started_at_utc')))
        return owner
    record = {'owner': owner_id, 'started_at_utc': now_utc(), 'pid': os.getpid()}
    write(path, record)
    return record


def claim_task(runs_root, task_id, owner_id):
    """Atomic task claim: an exclusive file means a second dispatcher cannot start it."""
    claims = Path(runs_root) / 'claims'
    claims.mkdir(parents=True, exist_ok=True)
    path = claims / f'claim_{task_id}.json'
    try:
        with path.open('x', encoding='utf-8') as handle:
            import json
            json.dump({'task': task_id, 'owner': owner_id, 'claimed_at_utc': now_utc()}, handle,
                      ensure_ascii=False, indent=2)
    except FileExistsError:
        existing = read(path)
        raise InputError('Task already claimed by %s at %s: %s'
                         % (existing.get('owner'), existing.get('claimed_at_utc'), task_id))
    return path


def release_task(runs_root, task_id, owner_id):
    path = Path(runs_root) / 'claims' / f'claim_{task_id}.json'
    if not path.exists():
        raise InputError('No claim to release: ' + task_id)
    existing = read(path)
    if existing.get('owner') != owner_id:
        raise InputError('Only the claiming owner may release: ' + task_id)
    path.unlink()
    return True


def verified_skip(state, expected_binding, fit_dir):
    """Skip only when VERIFIED, the binding is unchanged and every artifact hash still matches."""
    if state.get('phase') != 'VERIFIED':
        return False
    if state.get('binding') != expected_binding:
        return False
    for name, expected in state.get('artifacts', {}).items():
        if sha(Path(fit_dir) / name) != expected:
            return False
    return True


def task_order(*, phase='pilot'):
    """The frozen dispatch order: D02 first for the first real fit, then the rest."""
    if phase == 'pilot':
        return ['D02'] + [task for task in PILOT_TASKS if task != 'D02']
    if phase == 'rest':
        return list(REST_TASKS)
    if phase == 'all':
        return ['D02'] + [task for task in PILOT_TASKS if task != 'D02'] + list(REST_TASKS)
    raise InputError('Unknown dispatch phase: ' + str(phase))


def dispatch_plan(*, runs_root, tasks, owner_id, expected_binding_of=None, phase='pilot'):
    """Dry-run plan: for every task, whether it would dispatch, skip or be preserved.

    Never starts work and never claims; a task with an existing claim is reported as claimed.
    """
    runs_root = Path(runs_root)
    plan = []
    for task_id in (tasks if tasks is not None else task_order(phase=phase)):
        if task_id in TASK_TABLE:
            row = {'task': task_id, 'updates': TASK_TABLE[task_id]['updates'],
                   'n_train': TASK_TABLE[task_id]['n_train']}
        else:
            row = {'task': task_id}
        fit_dir = runs_root / 'fits' / task_id
        claim_path = runs_root / 'claims' / f'claim_{task_id}.json'
        entry = {'task': task_id, 'table': row}
        if claim_path.exists():
            entry['action'] = 'claimed'
            entry['claim'] = read(claim_path)
        elif fit_dir.exists() and (fit_dir / 'state.json').exists():
            state = read(fit_dir / 'state.json')
            expected = expected_binding_of(task_id) if expected_binding_of else None
            if expected is not None and verified_skip(state, expected, fit_dir):
                entry['action'] = 'skip_verified'
            elif state.get('phase') in ('RUNNING', 'TRAINED', 'SCORED'):
                entry['action'] = 'preserve_incomplete'
                entry['phase'] = state.get('phase')
            elif state.get('phase') == 'VERIFIED':
                entry['action'] = 'review_binding'
            else:
                entry['action'] = 'unknown_state'
        else:
            entry['action'] = 'dispatch'
        plan.append(entry)
    return {'dry_run': True, 'owner': owner_id, 'phase': phase,
            'dispatchable': sorted(entry['task'] for entry in plan if entry['action'] == 'dispatch'),
            'plan': plan, 'started_anything': False}


def dispatch_guard(*, runs_root, owner_id, phase, ledger=None, forecast_hours=None,
                   hourly_gpu_cny=None, remaining_hours=None):
    """The pre-dispatch stop rules: enough remaining range and recovery margin, else refuse."""
    if remaining_hours is not None and forecast_hours is not None and remaining_hours < forecast_hours * 1.25:
        raise TrainingFailure('Remaining range cannot finish the stage plus recovery margin; stop')
    if ledger is not None:
        from .common import budget_admission
        budget_admission(ledger, forecast_hours, hourly_gpu_cny, kind='research', scope_authorized=True)
    return {'guard': 'passed', 'phase': phase, 'owner': owner_id}
