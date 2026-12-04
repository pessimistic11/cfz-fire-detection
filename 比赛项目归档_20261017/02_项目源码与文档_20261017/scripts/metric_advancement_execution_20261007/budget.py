"""GPU wall-clock accounting; preparation does not create a billable session."""
from __future__ import annotations

from datetime import datetime, timezone, timedelta
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path

SHANGHAI = timezone(timedelta(hours=8))
RESEARCH_DEADLINE = datetime(2026, 10, 15, 12, tzinfo=SHANGHAI)
GPU_LIMIT = Decimal('200')
WARNING = Decimal('170')
PRODUCTION_RESERVE = Decimal('20')


def money(value):
    if isinstance(value, bool):
        raise ValueError('Boolean is not a cost')
    try:
        out = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError('Invalid cost') from exc
    if not out.is_finite() or out < 0:
        raise ValueError('Cost must be finite and nonnegative')
    return out


def stamp(value):
    dt = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    if dt.tzinfo is None:
        raise ValueError('Billing timestamp needs a timezone')
    return dt.astimezone(timezone.utc)


def load_json(path):
    def pairs(rows):
        out = {}
        for key, value in rows:
            if key in out:
                raise ValueError('Duplicate JSON key')
            out[key] = value
        return out
    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Nonfinite JSON')))


def write_json(path, payload, *, create=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if create:
        with path.open('x', encoding='utf-8', newline='\n') as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write('\n')
    else:
        temporary = path.with_name(path.name + '.tmp')
        with temporary.open('x', encoding='utf-8', newline='\n') as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write('\n')
        temporary.replace(path)


def new_ledger(path):
    payload = {'schema_version': 1, 'plan_date': '2026-10-07',
               'gpu_limit_cny': '200', 'warning_cny': '170',
               'production_reserve_cny': '20', 'storage_accounting': 'separate',
               'historical_30_cny_scope': 'completed; excluded from this ledger',
               'sessions': [], 'storage_quotes': [], 'stage_estimates': [],
               'execution_state': 'LOCAL_PREPARATION_CLOUD_REQUIRED'}
    write_json(path, payload, create=True)
    return payload


def validate_ledger(ledger):
    if (ledger.get('schema_version') != 1 or money(ledger.get('gpu_limit_cny')) != GPU_LIMIT
            or money(ledger.get('production_reserve_cny')) != PRODUCTION_RESERVE
            or money(ledger.get('warning_cny')) != WARNING):
        raise ValueError('Budget contract changed')
    ids = [s['session_id'] for s in ledger['sessions']]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate billing session')
    active = sum(s.get('ended_at_utc') is None for s in ledger['sessions'])
    if active > 1:
        raise ValueError('This plan authorizes one active GPU session at a time')
    for item in ledger['sessions']:
        if money(item['hourly_gpu_cny']) == 0:
            raise ValueError('GPU hourly price must be confirmed and positive')
        start = stamp(item['started_at_utc'])
        if item.get('ended_at_utc') and stamp(item['ended_at_utc']) < start:
            raise ValueError('Billing session ends before it starts')
        if not item.get('billing_start_evidence') or not item.get('hourly_price_evidence'):
            raise ValueError('Session lacks confirmed billing evidence')
    return ledger


def open_session(path, session_id, started_at_utc, hourly_gpu_cny,
                 billing_start_evidence, hourly_price_evidence):
    ledger = validate_ledger(load_json(path))
    if any(s['session_id'] == session_id or s.get('ended_at_utc') is None
           for s in ledger['sessions']):
        raise ValueError('An existing/active session cannot be overwritten')
    if money(hourly_gpu_cny) == 0 or not billing_start_evidence or not hourly_price_evidence:
        raise ValueError('Actual price and billing start must be confirmed')
    ledger['sessions'].append({'session_id': session_id,
        'started_at_utc': stamp(started_at_utc).isoformat(), 'ended_at_utc': None,
        'hourly_gpu_cny': str(money(hourly_gpu_cny)),
        'billing_start_evidence': str(billing_start_evidence),
        'hourly_price_evidence': str(hourly_price_evidence)})
    ledger['execution_state'] = 'CLOUD_SESSION_OPEN'
    validate_ledger(ledger)
    write_json(path, ledger)


def close_session(path, session_id, ended_at_utc, shutdown_evidence):
    ledger = validate_ledger(load_json(path))
    if not shutdown_evidence:
        raise ValueError('Do not infer billing ended from a finished training process')
    matching = [s for s in ledger['sessions'] if s['session_id'] == session_id]
    if len(matching) != 1 or matching[0].get('ended_at_utc') is not None:
        raise ValueError('Session missing or already closed')
    matching[0]['ended_at_utc'] = stamp(ended_at_utc).isoformat()
    matching[0]['shutdown_evidence'] = str(shutdown_evidence)
    validate_ledger(ledger)
    ledger['execution_state'] = 'CLOUD_SESSION_CLOSED'
    write_json(path, ledger)


def spent(ledger, now=None):
    validate_ledger(ledger)
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError('Current time must be timezone-aware')
    total = Decimal('0')
    for session in ledger['sessions']:
        start = stamp(session['started_at_utc'])
        end = stamp(session['ended_at_utc']) if session.get('ended_at_utc') else now
        if end < start:
            raise ValueError('Current time predates session billing start')
        seconds = Decimal(str((end - start).total_seconds()))
        total += seconds / Decimal('3600') * money(session['hourly_gpu_cny'])
    return total


def admit_stage(ledger, forecast_hours, hourly_gpu_cny, *, kind,
                scope_authorized, now=None):
    """Non-mutating guard. A cost estimate alone never authorizes an experiment."""
    now = now or datetime.now(timezone.utc)
    if kind not in {'research', 'production', 'engineering'}:
        raise ValueError('Unknown paid stage')
    hours = money(forecast_hours)
    price = money(hourly_gpu_cny)
    if hours == 0 or price == 0:
        raise ValueError('A paid stage needs positive measured duration and price')
    current = spent(ledger, now)
    forecast = hours * price
    cap = GPU_LIMIT if kind == 'production' else GPU_LIMIT - PRODUCTION_RESERVE
    problems = []
    if scope_authorized is not True:
        problems.append('PENDING_SCOPE_AUTHORIZATION')
    if current + forecast > cap:
        problems.append('GPU_BUDGET_OR_PRODUCTION_RESERVE')
    if kind == 'research':
        if now.astimezone(SHANGHAI) >= RESEARCH_DEADLINE:
            problems.append('RESEARCH_START_DEADLINE')
        if now + timedelta(seconds=float(hours * 3600)) > RESEARCH_DEADLINE:
            problems.append('RESEARCH_CANNOT_FINISH_BEFORE_FREEZE')
    return {'allowed': not problems, 'problems': problems,
            'spent_gpu_cny': str(current), 'forecast_gpu_cny': str(forecast),
            'remaining_gpu_cny': str(GPU_LIMIT - current),
            'warning': current >= WARNING,
            'hourly_price_is_historical_default': False,
            'storage_included': False}


def visual_workload(records, *, phase='full'):
    if phase not in {'full', 'pilot', 'rest'}:
        raise ValueError('Unknown training phase')
    from itertools import combinations
    tasks = [('D' + str(i) + str(j), {i, j}) for i, j in combinations(range(5), 2)]
    tasks += [('E' + str(i), {i}) for i in range(5)]
    pilot = {'D02', 'D12', 'D23', 'D24', 'E2'}
    rows = []
    for name, excluded in tasks:
        if phase == 'pilot' and name not in pilot or phase == 'rest' and name in pilot:
            continue
        members = [r for r in records if int(r['fold']) not in excluded]
        if not members or any(type(r['label']) is not int or r['label'] not in (0, 1) for r in members):
            raise ValueError('Invalid training labels')
        n = len(members)
        positive = sum(r['label'] for r in members)
        rows.append({'task': name, 'train_images': n, 'positive': positive,
                     'negative': n - positive, 'epochs': 20,
                     'updates': 20 * ((n + 7) // 8)})
    return {'phase': phase, 'tasks_per_arm': rows,
            'train_members_sum_per_arm': sum(r['train_images'] for r in rows),
            'image_visits_two_arms': 40 * sum(r['train_images'] for r in rows),
            'optimizer_updates_two_arms': 2 * sum(r['updates'] for r in rows)}


def estimate_visual(records, timings, *, phase='full'):
    """Class-weighted real timing; all durations include required scoring/recovery."""
    work = visual_workload(records, phase=phase)
    seconds = 0.0
    for arm in ('frozen', 'adapted'):
        for cls in ('positive', 'negative'):
            value = float(money(timings[arm + '_' + cls + '_seconds_per_image']))
            if value == 0:
                raise ValueError('Measured training throughput is missing')
            seconds += 20 * sum(r[cls] for r in work['tasks_per_arm']) * value
    required = ('cache_seconds', 'rgb_scoring_seconds', 'upload_seconds',
                'environment_seconds', 'recovery_seconds')
    for key in required:
        seconds += float(money(timings[key]))
    return {**work, 'measured_seconds_before_buffer': seconds,
            'buffer_fraction': 0.25, 'forecast_hours': seconds * 1.25 / 3600,
            'basis': 'class-weighted end-to-end timing, not repeated two-image smoke'}
