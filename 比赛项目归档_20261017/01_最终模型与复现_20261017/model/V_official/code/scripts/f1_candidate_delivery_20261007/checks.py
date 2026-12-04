"""Interface and isolation checks shared by `verify` and the test suite.

Pure, deterministic and GPU-free: threshold-rule semantics, strict JSON, submission
validator, exit-code mapping, state machine, prepared contract and the delivery's own
isolation scan. The receipt records each check by name.
"""
import json
import math
import tempfile
from pathlib import Path

from . import common
from .common import (BudgetFailure, EnvironmentFailure, InputError, NumericFailure, TrainingFailure,
                     load_resume, object_sha, read, transitions, validate_production_prepared)
from .thresholds import choose_threshold
from .predict import validate_submission


def _check(name, function):
    try:
        detail = function()
        return {'name': name, 'pass': True, 'detail': detail}
    except Exception as exc:  # noqa: BLE001 - a failing check is recorded, not raised
        return {'name': name, 'pass': False, 'detail': repr(exc)}


def threshold_semantics():
    threshold, counts, _ = choose_threshold([0, 1], [0.1, 0.9])
    assert threshold == 0.5 and counts == {'tp': 1, 'fp': 0, 'fn': 0, 'tn': 1}, (threshold, counts)
    threshold, counts, _ = choose_threshold([1, 0, 1, 0], [0.9, 0.8, 0.5, 0.4])
    assert threshold == 0.45 and counts == {'tp': 2, 'fp': 1, 'fn': 0, 'tn': 1}, (threshold, counts)
    top = 0.5
    neighbor = math.nextafter(0.5, 1.0)
    threshold, counts, trace = choose_threshold([0, 1], [top, neighbor])
    assert threshold == neighbor and counts == {'tp': 1, 'fp': 0, 'fn': 0, 'tn': 1}, (threshold, counts)
    assert any(row['midpoint_unrepresentable'] for row in trace)
    threshold, counts, _ = choose_threshold([1, 0], [1.0, 0.5])
    assert threshold == 0.75 and counts == {'tp': 1, 'fp': 0, 'fn': 0, 'tn': 1}, (threshold, counts)
    threshold, counts, _ = choose_threshold([0, 0, 0], [0.2, 0.6, 0.4])
    assert threshold == 0.8 and counts == {'tp': 0, 'fp': 0, 'fn': 0, 'tn': 3}, (threshold, counts)
    # Property: the chosen interval is maximal on (exact F1, recall, width, lower representative).
    labels = [1, 0, 1, 1, 0, 0, 1, 0, 1, 0]
    scores = [0.91, 0.12, 0.55, 0.53, 0.51, 0.09, 0.88, 0.31, 0.5, 0.49]
    threshold, counts, trace = choose_threshold(labels, scores)
    intervals = [row for row in trace if 'f1' in row]
    best = max((row['f1'], row['recall'], row['width'], -row['representative']) for row in intervals)
    chosen = next(row for row in intervals if row['representative'] == threshold)
    assert (chosen['f1'], chosen['recall'], chosen['width'], -chosen['representative']) == best
    return {'thresholds_checked': 6, 'chosen': threshold, 'confusion': counts}


def strict_json():
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        (folder / 'duplicate.json').write_text('{"a": 1, "a": 2}', encoding='utf-8')
        try:
            read(folder / 'duplicate.json')
            raise AssertionError('duplicate keys accepted')
        except InputError:
            pass
        (folder / 'nan.json').write_text('{"a": NaN}', encoding='utf-8')
        try:
            read(folder / 'nan.json')
            raise AssertionError('NaN accepted')
        except InputError:
            pass
    return {'duplicate_keys_refused': True, 'nonfinite_refused': True}


def submission_contract():
    names = ['a.jpg', 'b.jpg']
    validate_submission({'a.jpg': 0, 'b.jpg': 1}, names)
    bad = [{'a.jpg': 0}, {'a.jpg': 0, 'b.jpg': 1, 'c.jpg': 0}, {'a.jpg': True, 'b.jpg': 1},
           {'a.jpg': 1.0, 'b.jpg': 1}, {'a.jpg': '1', 'b.jpg': 1}, {'a.jpg': 2, 'b.jpg': 1}]
    refused = 0
    for document in bad:
        try:
            validate_submission(document, names)
        except InputError:
            refused += 1
    assert refused == len(bad), refused
    return {'valid_accepted': True, 'invalid_refused': refused}


def exit_codes():
    mapping = {InputError: 2, EnvironmentFailure: 3, NumericFailure: 3, TrainingFailure: 3, BudgetFailure: 4}
    for exception, expected in mapping.items():
        assert exception.exit_code == expected, exception
    assert common.EXIT_OK == 0
    return {exception.__name__: exception.exit_code for exception in mapping}


def state_machine():
    state = {'phase': 'RUNNING'}
    trained = transitions(state, 'TRAINED')
    verified = transitions(trained, 'VERIFIED')
    assert [trained['phase'], verified['phase']] == ['TRAINED', 'VERIFIED']
    for bad in ('VERIFIED', 'UNKNOWN'):
        try:
            transitions(state, bad)
            raise AssertionError('illegal transition accepted')
        except InputError:
            pass
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        (folder / 'state.json').write_text(json.dumps(
            {'phase': 'RUNNING', 'task': 'FINAL_VISUAL', 'binding': {'k': 'v'}, 'artifacts': {}}), encoding='utf-8')
        try:
            load_resume(folder, folder / 'state.json', {'k': 'v'}, 'FINAL_VISUAL')
            raise AssertionError('RUNNING was reused')
        except TrainingFailure:
            pass
    return {'forward_only': True, 'running_never_reused': True}


def _synthetic_prepared(folder, records=1100, positives=864, official_rois=1445):
    names = [f'image_{index:05d}.jpg' for index in range(records)]
    rows = []
    for index, name in enumerate(names):
        label = 1 if index < positives else 0
        count = 2 if index < official_rois - positives else 1
        rois = [{'annotation_id': index * 2 + offset, 'official_bbox': [1.0, 1.0, 2.0, 2.0],
                 'intersection_bbox': [1.0, 1.0, 2.0, 2.0], 'crop': [0, 0, 4, 4]}
                for offset in range(count if label else 0)]
        rows.append({'file_name': name, 'label': label, 'fold': index % 5, 'source_family': 's',
                     'width': 64, 'height': 64, 'sha256': '0' * 64,
                     'views': [[0, 0, 64, 64]] * 21, 'rois': rois})
    tasks = [{'task': 'FINAL_VISUAL', 'excluded_folds': [], 'train_members': names, 'n_train': records,
              'n_train_rois': sum(len(row['rois']) for row in rows), 'updates': 2760}]
    for seed in common.CONTRACT['yn_seeds']:
        tasks.append({'task': f'FINAL_YN_seed{seed}', 'excluded_folds': [], 'train_members': sorted(names),
                      'n_train': records, 'seed': seed, 'epochs': 50})
    manifest = {'schema_version': 1, 'scope': common.SCOPE + '_prepared', 'records': rows, 'tasks': tasks,
                'dependencies': {}, 'logical_dependencies': {}, 'views_total': records * 21,
                'official_rois': sum(len(row['rois']) for row in rows), 'official_box_clipping': [],
                'yn_labels': {}, 'qualification': {}, 'formal_training_started': False}
    path = Path(folder) / 'data_manifest.json'
    path.write_text(json.dumps(manifest, ensure_ascii=False), encoding='utf-8')
    return path, manifest


def prepared_contract():
    with tempfile.TemporaryDirectory() as folder:
        good = Path(folder) / 'good'
        good.mkdir()
        path, manifest = _synthetic_prepared(good)
        validate_production_prepared(good)
        missing = Path(folder) / 'missing'
        missing.mkdir()
        broken = json.loads(path.read_text(encoding='utf-8'))
        broken['records'] = broken['records'][:-1]
        (missing / 'data_manifest.json').write_text(json.dumps(broken), encoding='utf-8')
        try:
            validate_production_prepared(missing)
            raise AssertionError('missing record accepted')
        except InputError:
            pass
        excluded = Path(folder) / 'excluded'
        excluded.mkdir()
        broken = json.loads(path.read_text(encoding='utf-8'))
        broken['tasks'][0]['excluded_folds'] = [0]
        (excluded / 'data_manifest.json').write_text(json.dumps(broken), encoding='utf-8')
        try:
            validate_production_prepared(excluded)
            raise AssertionError('excluded fold accepted')
        except InputError:
            pass
    return {'valid_accepted': True, 'coverage_and_all_membership_enforced': True}


def isolation_scan():
    here = Path(__file__).parent
    offenders = {}
    for path in sorted(here.glob('*.py')):
        if path.name in ('common.py', 'checks.py'):
            continue  # the guard and this scanner own the forbidden literals themselves
        text = path.read_text(encoding='utf-8')
        if 'lockbox' in text:
            offenders.setdefault('lockbox', []).append(path.name)
        if 'run_fit' + '_final' in text or 'metric_advancement_20261002.export' in text or 'from .export' in text:
            offenders.setdefault('old_export_interface', []).append(path.name)
        if 'metric_advancement_20261002.acceptance' in text or 'metric_advancement_20261002.selection' in text:
            offenders.setdefault('old_verdict_interface', []).append(path.name)
    assert not offenders, offenders
    assert (here / 'common.py').read_text(encoding='utf-8').count('lockbox') == 1
    for forbidden in ('F:/AI/fire_project/blind', 'lockbox', 'private/keys', '.git/config'):
        try:
            common.guarded(forbidden)
            raise AssertionError('protected path accepted: ' + forbidden)
        except common.DeliveryError:
            pass
    return {'no_old_export_or_verdict_import': True, 'protected_paths_refused': 4}


def bindings_portable():
    sources = common.sources()
    assert sources and all(len(value) == 64 for value in sources.values())
    digest = object_sha(common.source_binding())
    assert len(digest) == 64
    environment = {'scope': 'local', 'note': 'environment shape only; execution scope enforces the GPU lock'}
    return {'sources': len(sources), 'binding_sha256': digest, 'environment_scope': environment['scope']}


CHECKS = (
    ('threshold_semantics', threshold_semantics),
    ('strict_json', strict_json),
    ('submission_contract', submission_contract),
    ('exit_codes', exit_codes),
    ('state_machine', state_machine),
    ('prepared_contract', prepared_contract),
    ('isolation_scan', isolation_scan),
    ('bindings_portable', bindings_portable),
)


def run_all():
    return [_check(name, function) for name, function in CHECKS]
