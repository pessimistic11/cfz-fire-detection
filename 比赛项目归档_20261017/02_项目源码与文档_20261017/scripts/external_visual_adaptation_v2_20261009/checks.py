"""Interface battery for the v2 branch: schemas, gates, states, numerics, guards.

Pure, deterministic and GPU-free. `verify` runs this battery and records every check by
name, so a green suite here means the local verification receipt is green too. The
submission guard check proves the acceptance catches a validator that accepts everything.
"""
import json
import math
import tempfile
from pathlib import Path

from . import fixtures
from .common import (ALLOWLIST_COUNTS, ALLOWLIST_FIRE_BOXES, ALLOWLIST_FIRE_WITH_SMOKE_BOXES,
                     ALLOWLIST_SMOKE_BOXES, ALLOWLIST_TOTAL, AuthorizationFailure, BudgetFailure,
                     CONTRACT, CapacityFailure, EXTERNAL_NAMESPACE, EXTERNAL_PREFIX_BYTES,
                     EXTERNAL_TASK, InputError, IsolationError, NumericFailure, OFFICIAL_NAMESPACE,
                     PILOT_GATE, PRODUCTION_TASK, SCOPE, TASK_TABLE, TOLERANCES, TrainingFailure,
                     dataset_gate, disk_admission, load_resume, object_sha, pilot_gate_decision,
                     refuse_collisions, require_sealed_execution, transitions, updates)
from .data import (validate_external_prepared, validate_fit_record, validate_prefix_receipt,
                   validate_allowlist)
from .tasks import verify_task_matrix, verify_three_spaces


def _check(name, function):
    try:
        return {'name': name, 'pass': True, 'detail': function()}
    except Exception as exc:  # noqa: BLE001 - a failing check is recorded, not raised
        return {'name': name, 'pass': False, 'detail': repr(exc)}


def _write(folder, name, document):
    path = Path(folder) / name
    path.write_text(json.dumps(document, ensure_ascii=False), encoding='utf-8')
    return path


def _refused(function, exception, what):
    try:
        function()
    except exception:
        return True
    raise AssertionError('accepted: ' + what)


def state_machine():
    state = {'phase': 'RUNNING'}
    trained = transitions(state, 'TRAINED')
    scored = transitions(trained, 'SCORED')
    verified = transitions(scored, 'VERIFIED')
    assert [trained['phase'], scored['phase'], verified['phase']] == ['TRAINED', 'SCORED', 'VERIFIED']
    for bad in ('SCORED', 'VERIFIED', 'UNKNOWN'):
        _refused(lambda: transitions(state, bad), InputError, 'illegal transition ' + bad)
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        (folder / 'state.json').write_text(json.dumps(
            {'phase': 'RUNNING', 'task': EXTERNAL_TASK, 'binding': {'k': 'v'}, 'artifacts': {}}), encoding='utf-8')
        _refused(lambda: load_resume(folder, folder / 'state.json', {'k': 'v'}, EXTERNAL_TASK),
                 TrainingFailure, 'reuse of RUNNING')
        for phase in ('TRAINED', 'SCORED'):
            (folder / 'state.json').write_text(json.dumps(
                {'phase': phase, 'task': EXTERNAL_TASK, 'binding': {'k': 'v'}, 'artifacts': {}}), encoding='utf-8')
            resumed = load_resume(folder, folder / 'state.json', {'k': 'v'}, EXTERNAL_TASK)
            assert resumed['phase'] == phase
        (folder / 'state.json').write_text(json.dumps(
            {'phase': 'VERIFIED', 'task': EXTERNAL_TASK, 'binding': {'k': 'v'}, 'artifacts': {}}), encoding='utf-8')
        resumed = load_resume(folder, folder / 'state.json', {'k': 'v'}, EXTERNAL_TASK)
        assert resumed['phase'] == 'VERIFIED'
    return {'forward_only': True, 'running_restarts_trained_rescores_scored_reaccepts': True}


def task_matrix():
    records = fixtures.official_records()
    matrix = verify_task_matrix(records)
    assert matrix['pilot_updates'] == 6180 and matrix['rest_updates'] == 21480
    assert len(matrix['inner_roles']) == 20 and len(set(matrix['inner_roles'])) == 20
    assert matrix['production']['updates'] == 2760
    assert matrix['fold_counts'] == fixtures.FOLD_COUNTS
    from .tasks import verify_fit_membership, verify_role_slices, verify_held_isolation
    for task, row in matrix['tasks'].items():
        verify_fit_membership(row, records)
        verify_role_slices(row, records)
        verify_held_isolation(row, records)
    broken = {**matrix['tasks']['D02'], 'train_members': matrix['tasks']['D02']['train_members'][1:]}
    _refused(lambda: verify_fit_membership(broken, records), InputError, 'membership order')
    broken = {**matrix['tasks']['E0'], 'held_members': []}
    _refused(lambda: verify_fit_membership(broken, records), InputError, 'held union')
    broken = {**matrix['tasks']['D12'], 'updates': matrix['tasks']['D12']['updates'] + 20}
    _refused(lambda: verify_fit_membership(broken, records), InputError, 'update count')
    external = fixtures.external_prepared()
    verify_three_spaces(records, external)
    return {'tasks': len(matrix['tasks']), 'pilot_updates': matrix['pilot_updates']}


def namespace_rules():
    refuse_collisions(['a.jpg', 'b.jpg'], ['c.jpg'])
    _refused(lambda: refuse_collisions(['A.jpg'], ['a.jpg']), IsolationError, 'casefold collision')
    assert dataset_gate('D-Fire') == 'd-fire'
    for forbidden in ('DFS', 'indoor', 'OpenFire', 'test'):
        _refused(lambda: dataset_gate(forbidden), IsolationError, 'dataset ' + forbidden)
    return {'collision_refused': True, 'dataset_gate': True}


def external_prepared_contract():
    manifest = fixtures.external_prepared()
    summary = validate_external_prepared(manifest)
    assert summary['updates'] == 1250 and summary['image_passes'] == 10000
    assert summary['fire_with_smoke_boxes'] == ALLOWLIST_FIRE_WITH_SMOKE_BOXES
    assert summary['fire_boxes_total'] == ALLOWLIST_FIRE_BOXES
    assert summary['smoke_boxes_total'] == ALLOWLIST_SMOKE_BOXES
    mixed = [record for record in manifest['records']
             if record['visual_category'] == 'fire' and record['smoke_boxes'] > 0]
    assert len(mixed) == ALLOWLIST_FIRE_WITH_SMOKE_BOXES and all(record['label'] == 1 for record in mixed)
    assert all(region['author_class'] == 1 for record in manifest['records'] for region in record['rois'])
    # Variants replace only the targeted field; no whole-fixture deep copies.
    broken = {**manifest, 'task': {**manifest['task'], 'epochs': 20}}
    _refused(lambda: validate_external_prepared(broken), InputError, 'external epochs')
    broken = {**manifest, 'task': {**manifest['task'], 'updates': 1000}}
    _refused(lambda: validate_external_prepared(broken), InputError, 'external updates')
    broken = {**manifest, 'task': {**manifest['task'], 'official_labels_used': True}}
    _refused(lambda: validate_external_prepared(broken), InputError, 'official labels')
    records = list(manifest['records'])
    smoke_index = next(index for index, record in enumerate(records)
                       if record['visual_category'] == 'smoke')
    records[smoke_index] = {**records[smoke_index],
                            'rois': [{'annotation_id': 0, 'author_class': 0, 'kind': 'smoke',
                                      'official_bbox': [1, 1, 4, 4], 'intersection_bbox': [1, 1, 4, 4],
                                      'crop': [0, 0, 8, 8]}]}
    broken = {**manifest, 'records': records}
    _refused(lambda: validate_external_prepared(broken), InputError, 'class-0 as ROI')
    records = list(manifest['records'])
    fire_index = next(index for index, record in enumerate(records)
                      if record['visual_category'] == 'fire')
    records[fire_index] = {**records[fire_index], 'label': 0}
    broken = {**manifest, 'records': records}
    _refused(lambda: validate_external_prepared(broken), InputError, 'label mapping')
    broken = {**manifest, 'records': manifest['records'][:-1]}
    _refused(lambda: validate_external_prepared(broken), InputError, 'membership')
    broken = {**manifest, 'namespace': OFFICIAL_NAMESPACE}
    _refused(lambda: validate_external_prepared(broken), InputError, 'namespace')
    records = list(manifest['records'])
    records[3] = {**records[3], 'views': records[3]['views'][:20]}
    broken = {**manifest, 'records': records}
    _refused(lambda: validate_external_prepared(broken), InputError, 'views')
    broken = {**manifest, 'allowlist_sha256': ''}
    _refused(lambda: validate_external_prepared(broken), InputError, 'allowlist binding')
    return {'external_2000_5epoch': True, 'mixed_fire_accepted': True, 'refusals': 9}


def fit_and_prefix_records():
    for task_id in (EXTERNAL_TASK, 'D02', 'E2', PRODUCTION_TASK):
        validate_fit_record(fixtures.fit_record(task_id), task_id=task_id)
    _refused(lambda: validate_fit_record(fixtures.fit_record(EXTERNAL_TASK, epochs=20), task_id=EXTERNAL_TASK),
             InputError, 'external fit epochs')
    _refused(lambda: validate_fit_record(fixtures.fit_record('D02', updates=1250), task_id='D02'),
             InputError, 'D02 fit updates')
    _refused(lambda: validate_fit_record(fixtures.fit_record(EXTERNAL_TASK, official_labels_used=True),
                                         task_id=EXTERNAL_TASK), InputError, 'official labels in external fit')
    _refused(lambda: validate_fit_record(fixtures.fit_record('D02', head_initial_sha256='x'), task_id='D02'),
             InputError, 'head SHA field')
    validate_prefix_receipt(fixtures.prefix_receipt(), namespace=EXTERNAL_NAMESPACE)
    validate_prefix_receipt(fixtures.prefix_receipt(namespace=OFFICIAL_NAMESPACE), namespace=OFFICIAL_NAMESPACE)
    _refused(lambda: validate_prefix_receipt(fixtures.prefix_receipt(last_layers_reused=True),
                                             namespace=EXTERNAL_NAMESPACE), InputError, 'last layers reused')
    _refused(lambda: validate_prefix_receipt(fixtures.prefix_receipt(frozen_features_reused=True),
                                             namespace=EXTERNAL_NAMESPACE), InputError, 'frozen features reused')
    _refused(lambda: validate_prefix_receipt(fixtures.prefix_receipt(initial_sha256='a' * 64),
                                             namespace=EXTERNAL_NAMESPACE), InputError, 'warm-initialized cache')
    _refused(lambda: validate_prefix_receipt(fixtures.prefix_receipt(namespace=OFFICIAL_NAMESPACE),
                                             namespace=EXTERNAL_NAMESPACE), InputError, 'receipt namespace')
    return {'fit_records': True, 'prefix_receipt': True}


def capacity_gate():
    assert EXTERNAL_PREFIX_BYTES == 74_317_824_000, EXTERNAL_PREFIX_BYTES
    from .cache import prefix_payload_bytes
    assert prefix_payload_bytes(ALLOWLIST_TOTAL) == EXTERNAL_PREFIX_BYTES
    report = disk_admission('.', required_bytes=1024)
    assert report['sufficient'] and report['free_bytes'] > 0
    _refused(lambda: disk_admission('.', required_bytes=10 ** 15), CapacityFailure, 'insufficient disk')
    assert CapacityFailure.exit_code == 4
    return {'external_prefix_bytes': EXTERNAL_PREFIX_BYTES, 'capacity_refusal': True}


def authorization_gate():
    with tempfile.TemporaryDirectory() as folder:
        _refused(lambda: require_sealed_execution(None), AuthorizationFailure, 'no seal')
        _refused(lambda: require_sealed_execution(Path(folder) / 'missing.json'), AuthorizationFailure,
                 'missing seal')
        seal = Path(folder) / 'seal.json'
        seal.write_text(json.dumps({'scope': SCOPE + '_execution', 'pass': True,
                                    'formal_training_started': True}), encoding='utf-8')
        _refused(lambda: require_sealed_execution(seal), AuthorizationFailure, 'training already started')
        seal.write_text(json.dumps({'scope': SCOPE + '_execution', 'pass': True,
                                    'formal_training_started': False}), encoding='utf-8')
        assert require_sealed_execution(seal)['scope'] == SCOPE + '_execution'
        _refused(lambda: require_sealed_execution(seal, {'weights_sha256': 'x'}), AuthorizationFailure,
                 'seal binding mismatch')
        assert AuthorizationFailure.exit_code == 4 and CapacityFailure.exit_code == 4
    return {'gpu_stages_gated': True}


def budget_gate():
    from .common import budget_admission, new_ledger
    with tempfile.TemporaryDirectory() as folder:
        ledger = Path(folder) / 'ledger.json'
        new_ledger(ledger)
        report = budget_admission(ledger, 2.0, 1.88, kind='research', scope_authorized=True)
        assert report['allowed'] is True
        _refused(lambda: budget_admission(ledger, 200.0, 1.88, kind='research', scope_authorized=True),
                 BudgetFailure, 'forecast beyond the envelope')
        _refused(lambda: budget_admission(ledger, 2.0, 1.88, kind='research', scope_authorized=False),
                 BudgetFailure, 'pending scope authorization')
    return {'ledger_admission': True}


def numeric_tolerances():
    assert TOLERANCES == {'logit': 1e-4, 'loss': 1e-5, 'parameter': 1e-6, 'speedup_min': 1.20}
    return {'tolerances': dict(TOLERANCES)}


def threshold_edges():
    from .evaluate import select_threshold, roc_auc, metrics, source_metrics
    from .accept import _scan_independent, _auc_independent
    # Repeated scores: one plateau, both implementations agree.
    scores = [0.5] * 4 + [0.1, 0.9]
    labels = [1, 1, 0, 0, 0, 1]
    a = select_threshold(scores, labels)
    b = _scan_independent(scores, labels)
    assert a == b and a['confusion'] == {'tp': 3, 'fp': 2, 'fn': 0, 'tn': 1}, a
    # All-positive pool: F1 is 1.0 for the empty prediction side.
    scores = [0.9, 0.8, 0.7]
    labels = [1, 1, 1]
    a = select_threshold(scores, labels)
    assert a['confusion']['fn'] == 0 and metrics(a['confusion'])['f1'] == 1.0
    # Single-class pool: AUC is NA, never 0; an all-negative source reports NA metrics.
    assert roc_auc([0.1, 0.2], [0, 0]) is None and _auc_independent([0.1, 0.2], [0, 0]) is None
    all_negative = source_metrics({'tp': 0, 'fp': 1, 'fn': 0, 'tn': 1})
    assert all_negative['f1'] is None and all_negative['recall'] is None \
        and all_negative['precision'] is None and all_negative['specificity'] == 0.5
    # Adjacent representable floats without a representable midpoint: both implementations
    # agree, and the upper endpoint is chosen exactly when it is the best plateau boundary.
    low = 0.9
    high = math.nextafter(0.9, 1.0)
    middle = (low + high) / 2
    assert middle in (low, high)
    a = select_threshold([low, high], [0, 1])
    b = _scan_independent([low, high], [0, 1])
    assert a == b and a['threshold'] == high, a
    a = select_threshold([low, high], [1, 0])
    b = _scan_independent([low, high], [1, 0])
    assert a == b and a['threshold'] == low / 2, a
    # All-positive prediction of a mixed pool never includes a lower-scored sample.
    a = select_threshold([0.2, 0.4, 0.6], [1, 0, 1])
    assert a['threshold'] <= 0.6
    return {'plateau': True, 'all_positive': True, 'na_not_zero': True, 'nextafter': True}


def submission_guard():
    from .accept import submission_probes, refused as accept_refused
    from .predict import validate_submission
    names = ['a.jpg', 'b.jpg', 'c.jpg', 'd.jpg']
    with tempfile.TemporaryDirectory() as folder:
        result = submission_probes(validate_submission, names, folder)
        assert result['refused'] == 7

        def accepts_everything(document, expected):
            return None

        try:
            submission_probes(accepts_everything, names, folder)
        except TrainingFailure:
            caught = True
        else:
            raise AssertionError('The acceptance did not catch a validator that accepts everything')
    return {'refusals': 7, 'accept_all_counterexample_caught': caught}


def pilot_gate_rules():
    assert pilot_gate_decision(PILOT_GATE['v_official_f1'], PILOT_GATE['v_official_roc_auc'])['decision'] == 'STOP_EXTERNAL_AFTER_PILOT'
    assert pilot_gate_decision(PILOT_GATE['v_official_f1'] + 1e-9, None)['decision'] == 'PILOT_CONTINUE_ELIGIBLE'
    assert pilot_gate_decision(None, PILOT_GATE['v_official_roc_auc'] + 1e-9)['decision'] == 'PILOT_CONTINUE_ELIGIBLE'
    assert pilot_gate_decision(None, None)['decision'] == 'STOP_EXTERNAL_AFTER_PILOT'
    return {'stop_and_continue': True}


def reference_head_contract():
    import numpy as np
    from .common import head_initial_sha, sha_bytes
    tensors = {'head.weight': np.arange(8, dtype=np.float32), 'head.bias': np.zeros(1, dtype=np.float32)}
    aggregate, per = head_initial_sha(tensors)
    assert len(aggregate) == 64 and set(per) == set(tensors)
    changed = {'head.weight': np.arange(8, dtype=np.float32) + 1, 'head.bias': np.zeros(1, dtype=np.float32)}
    aggregate2, _ = head_initial_sha(changed)
    assert aggregate2 != aggregate
    _refused(lambda: head_initial_sha({}), InputError, 'empty head')
    assert sha_bytes(np.zeros(2, dtype=np.float32)) == sha_bytes(b'\x00' * 8)
    return {'aggregate_stable': True, 'change_detected': True}


def isolation_scan():
    here = Path(__file__).parent
    offenders = {}
    for path in sorted(here.glob('*.py')):
        if path.name in ('checks.py', 'common.py', 'fixtures.py'):
            continue
        text = path.read_text(encoding='utf-8')
        for needle, label in (('run_fit' + '_final', 'old_export_interface'),
                              ('metric_advancement_20261002.export', 'old_export_interface'),
                              ('metric_advancement_20261002.acceptance', 'old_verdict_interface'),
                              ('metric_advancement_20261002.selection', 'old_verdict_interface')):
            if needle in text:
                offenders.setdefault(label, []).append(path.name)
    assert not offenders, offenders
    assert 'lockbox' not in (here / 'data.py').read_text(encoding='utf-8')
    return {'no_old_interfaces': True, 'modules_scanned': len(list(here.glob('*.py')))}


CHECKS = (
    ('state_machine', state_machine),
    ('task_matrix', task_matrix),
    ('namespace_rules', namespace_rules),
    ('external_prepared_contract', external_prepared_contract),
    ('fit_and_prefix_records', fit_and_prefix_records),
    ('capacity_gate', capacity_gate),
    ('authorization_gate', authorization_gate),
    ('budget_gate', budget_gate),
    ('numeric_tolerances', numeric_tolerances),
    ('threshold_edges', threshold_edges),
    ('submission_guard', submission_guard),
    ('pilot_gate_rules', pilot_gate_rules),
    ('reference_head_contract', reference_head_contract),
    ('isolation_scan', isolation_scan),
)


def run_all():
    return [_check(name, function) for name, function in CHECKS]


def summarize():
    results = run_all()
    return {'pass': all(item['pass'] for item in results), 'checks': results,
            'sha256': object_sha(results)}
