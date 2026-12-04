"""Interface battery for the external branch: schemas, gates, states, numerics, isolation.

Pure, deterministic and GPU-free. `verify` runs this battery and records each check by name,
so a green suite here means the external verification receipt is green too.
"""
import copy
import json
import tempfile
from pathlib import Path

from . import fixtures, numerics
from .common import (ALLOWLIST_COUNTS, ALLOWLIST_TOTAL, AuthorizationFailure, BudgetFailure, CONTRACT,
                     CapacityFailure, EXTERNAL_NAMESPACE, EXTERNAL_PREFIX_BYTES, EXTERNAL_TASK,
                     InputError, IsolationError, NumericFailure, OFFICIAL_NAMESPACE, OFFICIAL_TASK,
                     SCOPE, SchemaFailure, TOLERANCES, TrainingFailure, dataset_gate, disk_admission,
                     load_resume, object_sha, read, refuse_collisions, require_sealed_execution,
                     transitions)
from .schema import (validate_allowlist, validate_external_prepared, validate_fit_record,
                     validate_official_prepared, validate_prefix_receipt)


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
        for phase in ('RUNNING', 'SCORED'):
            (folder / 'state.json').write_text(json.dumps(
                {'phase': phase, 'task': EXTERNAL_TASK, 'binding': {'k': 'v'}, 'artifacts': {}}), encoding='utf-8')
            _refused(lambda: load_resume(folder, folder / 'state.json', {'k': 'v'}, EXTERNAL_TASK),
                     TrainingFailure, 'reuse of ' + phase)
        (folder / 'state.json').write_text(json.dumps(
            {'phase': 'VERIFIED', 'task': EXTERNAL_TASK, 'binding': {'k': 'v'}, 'artifacts': {}}), encoding='utf-8')
        resumed = load_resume(folder, folder / 'state.json', {'k': 'v'}, EXTERNAL_TASK)
        assert resumed['phase'] == 'VERIFIED'
    return {'forward_only': True, 'unfinished_scored_never_verified': True}


def namespace_rules():
    refuse_collisions(['a.jpg', 'b.jpg'], ['c.jpg'])
    _refused(lambda: refuse_collisions(['a.jpg'], ['a.jpg', 'b.jpg']), IsolationError, 'collision')
    assert dataset_gate('D-Fire') == 'd-fire'
    for forbidden in ('DFS', 'indoor', 'OpenFire', 'test'):
        _refused(lambda: dataset_gate(forbidden), IsolationError, 'dataset ' + forbidden)
    return {'collision_refused': True, 'dataset_gate': True}


def allowlist_contract():
    with tempfile.TemporaryDirectory() as folder:
        path = _write(folder, 'allowlist.json', fixtures.allowlist_document())
        summary = validate_allowlist(path, official_names=fixtures.official_names())
        assert summary['counts'] == ALLOWLIST_COUNTS and summary['rows'] == ALLOWLIST_TOTAL
        assert summary['components'] == ALLOWLIST_TOTAL
        document = fixtures.allowlist_document()
        document['rows'][3]['training_allowed'] = 0
        _refused(lambda: validate_allowlist(_write(folder, 'a.json', document)), InputError,
                 'training_allowed=0')
        document = fixtures.allowlist_document()
        document['rows'][7]['uncertainty'] = 'near-duplicate unresolved'
        _refused(lambda: validate_allowlist(_write(folder, 'b.json', document)), InputError, 'uncertainty')
        document = fixtures.allowlist_document()
        document['rows'][11]['reviewer'] = '  '
        _refused(lambda: validate_allowlist(_write(folder, 'b2.json', document)), InputError, 'reviewer')
        document = fixtures.allowlist_document()
        document['rows'][13]['evidence'] = ''
        _refused(lambda: validate_allowlist(_write(folder, 'b3.json', document)), InputError, 'evidence')
        document = fixtures.allowlist_document()
        document['rows'][9]['component_id'] = document['rows'][8]['component_id']
        _refused(lambda: validate_allowlist(_write(folder, 'c.json', document)), InputError, 'component dup')
        document = fixtures.allowlist_document()
        document['rows'][5]['visual_category'] = 'smoke'
        _refused(lambda: validate_allowlist(_write(folder, 'd.json', document)), InputError, 'category mismatch')
        document = fixtures.allowlist_document()
        document['rows'][2]['author_category'] = 0
        _refused(lambda: validate_allowlist(_write(folder, 'e.json', document)), InputError, 'author category')
        document = fixtures.allowlist_document()
        document['rows'][4]['smoke_boxes'] = 1
        _refused(lambda: validate_allowlist(_write(folder, 'f.json', document)), InputError, 'fire with smoke box')
        document = fixtures.allowlist_document()
        document['rows'][0]['namespace'] = OFFICIAL_NAMESPACE
        _refused(lambda: validate_allowlist(_write(folder, 'g.json', document)), InputError, 'namespace')
        document = fixtures.allowlist_document()
        document['dedup'] = {'closed': False, 'unresolved': [['x', 'y']]}
        _refused(lambda: validate_allowlist(_write(folder, 'h.json', document)), InputError, 'open dedup')
        document = fixtures.allowlist_document()
        document['quarantine'] = [{'component_id': document['rows'][0]['component_id']}]
        _refused(lambda: validate_allowlist(_write(folder, 'i.json', document)), InputError, 'quarantined row')
        document = fixtures.allowlist_document(rows=fixtures.allowlist_document()['rows'][:-1])
        _refused(lambda: validate_allowlist(_write(folder, 'j.json', document)), InputError, 'count total')
        document = fixtures.allowlist_document(dataset='openfire')
        _refused(lambda: validate_allowlist(_write(folder, 'k.json', document)), IsolationError, 'dataset')
        _refused(lambda: validate_allowlist(_write(folder, 'l.json', fixtures.allowlist_document()),
                                            official_names=fixtures.official_names(1) + ['dfire_00000.jpg']),
                 IsolationError, 'official collision')
    return {'valid_published': True, 'refusals': 14}


def external_prepared_contract():
    manifest = fixtures.external_prepared_manifest()
    summary = validate_external_prepared(manifest)
    assert summary['updates'] == CONTRACT['external_updates'] == 1250
    assert summary['image_passes'] == CONTRACT['external_image_passes'] == 10000
    broken = copy.deepcopy(manifest)
    broken['task']['epochs'] = 20
    _refused(lambda: validate_external_prepared(broken), InputError, 'external 20 epochs')
    broken = copy.deepcopy(manifest)
    broken['task']['updates'] = 1000
    _refused(lambda: validate_external_prepared(broken), InputError, 'external update count')
    broken = copy.deepcopy(manifest)
    broken['task']['official_labels_used'] = True
    _refused(lambda: validate_external_prepared(broken), InputError, 'official labels')
    broken = copy.deepcopy(manifest)
    broken['records'][0]['rois'][0]['author_class'] = 0
    _refused(lambda: validate_external_prepared(broken), InputError, 'smoke box as fire ROI')
    broken = copy.deepcopy(manifest)
    broken['records'][1]['label'] = 1
    _refused(lambda: validate_external_prepared(broken), InputError, 'label/category mapping')
    broken = copy.deepcopy(manifest)
    broken['records'] = broken['records'][:-1]
    _refused(lambda: validate_external_prepared(broken), InputError, 'external membership')
    broken = copy.deepcopy(manifest)
    broken['namespace'] = OFFICIAL_NAMESPACE
    _refused(lambda: validate_external_prepared(broken), InputError, 'external namespace')
    broken = copy.deepcopy(manifest)
    broken['records'][3]['views'] = broken['records'][3]['views'][:20]
    _refused(lambda: validate_external_prepared(broken), InputError, 'view contract')
    broken = copy.deepcopy(manifest)
    broken['allowlist_sha256'] = ''
    _refused(lambda: validate_external_prepared(broken), InputError, 'allowlist binding')
    return {'external_2000_5epoch': True, 'refusals': 9}


def official_schema_delegates_to_the_delivery_contract():
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        from scripts.f1_candidate_delivery_20261007 import checks as delivery_checks
        _, manifest = delivery_checks._synthetic_prepared(folder)
        assert validate_official_prepared(folder)['members'] == 1100
        relaxed = copy.deepcopy(manifest)
        relaxed['tasks'][0]['epochs'] = 5
        relaxed['tasks'][0]['excluded_folds'] = [0]
        path = _write(folder, 'relaxed.json', relaxed)
        _refused(lambda: validate_official_prepared(folder.parent / 'relaxed'), InputError, 'relaxed official')
        del path
        broken = copy.deepcopy(manifest)
        broken['records'] = broken['records'][:-1]
        (folder / 'data_manifest.json').write_text(json.dumps(broken), encoding='utf-8')
        _refused(lambda: validate_official_prepared(folder), InputError, 'official membership')
    return {'official_1100_20epoch_verbatim': True}


def fit_and_prefix_records():
    for task in (EXTERNAL_TASK, OFFICIAL_TASK):
        validate_fit_record(fixtures.fit_record(task), task_id=task)
    _refused(lambda: validate_fit_record(fixtures.fit_record(EXTERNAL_TASK, epochs=20), task_id=EXTERNAL_TASK),
             InputError, 'external fit epochs')
    _refused(lambda: validate_fit_record(fixtures.fit_record(OFFICIAL_TASK, updates=1250), task_id=OFFICIAL_TASK),
             InputError, 'official fit updates')
    _refused(lambda: validate_fit_record(fixtures.fit_record(EXTERNAL_TASK, official_labels_used=True),
                                         task_id=EXTERNAL_TASK), InputError, 'official labels in external fit')
    _refused(lambda: validate_fit_record(fixtures.fit_record(EXTERNAL_TASK, head_initial_sha256='x'),
                                         task_id=EXTERNAL_TASK), InputError, 'head SHA field')
    validate_prefix_receipt(fixtures.prefix_receipt(), namespace=EXTERNAL_NAMESPACE)
    _refused(lambda: validate_prefix_receipt(fixtures.prefix_receipt(last_layers_reused=True),
                                             namespace=EXTERNAL_NAMESPACE), InputError, 'last layers reused')
    _refused(lambda: validate_prefix_receipt(fixtures.prefix_receipt(frozen_features_reused=True),
                                             namespace=EXTERNAL_NAMESPACE), InputError, 'frozen features reused')
    _refused(lambda: validate_prefix_receipt(fixtures.prefix_receipt(initial_sha256='a' * 64),
                                             namespace=EXTERNAL_NAMESPACE), InputError, 'warm initialization')
    _refused(lambda: validate_prefix_receipt(fixtures.prefix_receipt(namespace=OFFICIAL_NAMESPACE),
                                             namespace=EXTERNAL_NAMESPACE), InputError, 'receipt namespace')
    return {'fit_records': True, 'prefix_receipt': True}


def capacity_gate():
    assert EXTERNAL_PREFIX_BYTES == 74_317_824_000, EXTERNAL_PREFIX_BYTES
    from .adapter import prefix_payload_bytes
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
        _refused(lambda: require_sealed_execution(seal), BudgetFailure, 'no confirmed range')
        assert AuthorizationFailure.exit_code == 4 and CapacityFailure.exit_code == 4
        assert issubclass(AuthorizationFailure, BudgetFailure) and issubclass(SchemaFailure, InputError)
    return {'gpu_stages_gated': True, 'exit_code': AuthorizationFailure.exit_code}


def numeric_tolerances():
    assert TOLERANCES == {'logit': 1e-4, 'loss': 1e-5, 'parameter': 1e-6, 'speedup_min': 1.20}
    report = numerics.run_case_table([
        {'kind': 'multi_image_positive', 'name': 'pos8', 'reference': [0.1] * 21, 'candidate': [0.1] * 21},
        {'kind': 'multi_image_negative', 'name': 'neg8', 'reference': [-0.2] * 21, 'candidate': [-0.2] * 21},
        {'kind': 'small_fire', 'name': 'tiny', 'reference': [0.3] * 21, 'candidate': [0.3] * 21},
        {'kind': 'random_read', 'name': 'random12', 'reference': [0.0] * 21, 'candidate': [0.0] * 21},
        {'kind': 'view_logits_21', 'name': 'logits', 'reference': [0.5] * 21, 'candidate': [0.5] * 21},
        {'kind': 'argmax_view', 'name': 'argmax', 'reference': 7, 'candidate': 7},
        {'kind': 'group_loss', 'name': 'loss', 'reference': 0.25, 'candidate': 0.25},
        {'kind': 'gradient', 'name': 'grad', 'reference': [1.0, 2.0], 'candidate': [1.0, 2.0]},
        {'kind': 'updated_parameter', 'name': 'param', 'reference': [0.5], 'candidate': [0.5]},
        {'kind': 'reload_score', 'name': 'reload', 'reference': 0.75, 'candidate': 0.75},
    ], reference_config={'batch': 8, 'precision': 'bfloat16', 'views': 21, 'image_size': 384},
        candidate_config={'batch': 8, 'precision': 'bfloat16', 'views': 21, 'image_size': 384})
    assert report['pass'] and report['max_difference'] == 0.0 and len(report['cases']) == 10
    _refused(lambda: numerics.compare_logits([0.0] * 21, [0.0] * 20, what='short'), NumericFailure, 'short vector')
    _refused(lambda: numerics.compare_logits([0.0] * 21, [0.01] * 21, what='drift'), NumericFailure, 'logit drift')
    _refused(lambda: numerics.compare_loss(0.0, 0.001), NumericFailure, 'loss drift')
    _refused(lambda: numerics.compare_parameters([0.0], [1e-3]), NumericFailure, 'parameter drift')
    _refused(lambda: numerics.compare_logits([0.0] * 21, [float('nan')] * 21, what='nan'), NumericFailure, 'NaN')
    _refused(lambda: numerics.refuse_reduction({'batch': 8, 'precision': 'bfloat16'},
                                               {'batch': 4, 'precision': 'bfloat16'}, what='x'),
             NumericFailure, 'silent batch reduction')
    _refused(lambda: numerics.refuse_reduction({'batch': 8, 'precision': 'bfloat16'},
                                               {'batch': 8, 'precision': 'float16'}, what='x'),
             NumericFailure, 'silent precision reduction')
    assert numerics.speedup_report(10.0, 7.0)['admitted'] is True
    _refused(lambda: numerics.speedup_report(10.0, 9.0), NumericFailure, 'speedup below floor')
    return {'cases': len(report['cases']), 'tolerances': dict(TOLERANCES)}


def isolation_scan():
    here = Path(__file__).parent
    offenders = {}
    for path in sorted(here.glob('*.py')):
        if path.name in ('checks.py', 'common.py', 'fixtures.py'):
            continue  # the guard, this scanner and the synthetic fixtures own those literals
        text = path.read_text(encoding='utf-8')
        for needle, label in (('run_fit' + '_final', 'old_export_interface'),
                              ('metric_advancement_20261002.export', 'old_export_interface'),
                              ('metric_advancement_20261002.acceptance', 'old_verdict_interface'),
                              ('metric_advancement_20261002.selection', 'old_verdict_interface')):
            if needle in text:
                offenders.setdefault(label, []).append(path.name)
    assert not offenders, offenders
    assert 'lockbox' not in (here / 'schema.py').read_text(encoding='utf-8')
    return {'no_old_interfaces': True, 'modules_scanned': len(list(here.glob('*.py')))}


CHECKS = (
    ('state_machine', state_machine),
    ('namespace_rules', namespace_rules),
    ('allowlist_contract', allowlist_contract),
    ('external_prepared_contract', external_prepared_contract),
    ('official_schema_delegates', official_schema_delegates_to_the_delivery_contract),
    ('fit_and_prefix_records', fit_and_prefix_records),
    ('capacity_gate', capacity_gate),
    ('authorization_gate', authorization_gate),
    ('numeric_tolerances', numeric_tolerances),
    ('isolation_scan', isolation_scan),
)


def run_all():
    return [_check(name, function) for name, function in CHECKS]


def summarize():
    results = run_all()
    return {'pass': all(item['pass'] for item in results), 'checks': results,
            'sha256': object_sha(results)}
