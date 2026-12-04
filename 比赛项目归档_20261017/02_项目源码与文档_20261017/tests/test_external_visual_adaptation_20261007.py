"""External-branch contract tests: schemas, namespaces, capacity/authorization gates, numerics.

The Stage C allowlist review and the paid GPU stages are out of scope here; these tests exercise
the engineering contract that will consume them (plan §7). The official-prepared input is the
real A-stage preparation when it exists, so the external schema is checked against the actual
production manifest rather than a copy.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.external_visual_adaptation_20261007 import (adapter, checks, common, fixtures, numerics,
                                                         schema)
from scripts.external_visual_adaptation_20261007.__main__ import main as cli_main
from scripts.f1_candidate_delivery_20261007.common import CACHE_POLICY

ROOT = Path(__file__).resolve().parents[1]
DELIVERY_ATTEMPT = Path('F:/AI/fire_project/runs/f1_candidate_delivery_20261007/attempt1')
REAL_OFFICIAL_PREPARED = DELIVERY_ATTEMPT / 'prepared'
MINI_SHAPES = {'prefix': (2, 4, 4), 'select_features': (2, 4), 'single_features': (2, 4), 'roi_features': (-1, 4)}


def _write(folder, name, document):
    path = Path(folder) / name
    path.write_text(json.dumps(document, ensure_ascii=False), encoding='utf-8')
    return path


def test_interface_battery_all_pass():
    results = checks.run_all()
    assert results and all(item['pass'] for item in results), results


def test_allowlist_publishes_only_clean_rows(tmp_path):
    path = _write(tmp_path, 'allowlist.json', fixtures.allowlist_document())
    summary = schema.validate_allowlist(path, official_names=fixtures.official_names())
    assert summary['counts'] == common.ALLOWLIST_COUNTS and summary['rows'] == common.ALLOWLIST_TOTAL
    for mutate, message in (
            (lambda doc: doc['rows'][0].update({'training_allowed': 0}), 'training_allowed'),
            (lambda doc: doc['rows'][1].update({'uncertainty': 'exif unresolved'}), 'quarantined'),
            (lambda doc: doc['rows'][2].update({'evidence': ''}), 'evidence'),
            (lambda doc: doc['rows'][3].update({'image_sha256': 'short'}), 'hash'),
            (lambda doc: doc.update({'immutable': False}), 'immutability')):
        document = fixtures.allowlist_document()
        mutate(document)
        with pytest.raises(common.InputError, match=message):
            schema.validate_allowlist(_write(tmp_path, 'broken.json', document))


def test_external_prepared_refuses_smoke_roi_and_relaxed_recipes():
    manifest = fixtures.external_prepared_manifest()
    assert schema.validate_external_prepared(manifest)['updates'] == 1250
    for mutate, message in (
            (lambda doc: doc['records'][4]['rois'].append({'annotation_id': 999, 'author_class': 0,
                                                            'kind': 'smoke', 'official_bbox': [1, 1, 4, 4],
                                                            'intersection_bbox': [1, 1, 4, 4], 'crop': [0, 0, 8, 8]}),
             'fire ROI'),
            (lambda doc: doc['task'].update({'epochs': 10}), 'task contract'),
            (lambda doc: doc['task'].update({'temporary_head': False}), 'deduplicated external data'),
            (lambda doc: doc.update({'namespace': common.OFFICIAL_NAMESPACE}), 'namespace')):
        document = json.loads(json.dumps(manifest))
        mutate(document)
        with pytest.raises(common.InputError, match=message):
            schema.validate_external_prepared(document)


def test_official_prepared_uses_the_delivery_contract():
    if not (REAL_OFFICIAL_PREPARED / 'data_manifest.json').is_file():
        pytest.skip('A-stage prepared manifest not present')
    summary = schema.validate_official_prepared(REAL_OFFICIAL_PREPARED)
    assert summary['members'] == 1100 and len(summary['tasks']) == 4
    assert summary['official_rois'] == 1445
    names = [record['file_name'] for record
             in json.loads((REAL_OFFICIAL_PREPARED / 'data_manifest.json').read_text(encoding='utf-8'))['records']]
    common.refuse_collisions(fixtures.allowlist_document()['rows'][0]['member_id'] and ['dfire_x.jpg'], names)


def test_capacity_and_authorization_gates(tmp_path):
    assert common.EXTERNAL_PREFIX_BYTES == 74_317_824_000
    report = common.disk_admission('F:/AI/fire_project')
    assert report['sufficient'] and report['free_bytes'] > common.MIN_NEW_FREE_BYTES
    with pytest.raises(common.CapacityFailure):
        common.disk_admission('.', required_bytes=10 ** 15)
    with pytest.raises(common.AuthorizationFailure):
        common.require_sealed_execution(None)
    assert common.AuthorizationFailure.exit_code == 4 and common.SchemaFailure.exit_code == 2


def _mini_cache(tmp_path, records):
    cache = tmp_path / 'cache'
    cache.mkdir()
    items = []
    for record in records:
        files = {}
        for kind, shape in MINI_SHAPES.items():
            value = np.zeros((len(record['rois']), shape[1]) if kind == 'roi_features' else shape, dtype=np.float32)
            name = f"{record['file_name']}.{kind}.npy"
            np.save(cache / name, value, allow_pickle=False)
            files[kind] = {'path': name, 'sha256': common.sha(cache / name), 'shape': list(value.shape),
                           'dtype': 'float32', 'bytes': (cache / name).stat().st_size}
        items.append({'file_name': record['file_name'], 'image_sha256': record['sha256'],
                      'roi_ids': [row['annotation_id'] for row in record['rois']], 'files': files})
    weights = tmp_path / 'weights'
    weights.mkdir()
    (weights / 'model.safetensors').write_bytes(b'weights')
    (weights / 'config.json').write_text('{}', encoding='utf-8')
    prepared = tmp_path / 'prepared'
    prepared.mkdir()
    (prepared / 'data_manifest.json').write_text('{"records": []}', encoding='utf-8')
    manifest = {'version': 'rev2_20261007', 'policy': CACHE_POLICY,
                'prepared_sha256': common.sha(prepared / 'data_manifest.json'),
                'weights_sha256': common.sha(weights / 'model.safetensors'),
                'config_sha256': common.sha(weights / 'config.json'), 'initial_sha256': None,
                'prefix_parameter_sha256': 'a' * 64, 'items': items,
                'roi_access_policy': 'ROI features are retrieved only for positive training members'}
    (cache / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    return cache, weights, prepared


def _record(name, rois=0):
    return {'file_name': name, 'sha256': 'b' * 64, 'label': 1 if rois else 0,
            'rois': [{'annotation_id': 100 + index} for index in range(rois)]}


def test_prefix_reuse_receipt_is_namespaced_and_read_only(tmp_path):
    records = [_record('dfire_00000.jpg', 1), _record('dfire_00001.jpg', 0)]
    cache, weights, prepared = _mini_cache(tmp_path, records)
    reader, receipt = adapter.open_prefix(cache, prepared, weights, records,
                                          namespace=common.EXTERNAL_NAMESPACE, shapes=MINI_SHAPES,
                                          allowlist_members=[record['file_name'] for record in records])
    assert receipt['scope'] == common.SCOPE + '_prefix_reuse' and receipt['pass'] is True
    assert receipt['last_layers_reused'] is False and receipt['roi_features_reused'] is False
    assert receipt['original_rgb_gradients'] is True and receipt['tensor_files_verified'] == 8
    assert receipt['delivery_receipt']['items'] == 2
    assert reader.array(records[0], 'roi_features').shape == (1, 4)
    with pytest.raises(common.IsolationError, match='outside the allowlist'):
        adapter.open_prefix(cache, prepared, weights, records, namespace=common.EXTERNAL_NAMESPACE,
                            shapes=MINI_SHAPES, allowlist_members=['dfire_00000.jpg'])
    with pytest.raises(common.IsolationError, match='collision'):
        adapter.open_prefix(cache, prepared, weights, records, namespace=common.EXTERNAL_NAMESPACE,
                            shapes=MINI_SHAPES, official_names=['dfire_00000.jpg'])
    with pytest.raises(common.InputError, match='namespace'):
        adapter.open_prefix(cache, prepared, weights, records, namespace='unknown', shapes=MINI_SHAPES)
    assert adapter.prefix_payload_bytes(2000) == common.EXTERNAL_PREFIX_BYTES


def test_numeric_harness_stops_on_the_first_violation():
    rows = [{'kind': 'view_logits_21', 'name': 'a', 'reference': [0.0] * 21, 'candidate': [0.0] * 21},
            {'kind': 'group_loss', 'name': 'b', 'reference': 0.5, 'candidate': 0.5}]
    report = numerics.run_case_table(rows)
    assert report['pass'] and report['max_difference'] == 0.0
    rows[1]['candidate'] = 0.5 + 1e-3
    with pytest.raises(common.NumericFailure, match='group_loss'):
        numerics.run_case_table(rows)
    with pytest.raises(common.NumericFailure, match='Argmax'):
        numerics.compare_argmax(3, 4, what='view')
    with pytest.raises(common.NumericFailure, match='speedup'):
        numerics.speedup_report(10.0, 9.5)
    assert numerics.speedup_report(1.63, 1.0)['speedup'] == 1.63


def test_cli_local_stages_and_paid_gates(tmp_path):
    allowlist = _write(tmp_path, 'allowlist.json', fixtures.allowlist_document())
    external = _write(tmp_path, 'external_prepared.json', fixtures.external_prepared_manifest())
    if not (REAL_OFFICIAL_PREPARED / 'data_manifest.json').is_file():
        pytest.skip('A-stage prepared manifest not present')
    assert cli_main(['allowlist', '--allowlist', str(allowlist)]) == common.EXIT_OK
    broken = _write(tmp_path, 'broken_allowlist.json',
                    fixtures.allowlist_document(dataset='openfire'))
    assert cli_main(['allowlist', '--allowlist', str(broken)]) == common.EXIT_INPUT
    out = tmp_path / 'prepare'
    assert cli_main(['prepare', '--allowlist', str(allowlist), '--external-prepared', str(external),
                     '--official-prepared', str(REAL_OFFICIAL_PREPARED), '--out', str(out),
                     '--disk-path', 'F:/AI/fire_project']) == common.EXIT_OK
    receipt = json.loads((out / 'external_prepare_receipt_20261007.json').read_text(encoding='utf-8'))
    assert receipt['namespaces'] == {common.OFFICIAL_NAMESPACE: 1100, common.EXTERNAL_NAMESPACE: 2000}
    assert receipt['formal_training_started'] is False and receipt['collisions_checked'] is True
    assert cli_main(['prepare', '--allowlist', str(allowlist), '--external-prepared', str(external),
                     '--official-prepared', str(REAL_OFFICIAL_PREPARED), '--out', str(out),
                     '--disk-path', 'F:/AI/fire_project']) == common.EXIT_INPUT
    verification = tmp_path / 'verify.json'
    assert cli_main(['verify', '--allowlist', str(allowlist), '--external-prepared', str(external),
                     '--official-prepared', str(REAL_OFFICIAL_PREPARED), '--out', str(verification)]) == common.EXIT_OK
    assert cli_main(['seal', '--verification', str(verification), '--out', str(tmp_path / 'seal.json')]) \
        == common.EXIT_BUDGET
    assert cli_main(['pretrain', '--seal', str(tmp_path / 'missing.json')]) == common.EXIT_BUDGET
    seal = tmp_path / 'seal.json'
    seal.write_text(json.dumps({'scope': common.SCOPE + '_execution', 'pass': True,
                                'formal_training_started': False}), encoding='utf-8')
    assert cli_main(['pretrain', '--seal', str(seal)]) == common.EXIT_BUDGET
    assert cli_main(['plan']) == common.EXIT_OK


def test_plan_reports_the_remaining_paid_stages(capsys):
    assert cli_main(['plan']) == common.EXIT_OK
    report = json.loads(capsys.readouterr().out)
    assert report['paid_stages'] == list(__import__('scripts.external_visual_adaptation_20261007'
                                                    '.__main__', fromlist=['GPU_STAGES']).GPU_STAGES)
    assert report['gates']['min_new_free_bytes'] == 90 * 1000 ** 3
    assert report['formal_training_started'] is False
