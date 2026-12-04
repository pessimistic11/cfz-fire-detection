"""Stage-A delivery contract tests: thresholds, exit codes, state machine, cache reuse, packs.

The interface battery (`checks.run_all`) is the same code `verify` runs, so a green suite
means the local verification receipt will be green too. The real calibration is exercised
here against the frozen review inputs in a pytest temp directory; the one production freeze
lives in the attempt directory created by the operator.
"""
import csv
import hashlib
import json
import math
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from scripts.f1_candidate_delivery_20261007 import (accept, cache_reuse, calibrate, checks, common,
                                                    detector, fits, predict, prepare, verify, visual)
from scripts.f1_candidate_delivery_20261007.__main__ import main as cli_main

ROOT = Path(__file__).resolve().parents[1]
REVIEW = common.REVIEW_ATTEMPT2
REAL_YOLO = Path('F:/AI/fire_project/models/yolo_assets_v830_20261002/yolo11n.pt')
REAL_VISION = Path('F:/AI/fire_project/dist/local_visual_adaptation_20261007/vision_weights')
FOLDS_CSV = ROOT / 'data/n3_20260820/official1100_grouped_folds.csv'
PRODUCTION_THRESHOLDS = {'F_official': 0.15372359783699113, 'V_official': 0.014730332884937525}
PRODUCTION_CONFUSION = {'F_official': {'tp': 815, 'fp': 66, 'fn': 49, 'tn': 170},
                        'V_official': {'tp': 818, 'fp': 85, 'fn': 46, 'tn': 151}}


def _real_review_available():
    return common.PREDICTIONS_CSV.is_file() and common.ROLE_SCORES.is_file() \
        and (REVIEW / 'statistics_receipt_20261007.json').is_file()


# --- interface battery and frozen rule -------------------------------------------------

def test_interface_battery_all_pass():
    results = checks.run_all()
    assert results and all(item['pass'] for item in results), results


def test_delivery_modules_have_no_undefined_names():
    """Static guard for the CLI-path defect class: a name used in a lazy-import module.

    The production fit once died with `NameError: torch` inside `visual.update`, a branch
    no local test executed; F821 is exactly that class, so keep it at zero.
    """
    probe = subprocess.run(
        [sys.executable, '-m', 'ruff', 'check', '--select', 'F821', '--no-cache',
         str(ROOT / 'scripts/f1_candidate_delivery_20261007'),
         str(ROOT / 'scripts/external_visual_adaptation_20261007')],
        capture_output=True, text=True)
    if 'No module named ruff' in probe.stderr or 'No module named ruff' in probe.stdout:
        pytest.skip('ruff is not installed in this environment')
    assert probe.returncode == 0, probe.stdout + probe.stderr


def test_threshold_matches_independent_review_on_crafted_cases():
    statistics = pytest.importorskip('scripts.rev2_full_review_20261007.statistics')
    cases = [([0, 1], [0.1, 0.9]), ([1, 0, 1, 0], [0.9, 0.8, 0.5, 0.4]),
             ([0, 0, 0], [0.2, 0.6, 0.4]), ([1, 0], [1.0, 0.5]),
             ([0, 1], [0.5, math.nextafter(0.5, 1.0)])]
    for labels, scores in cases:
        threshold, counts, _ = checks.choose_threshold(labels, scores)
        independent, independent_counts = statistics.choose_threshold(labels, scores)
        assert threshold == independent and counts == independent_counts, (labels, scores)


def test_threshold_matches_independent_review_on_the_real_pool():
    if not _real_review_available():
        pytest.skip('frozen review inputs not present')
    statistics = pytest.importorskip('scripts.rev2_full_review_20261007.statistics')
    rows = list(csv.DictReader(common.PREDICTIONS_CSV.open(encoding='utf-8-sig')))
    for branch in ('main', 'visual_only'):
        pool = [row for row in rows if row['arm'] == 'adapted' and row['candidate'] == branch]
        assert len(pool) == 1100
        names = sorted(row['file_name'] for row in pool)
        labels = {row['file_name']: int(row['true_label']) for row in pool}
        scores = {row['file_name']: float(row['score']) for row in pool}
        threshold, counts, _ = checks.choose_threshold([labels[name] for name in names],
                                                       [scores[name] for name in names])
        independent, independent_counts = statistics.choose_threshold([labels[name] for name in names],
                                                                      [scores[name] for name in names])
        assert threshold == independent and counts == independent_counts


def test_config_file_matches_frozen_contract():
    config = json.loads((ROOT / 'configs/f1_candidate_delivery_20261007/protocol.json').read_text(encoding='utf-8'))
    assert config['scope'] == common.SCOPE
    for key, value in config['qualification'].items():
        if key.endswith('_sha256'):
            assert common.FROZEN[key] == value, key
    assert config['tasks'] == list(common.TASKS)
    assert config['visual_recipe']['epochs'] == common.CONTRACT['epochs']
    assert config['visual_recipe']['seed'] == common.CONTRACT['seed']
    assert config['yn_recipe']['seeds'] == common.CONTRACT['yn_seeds']
    assert config['environment_lock']['ultralytics'] == common.CONTRACT['locked_ultralytics']
    assert config['threshold_rule']['decision'] == 'score >= threshold'


def test_sources_cover_every_delivery_module():
    sources = common.sources()
    for name in ('common.py', 'prepare.py', 'calibrate.py', 'verify.py', 'seal.py', 'visual.py',
                 'detector.py', 'accept.py', 'predict.py', 'cache_reuse.py', 'thresholds.py',
                 'checks.py', '__main__.py'):
        assert any(Path(path).name == name for path in sources), name
    assert any('detector_worker.py' in path for path in sources)
    assert any('local_visual_adaptation_20261006' in path for path in sources)


# --- prepare ---------------------------------------------------------------------------

def test_derive_yolo_line_policy_and_byte_equality(tmp_path):
    records = [{'file_name': 'a.jpg', 'width': 20, 'height': 20, 'label': 1, 'sha256': 'x'},
               {'file_name': 'b.jpg', 'width': 20, 'height': 20, 'label': 0, 'sha256': 'y'}]
    coco = {'images': [{'id': 1, 'file_name': 'a.jpg', 'width': 20, 'height': 20},
                       {'id': 2, 'file_name': 'b.jpg', 'width': 20, 'height': 20}],
            'annotations': [{'id': 11, 'image_id': 1, 'category_id': 0, 'bbox': [0, 0, 10, 10]}]}
    expected = {'a.txt': '0 0.250000000 0.250000000 0.500000000 0.500000000\n', 'b.txt': ''}
    archived = {name: hashlib.sha256(value.encode()).hexdigest() for name, value in expected.items()}
    p3 = tmp_path / 'p3'
    p3.mkdir()
    (p3 / 'labels_sha256.json').write_text(json.dumps(archived), encoding='utf-8')
    (p3 / 'members_sha256.json').write_text(json.dumps({'a.jpg': 'x', 'b.jpg': 'y'}), encoding='utf-8')
    out = tmp_path / 'prepared'
    out.mkdir()
    result = prepare.build_yn_labels(out, records, coco, p3, expected_boxes=1, expected_empty=1)
    assert result['byte_equal_to_p3'] and result['boxes'] == 1 and result['empty_label_files'] == 1
    assert (out / 'yn_labels/a.txt').read_text(encoding='utf-8') == expected['a.txt']
    assert (out / 'yn_labels/b.txt').read_text(encoding='utf-8') == ''
    archived['b.txt'] = '0' * 64
    (p3 / 'labels_sha256.json').write_text(json.dumps(archived), encoding='utf-8')
    with pytest.raises(common.InputError):
        prepare.build_yn_labels(tmp_path / 'prepared2', records, coco, p3, expected_boxes=1, expected_empty=1)
    archived['b.txt'] = hashlib.sha256(b'').hexdigest()
    (p3 / 'labels_sha256.json').write_text(json.dumps(archived), encoding='utf-8')
    with pytest.raises(common.InputError, match='P3 label counts'):
        prepare.build_yn_labels(tmp_path / 'prepared3', records, coco, p3, expected_boxes=1445, expected_empty=236)


def test_prepare_refuses_tampered_qualification(tmp_path):
    receipt_path = REVIEW / 'statistics_receipt_20261007.json'
    if not receipt_path.is_file():
        pytest.skip('statistics receipt not present')
    target = tmp_path / 'statistics_receipt_20261007.json'
    target.write_text(receipt_path.read_text(encoding='utf-8'), encoding='utf-8')
    with pytest.raises(common.InputError):
        prepare.validate_qualification(target)
    prepare.validate_qualification(receipt_path)


def test_review_inputs_locates_the_pool_by_sha(tmp_path):
    if not _real_review_available():
        pytest.skip('frozen review inputs not present')
    paths = common.review_inputs(REVIEW)
    assert paths['predictions_csv'] == common.PREDICTIONS_CSV
    assert common.sha(paths['role_scores']) == common.FROZEN['role_scores_sha256']
    empty = tmp_path / 'statistics'
    empty.mkdir()
    with pytest.raises(common.InputError, match='Missing frozen review input'):
        common.review_inputs(empty)
    # A Linux execution host stages the pool files beside the statistics receipt; no Windows
    # absolute path may be required, and an explicit override always wins.
    staged = tmp_path / 'staged'
    staged.mkdir()
    for name in ('statistics_receipt_20261007.json', 'independent_thresholds_20261007.json'):
        (staged / name).write_bytes((REVIEW / name).read_bytes())
    (staged / 'predictions_20261007.csv').write_bytes(common.PREDICTIONS_CSV.read_bytes())
    (staged / 'role_scores_20261007.json').write_bytes(common.ROLE_SCORES.read_bytes())
    resolved = common.review_inputs(staged)
    assert resolved['predictions_csv'].parent == staged and resolved['role_scores'].parent == staged
    assert common.review_inputs(staged, role_scores=common.ROLE_SCORES)['role_scores'] == common.ROLE_SCORES
    (staged / 'role_scores_20261007.json').write_text('{}', encoding='utf-8')
    with pytest.raises(common.InputError, match='Review input role_scores'):
        common.review_inputs(staged)


# --- calibrate -------------------------------------------------------------------------

def test_calibrate_freezes_the_two_production_thresholds(tmp_path):
    if not _real_review_available():
        pytest.skip('frozen review inputs not present')
    out = tmp_path / 'calibration'
    receipt = calibrate.run(REVIEW, FOLDS_CSV, out)
    assert receipt['pass'] is True and receipt['production_ready'] == ['F_official', 'V_official']
    assert receipt['frozen_once'] is True
    identity = receipt['pool_identity']
    assert identity['images'] == 1100 and identity['max_definition_difference'] <= identity['tolerance']
    assert sorted(identity['pools'].values()) == [8, 82, 187, 337, 486]
    for candidate, expected in PRODUCTION_THRESHOLDS.items():
        entry = receipt['candidates'][candidate]
        assert entry['threshold_float'] == expected and entry['threshold'] == repr(expected)
        assert entry['pool_size'] == 1100
        assert entry['pooled_confusion'] == PRODUCTION_CONFUSION[candidate]
        cross = entry['cross_check_independent_review']
        if cross['available']:
            assert cross['equal'] is True
    with pytest.raises(FileExistsError):
        calibrate.run(REVIEW, FOLDS_CSV, out)


def test_calibrate_refuses_a_tampered_pool_file(tmp_path):
    if not _real_review_available():
        pytest.skip('frozen review inputs not present')
    tampered = tmp_path / 'predictions_20261007.csv'
    text = common.PREDICTIONS_CSV.read_text(encoding='utf-8')
    tampered.write_text(text.replace('0.906', '0.907', 1), encoding='utf-8')
    with pytest.raises(common.InputError):
        calibrate.run(REVIEW, FOLDS_CSV, tmp_path / 'calibration', tampered)


def test_calibrate_refuses_a_broken_candidate_definition():
    if not _real_review_available():
        pytest.skip('frozen review inputs not present')
    rows = list(csv.DictReader(common.PREDICTIONS_CSV.open(encoding='utf-8-sig')))
    labels = {row['file_name']: int(row['label'])
              for row in csv.DictReader(FOLDS_CSV.open(encoding='utf-8'))}
    for row in rows:
        if row['arm'] == 'adapted' and row['candidate'] == 'main':
            row['score'] = repr(float(row['score']) + 0.01)
            break
    with pytest.raises(common.InputError, match='declared definition'):
        calibrate.validate_pool_identity(rows, common.ROLE_SCORES, labels)


# --- cache reuse -----------------------------------------------------------------------

MINI_SHAPES = {'prefix': (2, 4, 4), 'select_features': (2, 4), 'single_features': (2, 4), 'roi_features': (-1, 4)}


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
    old_prepared = tmp_path / 'old_prepared'
    old_prepared.mkdir()
    (old_prepared / 'data_manifest.json').write_text('{"records": []}', encoding='utf-8')
    manifest = {'version': 'rev2_20261007', 'policy': common.CACHE_POLICY,
                'prepared_sha256': common.sha(old_prepared / 'data_manifest.json'),
                'weights_sha256': common.sha(weights / 'model.safetensors'),
                'config_sha256': common.sha(weights / 'config.json'), 'initial_sha256': None,
                'prefix_parameter_sha256': 'a' * 64, 'items': items,
                'roi_access_policy': 'ROI features are retrieved only for positive training members'}
    (cache / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    return cache, weights, old_prepared


def _record(name, rois=0):
    return {'file_name': name, 'sha256': 'b' * 64, 'label': 1 if rois else 0,
            'rois': [{'annotation_id': 100 + index} for index in range(rois)]}


def test_cache_reuse_verifies_items_and_refuses_warm_initialization(tmp_path):
    records = [_record('a.jpg', 1), _record('b.jpg', 0)]
    cache, weights, old_prepared = _mini_cache(tmp_path, records)
    reader, receipt = cache_reuse.open_cache(cache, old_prepared, weights, records, shapes=MINI_SHAPES)
    assert receipt['items'] == 2 and receipt['tensor_files_verified'] == 8
    assert reader.array(records[0], 'roi_features').shape == (1, 4)
    path = cache / 'a.jpg.prefix.npy'
    original = path.read_bytes()
    np.save(path, np.load(path) + 1)
    with pytest.raises(common.InputError, match='hash/size'):
        cache_reuse.open_cache(cache, old_prepared, weights, records, shapes=MINI_SHAPES)
    path.write_bytes(original)
    manifest = json.loads((cache / 'manifest.json').read_text(encoding='utf-8'))
    manifest['initial_sha256'] = 'c' * 64
    (cache / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(common.InputError, match='Warm-initialized'):
        cache_reuse.open_cache(cache, old_prepared, weights, records, shapes=MINI_SHAPES)


def test_cache_reuse_refuses_coordinate_drift(tmp_path):
    records = [_record('a.jpg', 1)]
    cache, weights, old_prepared = _mini_cache(tmp_path, records)
    drifted = [_record('a.jpg', 1)]
    drifted[0]['rois'] = [{'annotation_id': 999}]
    with pytest.raises(common.InputError, match='ROI'):
        cache_reuse.open_cache(cache, old_prepared, weights, drifted, shapes=MINI_SHAPES)


def test_cache_reuse_accepts_the_cli_string_paths(tmp_path):
    """fit-final passes --cache/--old-prepared/--weights through as plain strings."""
    records = [_record('a.jpg', 1), _record('b.jpg', 0)]
    cache, weights, old_prepared = _mini_cache(tmp_path, records)
    reader, receipt = cache_reuse.open_cache(str(cache), str(old_prepared), str(weights), records,
                                             shapes=MINI_SHAPES)
    assert receipt['items'] == 2 and receipt['pass'] is True
    assert reader.root == cache and reader.array(records[0], 'prefix').shape == MINI_SHAPES['prefix']


def test_visual_parent_hashes_bind_the_cache_root_manifest(tmp_path):
    """The fit records and acceptance recompute the same five parent hashes."""
    records = [_record('a.jpg', 1)]
    cache, weights, old_prepared = _mini_cache(tmp_path, records)
    fit_dir = tmp_path / 'fits/FINAL_VISUAL'
    fit_dir.mkdir(parents=True)
    receipt_path = fit_dir / 'cache_reuse_receipt_20261007.json'
    receipt_path.write_text('{}', encoding='utf-8')
    hashes = visual.parent_hashes(str(old_prepared), str(weights), str(cache), str(receipt_path))
    assert hashes['cache_manifest_sha256'] == common.sha(cache / 'manifest.json')
    assert hashes['cache_reuse_receipt_sha256'] == common.sha(receipt_path)
    assert hashes['prepared_sha256'] == common.sha(old_prepared / 'data_manifest.json')


def test_cache_reuse_refuses_the_production_prepared_as_the_old_one(tmp_path):
    """The cache binds the old prepared manifest; the production prepared is a different file."""
    records = [_record('a.jpg', 1), _record('b.jpg', 0)]
    cache, weights, old_prepared = _mini_cache(tmp_path, records)
    production = tmp_path / 'prepared'
    production.mkdir()
    (production / 'data_manifest.json').write_text('{"records": [{"file_name": "a.jpg"}]}', encoding='utf-8')
    assert common.sha(production / 'data_manifest.json') != common.sha(old_prepared / 'data_manifest.json')
    with pytest.raises(common.InputError, match='not bound to the given old prepared'):
        cache_reuse.open_cache(cache, production, weights, records, shapes=MINI_SHAPES)
    reader, receipt = cache_reuse.open_cache(cache, old_prepared, weights, records, shapes=MINI_SHAPES)
    assert receipt['pass'] is True
    assert receipt['old_prepared_sha256'] == common.sha(old_prepared / 'data_manifest.json')


# --- detector fits ---------------------------------------------------------------------

def test_detector_dataset_and_member_table(tmp_path):
    project = tmp_path / 'project'
    (project / 'train/images').mkdir(parents=True)
    (project / 'train/images/a.jpg').write_bytes(b'a')
    (project / 'train/images/b.jpg').write_bytes(b'b')
    prepared = tmp_path / 'prepared'
    (prepared / 'yn_labels').mkdir(parents=True)
    (prepared / 'yn_labels/a.txt').write_text('0 0.1 0.1 0.2 0.2\n', encoding='utf-8')
    (prepared / 'yn_labels/b.txt').write_text('', encoding='utf-8')
    labels = {'a.txt': common.sha(prepared / 'yn_labels/a.txt'), 'b.txt': common.sha(prepared / 'yn_labels/b.txt')}
    (prepared / 'yn_labels_sha256.json').write_text(json.dumps(labels), encoding='utf-8')
    records = [{'file_name': 'a.jpg', 'sha256': common.sha(project / 'train/images/a.jpg'), 'label': 1},
               {'file_name': 'b.jpg', 'sha256': common.sha(project / 'train/images/b.jpg'), 'label': 0}]
    table = detector.member_table(prepared, records)
    assert table['a.jpg']['label_sha256'] == labels['a.txt']
    built = detector.build_dataset(tmp_path / 'out', project, prepared, records)
    text = built['train_txt'].read_text(encoding='utf-8').strip().split('\n')
    assert len(text) == 2 and text[0].endswith('a.jpg') and text[1].endswith('b.jpg')
    assert 'nc: 1' in (built['dataset'] / 'data.yaml').read_text(encoding='utf-8')


def test_detector_training_manifest_contract(tmp_path):
    out = tmp_path / 'fit'
    (out / 'train/weights').mkdir(parents=True)
    (out / 'train/weights/last.pt').write_bytes(b'checkpoint')
    spec = {'overrides': {'epochs': 50}, 'members': {'a.jpg': {}, 'b.jpg': {}}, 'train_txt_sha256': 'd' * 64}
    manifest = {'epochs_done': 50, 'violations': [], 'optimizer_steps_total': 3440,
                'last_pt_sha256': common.sha(out / 'train/weights/last.pt'), 'train_members_n': 2,
                'train_txt_sha256': 'd' * 64}
    detector.validate_training_manifest(manifest, out, spec)
    for key, value in (('epochs_done', 49), ('optimizer_steps_total', 0), ('train_txt_sha256', 'e' * 64)):
        with pytest.raises(common.InputError):
            detector.validate_training_manifest({**manifest, key: value}, out, spec)
    with pytest.raises(common.InputError):
        detector.validate_training_manifest({**manifest, 'violations': [{'kind': 'amp_on'}]}, out, spec)


def test_detector_train_and_score_go_through_the_frozen_worker(monkeypatch, tmp_path):
    calls = []

    def fake_run(command, stdout=None, stderr=None):
        calls.append(command)
        spec = json.loads(Path(command[command.index('--spec') + 1]).read_text(encoding='utf-8'))
        run_dir = Path(spec['run_dir'])
        if 'train' in command:
            (run_dir / 'train/weights').mkdir(parents=True, exist_ok=True)
            (run_dir / 'train/weights/last.pt').write_bytes(b'ckpt')
            (run_dir / 'train_manifest.json').write_text(json.dumps({
                'epochs_done': spec['overrides']['epochs'], 'violations': [], 'optimizer_steps_total': 10,
                'last_pt_sha256': common.sha(run_dir / 'train/weights/last.pt'),
                'train_members_n': spec['train_members_n'], 'train_txt_sha256': spec['train_txt_sha256']}),
                encoding='utf-8')
        else:
            with (run_dir / 'scores_raw.csv').open('w', encoding='utf-8', newline='') as handle:
                writer = csv.writer(handle)
                writer.writerow(['file_name', 'score'])
                for image in spec['score_images']:
                    writer.writerow([Path(image).name, '0.5'])
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(detector.subprocess, 'run', fake_run)
    monkeypatch.setattr(detector, 'environment', lambda scope='execution': {'scope': scope})
    project = tmp_path / 'project'
    (project / 'train/images').mkdir(parents=True)
    (project / 'train/images/a.jpg').write_bytes(b'a')
    (project / 'train/images/b.jpg').write_bytes(b'b')
    prepared = tmp_path / 'prepared'
    (prepared / 'yn_labels').mkdir(parents=True)
    (prepared / 'yn_labels/a.txt').write_text('x', encoding='utf-8')
    (prepared / 'yn_labels/b.txt').write_text('', encoding='utf-8')
    (prepared / 'yn_labels_sha256.json').write_text(json.dumps(
        {'a.txt': common.sha(prepared / 'yn_labels/a.txt'), 'b.txt': common.sha(prepared / 'yn_labels/b.txt')}),
        encoding='utf-8')
    (prepared / 'data_manifest.json').write_text('{}', encoding='utf-8')
    records = [{'file_name': 'a.jpg', 'sha256': common.sha(project / 'train/images/a.jpg'), 'label': 1, 'rois': []},
               {'file_name': 'b.jpg', 'sha256': common.sha(project / 'train/images/b.jpg'), 'label': 0, 'rois': []}]
    yolo = tmp_path / 'yolo11n.pt'
    yolo.write_bytes(b'initial-weights')
    out = tmp_path / 'fit'
    state = detector.train(out, project, prepared, records, 20260721, yolo, epochs=50)
    assert state['phase'] == 'TRAINED' and state['artifacts']['train/weights/last.pt']
    assert calls and calls[0][1:4] == ['-m', 'scripts.metric_advancement_20261002.detector_worker', '--spec']
    assert calls[0][-2:] == ['--mode', 'train']
    scores, rows = detector.score_images(out / 'scores', out / 'train/weights/last.pt',
                                         [project / 'train/images/a.jpg'], device=0)
    assert scores == {'a.jpg': 0.5} and rows == [['a.jpg', '0.5']]
    assert calls[1][-2:] == ['--mode', 'score']


# --- visual step contract --------------------------------------------------------------

def test_visual_step_rows_contract():
    rows = []
    n_train, epochs = 8, common.CONTRACT['epochs']
    per_epoch = math.ceil(n_train / common.CONTRACT['microbatch'])
    warm = max(1, math.ceil(epochs * common.CONTRACT['warmup_fraction']))
    for zero in range(epochs):
        factor = (zero + 1) / warm if zero < warm else (1 + math.cos(math.pi * (zero - warm) / (epochs - warm))) / 2
        rows.append({'epoch': zero // per_epoch + 1, 'step': zero + 1, 'images': 8, 'positives': 4,
                     'head_lr': common.CONTRACT['head_lr'] * factor,
                     'backbone_lr': common.CONTRACT['backbone_lr'] * factor,
                     'loss': 0.5, 'grad_norm': 1.0, 'seconds': float(zero)})
    visual.validate_step_rows(rows, n_train)
    with pytest.raises(common.InputError):
        visual.validate_step_rows(rows[:-1], n_train)
    broken = [dict(row) for row in rows]
    broken[3]['head_lr'] = broken[3]['head_lr'] * 1.01
    with pytest.raises(common.InputError):
        visual.validate_step_rows(broken, n_train)


def test_visual_audit_selection_is_fixed_and_balanced():
    records = [{'file_name': f'p{index}.jpg', 'label': 1} for index in range(20)] + \
              [{'file_name': f'n{index}.jpg', 'label': 0} for index in range(20)]
    first = visual.audit_selection(records)
    second = visual.audit_selection(list(reversed(records)))
    assert [row['file_name'] for row in first] == [row['file_name'] for row in second]
    assert sum(row['label'] for row in first) == 12 and len(first) == 24


def test_visual_acceptance_replay_binds_the_old_prepared(tmp_path, monkeypatch):
    """The replay opens the cache against the old prepared, never the production prepared.

    The first cloud attempt trained all 20 epochs and then failed acceptance in one second
    because the replay opened the cache with the production prepared manifest. This drives
    the real accept_fit replay branch with the model and cache boundaries stubbed.
    """
    import torch
    from scripts.local_visual_adaptation_rev2_20261007 import common as rev2_common
    from scripts.local_visual_adaptation_rev2_20261007 import model as rev2_model

    prepared = tmp_path / 'prepared'
    prepared.mkdir()
    manifest = _write_min_prepared(prepared)
    records = manifest['records']
    weights = tmp_path / 'weights'
    weights.mkdir()
    (weights / 'model.safetensors').write_bytes(b'weights')
    (weights / 'config.json').write_text('{}', encoding='utf-8')
    old_prepared = tmp_path / 'old_prepared'
    old_prepared.mkdir()
    (old_prepared / 'data_manifest.json').write_text('{"records": []}', encoding='utf-8')
    cache = tmp_path / 'cache'
    cache.mkdir()
    (cache / 'manifest.json').write_text('{"items": []}', encoding='utf-8')

    out = tmp_path / 'fits/FINAL_VISUAL'
    out.mkdir(parents=True)
    prefix = 'a' * 64
    n_train = len(records)
    total = common.updates(n_train)
    per_epoch = math.ceil(n_train / common.CONTRACT['microbatch'])
    warm = max(1, math.ceil(total * common.CONTRACT['warmup_fraction']))
    remainder = n_train % common.CONTRACT['microbatch']
    rows = []
    for zero in range(total):
        factor = (zero + 1) / warm if zero < warm else \
            (1 + math.cos(math.pi * (zero - warm) / max(1, total - warm))) / 2
        count = remainder if (zero + 1) % per_epoch == 0 and remainder else common.CONTRACT['microbatch']
        rows.append({'epoch': zero // per_epoch + 1, 'step': zero + 1, 'images': count, 'positives': count,
                     'head_lr': common.CONTRACT['head_lr'] * factor,
                     'backbone_lr': common.CONTRACT['backbone_lr'] * factor,
                     'loss': 0.5, 'grad_norm': 1.0, 'seconds': float(zero + 1)})
    with (out / 'optimizer_steps.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    torch.save({}, out / 'last.pt')
    last_sha = common.sha(out / 'last.pt')
    audit_rows = [{'file_name': records[0]['file_name'], 'max_index': 1,
                   'view_logits': [0.25] * common.CONTRACT['views'], 'logit_max_diff': 0.0},
                  {'file_name': records[-1]['file_name'], 'max_index': 0,
                   'view_logits': [0.5] * common.CONTRACT['views'], 'logit_max_diff': 0.0}]
    rows_by_name = {row['file_name']: row for row in audit_rows}
    (out / 'audit_scores.json').write_text(json.dumps(
        {'task': 'FINAL_VISUAL', 'source': 'original_RGB_reloaded_checkpoint',
         'last_sha256': last_sha, 'rows': audit_rows}), encoding='utf-8')
    (out / 'cache_reuse_receipt_20261007.json').write_text('{}', encoding='utf-8')
    (out / 'training_receipt.json').write_text(json.dumps(
        {'task': 'FINAL_VISUAL', 'arm': 'adapted', 'epochs': common.CONTRACT['epochs'],
         'optimizer_steps': total, 'prefix_parameter_sha256': prefix, 'last_sha256': last_sha,
         'seconds': 1.0, 'runtime_lock': {'stub': True}, 'trainable_parameters': [],
         'image_passes': n_train * common.CONTRACT['epochs']}), encoding='utf-8')
    binding = visual.parent_hashes(prepared, weights, cache, out / 'cache_reuse_receipt_20261007.json')
    (out / 'train_manifest.json').write_text(json.dumps({'binding': binding}), encoding='utf-8')
    artifacts = {name: common.sha(out / name) for name in
                 ('last.pt', 'train_manifest.json', 'training_receipt.json', 'optimizer_steps.csv',
                  'audit_scores.json', 'cache_reuse_receipt_20261007.json')}
    (out / 'state.json').write_text(json.dumps({'phase': 'TRAINED', 'task': 'FINAL_VISUAL',
                                                'binding': binding, 'artifacts': artifacts}),
                                    encoding='utf-8')

    opened = {}

    class FakeCache:
        def selection(self, model, record, arm):
            row = rows_by_name[record['file_name']]
            return row['max_index'], torch.tensor(row['view_logits'], dtype=torch.float32)

    def fake_open_cache(cache_root, old_prepared_argument, weights_argument, cache_records, **kwargs):
        opened['args'] = (Path(cache_root), Path(old_prepared_argument), Path(weights_argument))
        return FakeCache(), {'prefix_parameter_sha256': prefix}

    class FakeModel:
        def __init__(self, *arguments):
            self.arguments = arguments

        def cuda(self):
            return self

        def load_state_dict(self, state, strict=True):
            opened['strict'] = strict

        def prefix_identity(self):
            return prefix

    monkeypatch.setattr(visual, 'open_cache', fake_open_cache)
    monkeypatch.setattr(visual, 'checked_image', lambda project, record: record['file_name'])
    monkeypatch.setattr(visual, 'rgb_logits', lambda model, image, record: (
        rows_by_name[record['file_name']]['max_index'],
        torch.tensor(rows_by_name[record['file_name']]['view_logits'], dtype=torch.float32)))
    monkeypatch.setattr(rev2_model, 'HybridClassifier', FakeModel)
    monkeypatch.setattr(rev2_common, 'runtime_lock', lambda model: {'stub': True})
    monkeypatch.setattr(rev2_common, 'validate_runtime_lock', lambda lock, arm: None)

    result = visual.accept_fit(tmp_path, weights, prepared, cache, out,
                               old_prepared=old_prepared, replay=True)
    assert result['pass'] is True and result['rgb_replayed'] is True
    assert opened['args'] == (cache, old_prepared, weights)
    assert opened['args'][1] != prepared


# --- seal / fits / predict exit codes --------------------------------------------------

def _write_min_prepared(folder, records=1100, positives=864, official_rois=1445):
    names = [f'image_{index:05d}.jpg' for index in range(records)]
    rows = []
    for index, name in enumerate(names):
        label = 1 if index < positives else 0
        count = 2 if index < official_rois - positives else 1
        rois = [{'annotation_id': index * 2 + offset, 'official_bbox': [1.0, 1.0, 2.0, 2.0],
                 'intersection_bbox': [1.0, 1.0, 2.0, 2.0], 'crop': [0, 0, 4, 4]} for offset in range(count if label else 0)]
        rows.append({'file_name': name, 'label': label, 'fold': index % 5, 'source_family': 's',
                     'width': 64, 'height': 64, 'sha256': '0' * 64, 'views': [[0, 0, 64, 64]] * 21, 'rois': rois})
    tasks = [{'task': 'FINAL_VISUAL', 'excluded_folds': [], 'train_members': names, 'n_train': records,
              'n_train_rois': sum(len(row['rois']) for row in rows), 'updates': 2760}]
    for seed in common.CONTRACT['yn_seeds']:
        tasks.append({'task': f'FINAL_YN_seed{seed}', 'excluded_folds': [], 'train_members': sorted(names),
                      'n_train': records, 'seed': seed, 'epochs': 50})
    manifest = {'schema_version': 1, 'scope': common.SCOPE + '_prepared', 'records': rows, 'tasks': tasks,
                'dependencies': {}, 'logical_dependencies': {
                    'yolo11n_pt': {'sha256': common.FROZEN['yolo11n_sha256']},
                    'vision_weights_model': {'sha256': 'e' * 64},
                    'vision_weights_config': {'sha256': 'f' * 64}},
                'views_total': records * 21, 'official_rois': sum(len(row['rois']) for row in rows),
                'official_box_clipping': [], 'yn_labels': {}, 'qualification': {},
                'formal_training_started': False}
    (Path(folder) / 'data_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    return manifest


def _write_calibration(path):
    Path(path).write_text(json.dumps({'scope': common.SCOPE + '_calibration', 'pass': True,
                                      'production_ready': ['F_official', 'V_official'],
                                      'candidates': {name: {'threshold': repr(value), 'threshold_float': value}
                                                     for name, value in PRODUCTION_THRESHOLDS.items()}}),
                           encoding='utf-8')


def _write_verification(path, prepared, calibration, sources_sha256=None):
    Path(path).write_text(json.dumps({'scope': common.SCOPE + '_verification', 'pass': True,
                                      'prepared_manifest_sha256': common.sha(Path(prepared) / 'data_manifest.json'),
                                      'calibration_sha256': common.sha(calibration),
                                      'sources_sha256': sources_sha256 or common.object_sha(common.source_binding()),
                                      'environment': {'scope': 'local'}}), encoding='utf-8')


def test_cli_exit_codes_contract(tmp_path):
    # 2: a statistics input that does not match the frozen qualification SHAs
    statistics_dir = tmp_path / 'statistics'
    statistics_dir.mkdir()
    (statistics_dir / 'predictions_20261007.csv').write_text('outer,arm,candidate,file_name,true_label,score,threshold\n',
                                                             encoding='utf-8')
    code = cli_main(['calibrate', '--statistics-dir', str(statistics_dir), '--labels-csv', str(FOLDS_CSV),
                     '--out', str(tmp_path / 'calibration')])
    assert code == common.EXIT_INPUT
    prepared = tmp_path / 'prepared'
    prepared.mkdir()
    _write_min_prepared(prepared)
    calibration = tmp_path / 'calibration_20261007.json'
    _write_calibration(calibration)
    verification = tmp_path / 'verification.json'
    _write_verification(verification, prepared, calibration)
    # 4: no confirmed paid range -> the planned A-stage stop condition
    code = cli_main(['seal', '--prepared', str(prepared), '--calibration', str(calibration),
                     '--verification', str(verification), '--out', str(tmp_path / 'seal.json')])
    assert code == common.EXIT_BUDGET
    # 4: a range outside the frozen 200 yuan envelope
    outside = tmp_path / 'range.json'
    outside.write_text(json.dumps({'scope': common.SCOPE, 'human_confirmed': True, 'gpu_cap_yuan': 500,
                                   'forecast_hours': 4, 'hourly_gpu_cny': 1.88}), encoding='utf-8')
    code = cli_main(['seal', '--prepared', str(prepared), '--calibration', str(calibration),
                     '--verification', str(verification), '--out', str(tmp_path / 'seal.json'),
                     '--budget-range', str(outside)])
    assert code == common.EXIT_BUDGET
    # 2: verification bound to different sources is refused before any admission
    _write_verification(verification, prepared, calibration, sources_sha256='0' * 64)
    inside = tmp_path / 'range_ok.json'
    inside.write_text(json.dumps({'scope': common.SCOPE, 'human_confirmed': True, 'gpu_cap_yuan': 7.52,
                                  'forecast_hours': 4, 'hourly_gpu_cny': 1.88}), encoding='utf-8')
    code = cli_main(['seal', '--prepared', str(prepared), '--calibration', str(calibration),
                     '--verification', str(verification), '--out', str(tmp_path / 'seal.json'),
                     '--budget-range', str(inside)])
    assert code == common.EXIT_INPUT


def test_budget_range_admission_uses_the_shared_ledger(tmp_path):
    """The ledger is Decimal-based; comparing it against float hours must refuse, not raise."""
    from scripts.metric_advancement_execution_20261007 import budget

    ledger = tmp_path / 'gpu_budget.json'
    budget.new_ledger(ledger)
    budget.open_session(ledger, 'seeta-test-20261007', '2026-10-07T00:00:00+00:00', '1.88',
                        billing_start_evidence='test billing start',
                        hourly_price_evidence='test displayed price')
    budget.close_session(ledger, 'seeta-test-20261007', '2026-10-07T02:00:00+00:00',
                         shutdown_evidence='test shutdown')
    assert budget.spent(budget.load_json(ledger)) == Decimal('3.76')

    confirmed = {'scope': common.SCOPE, 'human_confirmed': True, 'gpu_cap_yuan': 5.64,
                 'forecast_hours': 3, 'hourly_gpu_cny': 1.88}
    inside = tmp_path / 'range_inside.json'
    inside.write_text(json.dumps(confirmed), encoding='utf-8')
    admission = common.budget_range_admission(inside, ledger)
    assert Decimal(admission['ledger_spent_gpu_cny']) == Decimal('3.76')
    assert admission['ledger_ceiling_cny'] == '170'
    assert admission['gpu_cap_yuan'] == 5.64 and admission['forecast_hours'] == 3

    over = tmp_path / 'range_over.json'
    over.write_text(json.dumps({**confirmed, 'forecast_hours': 100}), encoding='utf-8')
    with pytest.raises(common.BudgetFailure, match='warning envelope'):
        common.budget_range_admission(over, ledger)


def test_seal_writes_once_and_fits_refuse_a_stale_seal(tmp_path):
    prepared = tmp_path / 'prepared'
    prepared.mkdir()
    _write_min_prepared(prepared)
    calibration = tmp_path / 'calibration_20261007.json'
    _write_calibration(calibration)
    verification = tmp_path / 'verification.json'
    _write_verification(verification, prepared, calibration)
    inside = tmp_path / 'range_ok.json'
    inside.write_text(json.dumps({'scope': common.SCOPE, 'human_confirmed': True, 'gpu_cap_yuan': 7.52,
                                  'forecast_hours': 4, 'hourly_gpu_cny': 1.88}), encoding='utf-8')
    seal_path = tmp_path / 'seal.json'
    code = cli_main(['seal', '--prepared', str(prepared), '--calibration', str(calibration),
                     '--verification', str(verification), '--out', str(seal_path),
                     '--budget-range', str(inside)])
    assert code == common.EXIT_OK
    seal_value = json.loads(seal_path.read_text(encoding='utf-8'))
    assert seal_value['formal_training_started'] is False
    assert seal_value['calibration_thresholds'] == {name: repr(value) for name, value in PRODUCTION_THRESHOLDS.items()}
    assert seal_value['budget']['gpu_cap_yuan'] == 7.52
    # a second seal is refused: the artifact is written once
    assert cli_main(['seal', '--prepared', str(prepared), '--calibration', str(calibration),
                     '--verification', str(verification), '--out', str(seal_path),
                     '--budget-range', str(inside)]) == common.EXIT_INPUT
    fits.validate_seal(seal_path, prepared, calibration)
    stale = json.loads(seal_path.read_text(encoding='utf-8'))
    stale['sources_sha256'] = '0' * 64
    stale_path = tmp_path / 'stale_seal.json'
    stale_path.write_text(json.dumps(stale), encoding='utf-8')
    with pytest.raises(common.InputError, match='sources changed'):
        fits.validate_seal(stale_path, prepared, calibration)
    with pytest.raises(common.InputError):
        fits.run('FINAL_UNKNOWN', seal_path, tmp_path / 'out', project=tmp_path, yolo_initial=tmp_path / 'y.pt',
                 prepared=prepared, calibration=calibration)


def test_predict_pack_validation(tmp_path):
    pack = tmp_path / 'pack'
    (pack / 'vision_weights').mkdir(parents=True)
    (pack / 'vision_weights/model.safetensors').write_bytes(b'w')
    (pack / 'pack_config.json').write_text('{}', encoding='utf-8')
    members = {path.relative_to(pack).as_posix(): {'sha256': common.sha(path), 'bytes': path.stat().st_size}
               for path in pack.rglob('*') if path.is_file()}
    config = {'candidate': 'V_official', 'threshold': 0.5}
    manifest = {'schema_version': 1, 'scope': common.SCOPE + '_pack', 'members': members, 'config': config,
                'pack_sha256': common.object_sha({'members': members, 'config': config})}
    (pack / 'pack_manifest_20261007.json').write_text(json.dumps(manifest), encoding='utf-8')
    loaded = predict.load_pack(pack)
    assert loaded['pack_sha256'] == manifest['pack_sha256']
    (pack / 'vision_weights/model.safetensors').write_bytes(b'x')
    with pytest.raises(common.InputError, match='Pack member'):
        predict.load_pack(pack)


def test_accept_pack_build_keeps_distinct_code_members(tmp_path):
    """Defect ⑤ guard: pack code mirrors repository-relative paths, so no basename collides.

    A flat `code/` directory collides by construction (20261006/model.py vs rev2/model.py,
    delivery common.py vs rev2/common.py) and never matched the runtime import shape.
    """
    weights = tmp_path / 'weights'
    weights.mkdir()
    (weights / 'config.json').write_bytes(b'{}')
    (weights / 'model.safetensors').write_bytes(b'w')
    fits_root = tmp_path / 'fits'
    visual_base = fits_root / 'FINAL_VISUAL'
    visual_base.mkdir(parents=True)
    (visual_base / 'last.pt').write_bytes(b'visual')
    (visual_base / 'training_receipt.json').write_bytes(b'{}')
    for seed in common.CONTRACT['yn_seeds']:
        base = fits_root / f'FINAL_YN_seed{seed}'
        (base / 'train/weights').mkdir(parents=True)
        (base / 'train/weights/last.pt').write_bytes(f'yn{seed}'.encode())
        (base / 'train_manifest.json').write_bytes(b'{}')
    prepared = tmp_path / 'prepared'
    prepared.mkdir()
    (prepared / 'data_manifest.json').write_bytes(b'{}')
    calibration = tmp_path / 'calibration.json'
    calibration.write_text(json.dumps({'scope': common.SCOPE + '_calibration', 'pass': True,
                                       'candidates': {name: {'definition': name, 'threshold': repr(value),
                                                             'threshold_float': value}
                                                      for name, value in PRODUCTION_THRESHOLDS.items()}}),
                           encoding='utf-8')
    seal_path = tmp_path / 'seal.json'
    seal_path.write_bytes(b'seal')
    out = tmp_path / 'accept'
    manifest = accept.build_pack('F_official', out, prepared, calibration, seal_path, weights, fits_root, None)
    names = list(manifest['members'])
    assert len(names) == len(set(names))
    repo = Path(accept.__file__).resolve().parents[2]
    expected = ['code/scripts/f1_candidate_delivery_20261007/' + path.name
                for path in sorted(Path(accept.__file__).parent.glob('*.py'))]
    expected += ['code/scripts/local_visual_adaptation_20261006/data.py',
                 'code/scripts/local_visual_adaptation_20261006/model.py',
                 'code/scripts/local_visual_adaptation_rev2_20261007/model.py',
                 'code/scripts/local_visual_adaptation_rev2_20261007/common.py',
                 'code/scripts/metric_advancement_20261002/detector_worker.py',
                 'code/scripts/metric_advancement_20261002/protocol.py']
    assert sorted(name for name in names if name.startswith('code/')) == sorted(expected)
    for name in expected:
        assert manifest['members'][name]['sha256'] == common.sha(repo / name[len('code/'):]), name
    first = manifest['members']['code/scripts/local_visual_adaptation_20261006/model.py']['sha256']
    second = manifest['members']['code/scripts/local_visual_adaptation_rev2_20261007/model.py']['sha256']
    assert first != second
    loaded = predict.load_pack(out / 'packs' / 'F_official')
    assert loaded['pack_sha256'] == manifest['pack_sha256']


def test_vision_backbone_contract_reads_nested_config(tmp_path):
    weights = tmp_path / 'weights'
    weights.mkdir()
    (weights / 'config.json').write_text(json.dumps(
        {'model_type': 'siglip', 'vision_config': {'model_type': 'siglip_vision_model', 'image_size': 384}}),
        encoding='utf-8')
    header = {'vision_model.embeddings.patch_embedding.weight': {'dtype': 'F32', 'shape': [768, 3, 16, 16],
                                                                 'data_offsets': [0, 0]},
              'vision_model.embeddings.position_embedding.weight': {'dtype': 'F32', 'shape': [576, 768],
                                                                    'data_offsets': [0, 0]}}
    payload = json.dumps(header).encode()
    (weights / 'model.safetensors').write_bytes(len(payload).to_bytes(8, 'little') + payload)
    contract = common.vision_backbone_contract(weights)
    assert contract['image_size'] == 384 and contract['patch_embedding_shape'] == [768, 3, 16, 16]
    header['vision_model.embeddings.patch_embedding.weight']['shape'] = [1024, 3, 16, 16]
    payload = json.dumps(header).encode()
    (weights / 'model.safetensors').write_bytes(len(payload).to_bytes(8, 'little') + payload)
    with pytest.raises(common.InputError, match='patch embedding'):
        common.vision_backbone_contract(weights)
    (weights / 'config.json').write_text(json.dumps(
        {'model_type': 'siglip', 'vision_config': {'model_type': 'siglip_vision_model', 'image_size': 224}}),
        encoding='utf-8')
    with pytest.raises(common.InputError, match='384'):
        common.vision_backbone_contract(weights)


def test_verify_refuses_weights_outside_the_prepared_binding(tmp_path):
    if not (REAL_YOLO.is_file() and FOLDS_CSV.is_file()):
        pytest.skip('real init/fold assets not present')
    prepared = tmp_path / 'prepared'
    prepared.mkdir()
    manifest = _write_min_prepared(prepared)
    manifest['logical_dependencies'] = {}
    (prepared / 'data_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    weights = tmp_path / 'weights'
    weights.mkdir()
    (weights / 'model.safetensors').write_bytes(b'w')
    (weights / 'config.json').write_text(json.dumps({'image_size': 384, 'hidden_size': 768}), encoding='utf-8')
    calibration = tmp_path / 'calibration_20261007.json'
    _write_calibration(calibration)
    with pytest.raises(common.InputError, match='prepared binding'):
        verify.run(prepared, calibration, weights, REAL_YOLO, tmp_path / 'verify.json',
                   project=ROOT, env_scope='local')
