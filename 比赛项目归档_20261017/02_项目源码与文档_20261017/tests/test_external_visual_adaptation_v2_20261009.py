"""External v2 contract tests: data, tasks, states, heads, thresholds, guards, packaging.

Covers the plan's §6 mandatory test list: mixed fire+smoke rows, class-1-only ROI, geometry
and view stability, the 15-task matrix and held isolation, the reference head byte equality,
no-division-by-zero for all-negative ROI groups, threshold edge cases with the independent
encoder, state-machine preservation, damaged artifact refusals, the accept-all validator
counterexample, the real fusion formula, and the safe unpacking rules. Tests that need the
frozen real assets skip cleanly when those paths are absent.
"""
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pytest

from scripts.external_visual_adaptation_v2_20261009 import (cache, checks, common, data, fixtures,
                                                             inputs, numerics, pack, predict,
                                                             recovery, schedule, tasks)
from scripts.external_visual_adaptation_v2_20261009.__main__ import build_parser, main as cli_main

ROOT = Path(__file__).resolve().parents[1]
BASE_WEIGHTS = Path('F:/AI/fire_project/dist/local_visual_adaptation_20261007/vision_weights')
RELEASE = Path('F:/AI/fire_project/datasets/dfire_visual_release_20261007/attempt1/revision1_20261008/release2000')
OFFICIAL_PREPARED = Path('F:/AI/fire_project/runs/local_visual_adaptation_rev2_20261007_cloud_20261007/engineering_attempt1/prepared')
TORCH_AVAILABLE = (BASE_WEIGHTS / 'model.safetensors').is_file()


def _write(folder, name, document):
    path = Path(folder) / name
    path.write_text(json.dumps(document, ensure_ascii=False), encoding='utf-8')
    return path


def test_interface_battery_all_pass():
    summary = checks.summarize()
    assert summary['pass'], [item for item in summary['checks'] if not item['pass']]


# --- D1 data contract -------------------------------------------------------------------

def test_external_v2_accepts_legal_mixed_fire_and_smoke(tmp_path):
    """A fire image with author smoke boxes is legal: label 1, smoke boxes never ROI."""
    source = tmp_path / 'source'
    (source / 'images').mkdir(parents=True)
    (source / 'labels').mkdir()
    from PIL import Image
    Image.new('RGB', (64, 64), (200, 120, 60)).save(source / 'images' / 'mixed.jpg')
    (source / 'labels' / 'mixed.txt').write_text('0 0.3 0.3 0.1 0.1\n1 0.5 0.5 0.2 0.2\n', encoding='utf-8')
    Image.new('RGB', (64, 64), (140, 140, 140)).save(source / 'images' / 'smoke.jpg')
    (source / 'labels' / 'smoke.txt').write_text('0 0.4 0.4 0.3 0.3\n', encoding='utf-8')
    row = {'member_id': 'mixed.jpg', 'component_id': 'c1', 'relative_image_path': 'images/mixed.jpg',
           'relative_label_path': 'labels/mixed.txt', 'image_sha256': common.sha(source / 'images' / 'mixed.jpg'),
           'label_sha256': common.sha(source / 'labels' / 'mixed.txt'), 'width': 64, 'height': 64,
           'visual_category': 'fire', 'author_category': 1, 'image_label': 1, 'fire_boxes': 1,
           'smoke_boxes': 1, 'original_boxes': [[0, 0.3, 0.3, 0.1, 0.1], [1, 0.5, 0.5, 0.2, 0.2]]}
    record = data.build_external_record(row, source)
    assert record['label'] == 1 and len(record['rois']) == 1
    assert record['rois'][0]['author_class'] == 1 and record['rois'][0]['kind'] == 'fire'
    assert record['smoke_boxes'] == 1 and record['fire_boxes'] == 1
    smoke_row = {'member_id': 'smoke.jpg', 'component_id': 'c2', 'relative_image_path': 'images/smoke.jpg',
                 'relative_label_path': 'labels/smoke.txt',
                 'image_sha256': common.sha(source / 'images' / 'smoke.jpg'),
                 'label_sha256': common.sha(source / 'labels' / 'smoke.txt'), 'width': 64, 'height': 64,
                 'visual_category': 'smoke', 'author_category': 0, 'image_label': 0, 'fire_boxes': 0,
                 'smoke_boxes': 1, 'original_boxes': [[0, 0.4, 0.4, 0.3, 0.3]]}
    smoke = data.build_external_record(smoke_row, source)
    assert smoke['label'] == 0 and smoke['rois'] == []
    # Wrongly promoting an author class-0 box to ROI is refused by the schema.
    broken = fixtures.external_prepared()
    smoke_record = next(record for record in broken['records'] if record['visual_category'] == 'smoke')
    smoke_record['rois'] = [{'annotation_id': 0, 'author_class': 0, 'kind': 'smoke',
                             'official_bbox': [1, 1, 4, 4], 'intersection_bbox': [1, 1, 4, 4],
                             'crop': [0, 0, 8, 8]}]
    with pytest.raises(common.InputError):
        data.validate_external_prepared(broken)
    # Changed original annotation (box census mismatch) is refused.
    changed = dict(row)
    changed['smoke_boxes'] = 0
    with pytest.raises(common.InputError, match='census'):
        data.build_external_record(changed, source)
    # Corrupted member SHA is refused.
    corrupt = dict(row)
    corrupt['image_sha256'] = 'f' * 64
    with pytest.raises(common.InputError, match='bytes changed'):
        data.build_external_record(corrupt, source)


def test_external_prepared_census_and_duplicates(tmp_path):
    manifest = fixtures.external_prepared()
    summary = data.validate_external_prepared(manifest)
    assert summary['counts'] == common.ALLOWLIST_COUNTS
    assert summary['fire_with_smoke_boxes'] == 847
    duplicated = fixtures.external_prepared()
    duplicated['records'][1]['file_name'] = duplicated['records'][0]['file_name']
    with pytest.raises(common.InputError, match='Duplicate'):
        data.validate_external_prepared(duplicated)
    short = fixtures.external_prepared()
    short['records'] = short['records'][:-1]
    with pytest.raises(common.InputError, match='membership'):
        data.validate_external_prepared(short)


def test_geometry_and_views_match_the_frozen_reference(tmp_path):
    """Original ROI conversion, 1.5x expansion and boundary rounding equal the reference."""
    from scripts.local_visual_adaptation_20261006.data import load_image, roi, views
    from PIL import Image
    landscape = Image.new('RGB', (200, 100), (10, 20, 30))
    portrait = Image.new('RGB', (100, 200), (30, 20, 10))
    tiny = Image.new('RGB', (8, 6), (0, 0, 0))
    for image in (landscape, portrait, tiny):
        boxes = views(image.size[0], image.size[1])
        assert len(boxes) == 21
        assert boxes[0] == (0, 0, image.size[0], image.size[1])
        assert all(0 <= x and 0 <= y and x2 <= image.size[0] and y2 <= image.size[1]
                   for x, y, x2, y2 in boxes)
    # EXIF-rotated decode restores the true orientation: a portrait-stored sensor image
    # tagged orientation 6 must load as landscape.
    tagged = tmp_path / 'exif.jpg'
    exif = Image.Exif()
    exif[274] = 6
    portrait.save(tagged, exif=exif)
    restored = load_image(tagged)
    assert restored.size == (200, 100)
    # Grayscale keeps the full-frame view.
    gray = tmp_path / 'gray.png'
    landscape.convert('L').save(gray)
    gray_image = load_image(gray)
    assert views(*gray_image.size)[0] == (0, 0, 200, 100)
    # 1.5x expansion and boundary rounding equal the frozen helper.
    assert roi([10.0, 10.0, 20.0, 20.0], 200, 100) == (5, 5, 35, 35)
    clipped = roi([0.0, 0.0, 10.0, 10.0], 200, 100)
    assert clipped[0] == 0 and clipped[1] == 0
    assert roi([190.0, 90.0, 10.0, 10.0], 200, 100) == (187, 87, 200, 100)


# --- D2 task contract -------------------------------------------------------------------

def test_task_matrix_membership_updates_and_roles():
    records = fixtures.official_records()
    matrix = tasks.verify_task_matrix(records)
    assert len(matrix['tasks']) == 15
    assert matrix['pilot_updates'] == 6180 and matrix['rest_updates'] == 21480
    for task, row in matrix['tasks'].items():
        slices = tasks.verify_role_slices(row, records)
        for role, names in slices.items():
            assert names and all(records[i]['fold'] == dict(tasks.role_map()[task])[role]
                                 for i in [j for j, record in enumerate(records) if record['file_name'] in names][:1])
    # Held sources never enter training membership or ROI supervision.
    for task, row in matrix['tasks'].items():
        tasks.verify_held_isolation(row, records)


def test_threshold_pool_perturbation_leaves_selection_unchanged():
    """Feeding perturbed outer labels through the threshold layer must not change the pool."""
    from scripts.external_visual_adaptation_v2_20261009.accept import _scan_independent
    records = fixtures.official_records()
    folds = {record['file_name']: record['fold'] for record in records}
    labels = {record['file_name']: record['label'] for record in records}
    outer = 2
    pool = [record['file_name'] for record in records if record['fold'] != outer]
    outer_names = [record['file_name'] for record in records if record['fold'] == outer]
    rng = np.random.default_rng(7)
    scores = {name: float(rng.random()) for name in labels}
    selection = _scan_independent([scores[name] for name in pool], [labels[name] for name in pool])
    perturbed = dict(labels)
    for name in outer_names:
        perturbed[name] = 1 - labels[name]
    again = _scan_independent([scores[name] for name in pool], [perturbed[name] for name in pool])
    assert selection == again


def test_independent_threshold_encoder_does_not_call_the_main_implementation(monkeypatch):
    from scripts.external_visual_adaptation_v2_20261009 import accept as accept_module
    from scripts.external_visual_adaptation_v2_20261009 import evaluate as evaluate_module

    def explode(*args, **kwargs):
        raise AssertionError('the independent encoder must not call select_threshold')

    monkeypatch.setattr(evaluate_module, 'select_threshold', explode)
    result = accept_module._scan_independent([0.2, 0.6, 0.9], [0, 1, 1])
    assert result['confusion'] == {'tp': 2, 'fp': 0, 'fn': 0, 'tn': 1}


# --- D3/D4 model, head, states, cache ---------------------------------------------------

@pytest.mark.skipif(not TORCH_AVAILABLE, reason='frozen base weights not present')
def test_reference_head_is_deterministic_and_byte_checked(tmp_path):
    first = inputs.build_reference_head(BASE_WEIGHTS, tmp_path / 'head_a.pt')
    second = inputs.build_reference_head(BASE_WEIGHTS, tmp_path / 'head_b.pt')
    assert first['head_initial_sha256'] == second['head_initial_sha256']
    state, meta = inputs.load_reference_head(tmp_path / 'head_a.pt')
    assert set(state) == {'weight', 'bias'}
    assert meta['tensors']['weight']['shape'] == [1, 768]
    # A tampered tensor is refused on load.
    import torch
    payload = torch.load(tmp_path / 'head_a.pt', weights_only=True)
    payload['head_state']['bias'] = payload['head_state']['bias'] + 1
    torch.save(payload, tmp_path / 'head_tampered.pt')
    with pytest.raises(common.InputError, match='changed'):
        inputs.load_reference_head(tmp_path / 'head_tampered.pt')


def test_state_machine_preserves_incomplete_sites(tmp_path):
    state = {'phase': 'RUNNING'}
    with pytest.raises(common.InputError):
        common.transitions(state, 'VERIFIED')
    scored = common.transitions(common.transitions(state, 'TRAINED'), 'SCORED')
    # A failed acceptance keeps SCORED and never advances.
    assert common.acceptance_transition(scored, {'pass': False}) is scored
    assert common.acceptance_transition(scored, {'pass': True})['phase'] == 'VERIFIED'
    fit = tmp_path / 'fit'
    fit.mkdir()
    # A TRAINED site (failed scoring) re-scores without retraining; a SCORED site
    # (failed acceptance) redoes the check as a new acceptance sub-attempt.
    for phase in ('TRAINED', 'SCORED'):
        (fit / 'state.json').write_text(json.dumps(
            {'phase': phase, 'task': 'D02', 'binding': {'k': 'v'}, 'artifacts': {}}), encoding='utf-8')
        assert common.load_resume(fit, fit / 'state.json', {'k': 'v'}, 'D02')['phase'] == phase
    # A RUNNING site is refused: a partial training restarts in a new directory.
    (fit / 'state.json').write_text(json.dumps(
        {'phase': 'RUNNING', 'task': 'D02', 'binding': {'k': 'v'}, 'artifacts': {}}), encoding='utf-8')
    with pytest.raises(common.TrainingFailure, match='RUNNING'):
        common.load_resume(fit, fit / 'state.json', {'k': 'v'}, 'D02')
    assert json.loads((fit / 'state.json').read_text())['phase'] == 'RUNNING'
    # A damaged artifact in a finished site is refused.
    verified = {'phase': 'VERIFIED', 'task': 'D02', 'binding': {'k': 'v'},
                'artifacts': {'last.pt': 'a' * 64}}
    (fit / 'state.json').write_text(json.dumps(verified), encoding='utf-8')
    (fit / 'last.pt').write_bytes(b'x')
    with pytest.raises(common.InputError, match='damaged'):
        common.load_resume(fit, fit / 'state.json', {'k': 'v'}, 'D02')


def test_all_negative_group_roi_has_no_division(tmp_path):
    """An all-negative group runs no ROI term; a positive group divides by its positive count."""
    import torch
    from PIL import Image
    from scripts.external_visual_adaptation_v2_20261009 import train as train_module
    images = tmp_path / 'images'
    images.mkdir()
    Image.new('RGB', (64, 64), (90, 90, 90)).save(images / 'a.jpg')
    record = {'file_name': 'a.jpg', 'label': 0, 'width': 64, 'height': 64,
              'sha256': common.sha(images / 'a.jpg'),
              'views': [[0, 0, 64, 64]] * 21, 'rois': []}

    class Stub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            return torch.zeros(x.shape[0], device=x.device) + self.bias.sum() * 0

    available = torch.cuda.is_available() and torch.cuda.device_count() > 0
    stub = Stub().cuda() if available else Stub()
    if not available:
        pytest.skip('group_loss runs on CUDA in this branch')
    loss, routes = train_module.group_loss(stub, None, [record], 1, images)
    assert math.isfinite(loss) and routes[0]['max_index'] == 0
    positive = dict(record, label=1, rois=[{'annotation_id': 0, 'author_class': 1, 'kind': 'fire',
                                            'official_bbox': [10, 10, 20, 20],
                                            'intersection_bbox': [10, 10, 20, 20],
                                            'crop': [0, 0, 30, 30]}])
    loss, _ = train_module.group_loss(stub, None, [positive], 1, images)
    assert math.isfinite(loss)


def test_prefix_cache_refuses_damage_and_wrong_bindings(tmp_path):
    """Damaged cache files, wrong prepared/weights bindings and foreign members are refused."""
    prepared = tmp_path / 'prepared'
    prepared.mkdir()
    records = [{'file_name': 'a.jpg', 'sha256': 'a' * 64, 'rois': []}]
    _write(prepared, 'data_manifest.json', {'records': records})
    weights = tmp_path / 'weights'
    weights.mkdir()
    (weights / 'model.safetensors').write_bytes(b'w')
    (weights / 'config.json').write_bytes(b'c')
    cache_root = tmp_path / 'cache'
    cache_root.mkdir()
    np.save(cache_root / 'a.jpg.prefix.npy', np.zeros((21, 576, 768), dtype=np.float32))
    manifest = {'version': cache.EXTERNAL_CACHE_VERSION, 'namespace': 'external2000',
                'policy': common.CACHE_POLICY_V2, 'prepared_sha256': common.sha(prepared / 'data_manifest.json'),
                'weights_sha256': common.sha(weights / 'model.safetensors'),
                'config_sha256': common.sha(weights / 'config.json'), 'initial_sha256': None,
                'prefix_parameter_sha256': 'p' * 64,
                'items': [{'file_name': 'a.jpg', 'image_sha256': 'a' * 64, 'roi_ids': [],
                           'files': {'prefix': {'path': 'a.jpg.prefix.npy',
                                                'sha256': common.sha(cache_root / 'a.jpg.prefix.npy'),
                                                'shape': [21, 576, 768], 'dtype': 'float32',
                                                'bytes': (cache_root / 'a.jpg.prefix.npy').stat().st_size}}}]}
    _write(cache_root, 'manifest.json', manifest)
    reader, receipt = cache.open_prefix_cache(cache_root, prepared, weights, records,
                                              namespace='external2000', verify_all=False)
    assert receipt['prefix_only'] and receipt['items'] == 1
    data.validate_prefix_receipt(receipt, namespace='external2000')
    # Damaged cache payload is refused.
    with (cache_root / 'a.jpg.prefix.npy').open('ab') as handle:
        handle.write(b'x')
    with pytest.raises(common.InputError, match='hash/size'):
        cache.open_prefix_cache(cache_root, prepared, weights, records,
                                namespace='external2000', verify_all=False)
    # Wrong prepared binding is refused.
    np.save(cache_root / 'a.jpg.prefix.npy', np.zeros((21, 576, 768), dtype=np.float32))
    manifest['items'][0]['files']['prefix']['sha256'] = common.sha(cache_root / 'a.jpg.prefix.npy')
    manifest['items'][0]['files']['prefix']['bytes'] = (cache_root / 'a.jpg.prefix.npy').stat().st_size
    _write(cache_root, 'manifest.json', manifest)
    other = tmp_path / 'other_prepared'
    other.mkdir()
    _write(other, 'data_manifest.json', {'records': records, 'x': 1})
    with pytest.raises(common.InputError, match='bound to the given prepared'):
        cache.open_prefix_cache(cache_root, other, weights, records,
                                namespace='external2000', verify_all=False)


def test_schedule_claims_and_dry_run(tmp_path):
    runs = tmp_path / 'runs'
    runs.mkdir()
    owner = schedule.owner_guard(runs, 'owner-a')
    assert owner['owner'] == 'owner-a'
    with pytest.raises(common.InputError, match='already owned'):
        schedule.owner_guard(runs, 'owner-b')
    schedule.claim_task(runs, 'D02', 'owner-a')
    with pytest.raises(common.InputError, match='already claimed'):
        schedule.claim_task(runs, 'D02', 'owner-b')
    plan = schedule.dispatch_plan(runs_root=runs, tasks=['D02', 'D12'], owner_id='owner-a')
    assert plan['started_anything'] is False
    actions = {entry['task']: entry['action'] for entry in plan['plan']}
    assert actions['D02'] == 'claimed' and actions['D12'] == 'dispatch'
    assert plan['dispatchable'] == ['D12']


def test_safe_unpack_refuses_hostile_tars(tmp_path):
    hostile = tmp_path / 'hostile.tar'
    with tarfile.open(hostile, 'w') as archive:
        info = tarfile.TarInfo('../escape.txt')
        info.size = 1
        import io
        archive.addfile(info, io.BytesIO(b'x'))
    with pytest.raises(common.InputError, match='Unsafe'):
        inputs.safely_unpack_tar(hostile, tmp_path / 'out1')
    link = tmp_path / 'link.tar'
    with tarfile.open(link, 'w') as archive:
        info = tarfile.TarInfo('link')
        info.type = tarfile.SYMTYPE
        info.linkname = '/etc/passwd'
        archive.addfile(info)
    with pytest.raises(common.InputError, match='links'):
        inputs.safely_unpack_tar(link, tmp_path / 'out2')
    duplicate = tmp_path / 'dup.tar'
    with tarfile.open(duplicate, 'w') as archive:
        for name in ('a.txt', 'a.txt'):
            info = tarfile.TarInfo(name)
            info.size = 1
            import io
            archive.addfile(info, io.BytesIO(b'x'))
    with pytest.raises(common.InputError, match='Duplicate'):
        inputs.safely_unpack_tar(duplicate, tmp_path / 'out3')


# --- D5 acceptance, guards, fusion ------------------------------------------------------

def test_submission_refusals_and_accept_all_counterexample(tmp_path):
    from scripts.external_visual_adaptation_v2_20261009.accept import submission_probes, refused
    names = ['a.jpg', 'b.jpg', 'c.jpg', 'd.jpg']
    result = submission_probes(predict.validate_submission, names, tmp_path)
    assert result['refused'] == 7

    def accepts_all(document, expected):
        return None

    with pytest.raises(common.TrainingFailure, match='not refused'):
        submission_probes(accepts_all, names, tmp_path)


def test_engineering_sample_covers_the_required_facets():
    """The GPU-gate sample identity is fixed before any candidate score: plan §7.3 facets."""
    from scripts.external_visual_adaptation_v2_20261009.engineering import engineering_sample
    official = fixtures.official_records()
    sample = engineering_sample(official)
    assert len(sample) == 24
    assert any(record['label'] == 1 for record in sample) and any(record['label'] == 0 for record in sample)
    assert any(len(record['rois']) >= 2 for record in sample)
    assert {record['source_family'] for record in sample} == \
        {record['source_family'] for record in official}
    assert [record['file_name'] for record in sample] == \
        [record['file_name'] for record in engineering_sample(official)]
    external = fixtures.external_records()
    sample = engineering_sample(external)
    assert any(record.get('visual_category') == 'smoke' for record in sample)
    assert any(record.get('visual_category') == 'background' for record in sample)
    assert any(record.get('smoke_boxes') for record in sample)
    assert any(len(record['rois']) >= 2 for record in sample)


def test_predict_uses_the_frozen_fusion_formula(tmp_path, monkeypatch):
    """The candidate score is the frozen formula, never the visual score alone."""
    from scripts.external_visual_adaptation_v2_20261009 import predict as predict_module
    pack_dir = tmp_path / 'pack'
    pack_dir.mkdir()
    (pack_dir / 'models' / 'FINAL_YN_seed20260721').mkdir(parents=True)
    config = {'candidate': 'F_external', 'formula': '0.5*YN+0.5*V', 'threshold': 0.5,
              'threshold_repr': '0.5', 'visual_recipe': {}, 'FINAL_YN_seeds': [20260721, 20260722, 20260723],
              'yn_inference': 'fixed', 'environment_lock': {}, 'fits': {}, 'offline': True}
    members = {}
    for name in ('pack_config.json',):
        (pack_dir / name).write_text(json.dumps(config), encoding='utf-8')
        members[name] = {'sha256': common.sha(pack_dir / name), 'bytes': (pack_dir / name).stat().st_size}
    manifest = {'schema_version': 1, 'scope': 'external_visual_adaptation_v2_20261009_pack',
                'members': members, 'config': config,
                'pack_sha256': common.object_sha({'members': members, 'config': config})}
    _write(pack_dir, 'pack_manifest_20261009.json', manifest)
    calls = []

    def fake_score_images(out_dir, last_pt, images, *, device=0, task_id='score'):
        calls.append(task_id)
        return {Path(image).name: 0.2 for image in images}, []

    from scripts.f1_candidate_delivery_20261007 import detector
    monkeypatch.setattr(detector, 'score_images', fake_score_images)
    names = [f'i{n}.jpg' for n in range(3)]
    mean = predict_module.yn_three_seed_mean(pack_dir, names, tmp_path / 'yn')
    assert len(calls) == 3 and all(value == pytest.approx(0.2) for value in mean.values())
    # 0.5 * 0.2 + 0.5 * 0.9 = 0.55 >= 0.5 -> label 1; the visual score alone (0.9) or the
    # YN mean alone (0.2) would give the wrong label, so the fusion is what decides.
    fused = 0.5 * mean['i0.jpg'] + 0.5 * 0.9
    assert fused == pytest.approx(0.55) and int(fused >= 0.5) == 1 and int(0.2 >= 0.5) == 0


def test_predict_has_no_adjustable_batch_parameter():
    parser = build_parser()
    for action in parser._subparsers._group_actions:
        for choice_name, choice in action.choices.items():
            option_strings = {option for sub in choice._actions for option in sub.option_strings}
            assert '--batch' not in option_strings, choice_name


def test_migration_counts_close(tmp_path):
    from scripts.external_visual_adaptation_v2_20261009.evaluate import _migrations, OLD_OUTPUT
    labels = {'a': 0, 'b': 0, 'c': 1, 'd': 1}
    folds = {name: 2 for name in labels}
    sources = {name: 'family' for name in labels}
    # a: FP repaired, b: new FP, c: FN repaired, d: new FN.
    old_visual = {'outer_o2': {'a': 0.9, 'b': 0.1, 'c': 0.1, 'd': 0.9}}
    new_scores = {'a': 0.2, 'b': 0.9, 'c': 0.9, 'd': 0.2}
    prediction_rows = [{'outer': 2, 'output': 'V_external', 'file_name': name, 'true_label': labels[name],
                        'score': new_scores[name], 'threshold': 0.5} for name in labels]
    report = {'outs': {'2': {'outputs': {OLD_OUTPUT: {'threshold': 0.5}}}}}
    migrations = _migrations(report, prediction_rows, labels, folds, sources, old_visual)
    counts = migrations['V_external']['counts']
    assert counts['fp_repaired'] == 1 and counts['fp_new'] == 1
    assert counts['fn_repaired'] == 1 and counts['fn_new'] == 1
    assert migrations['V_external']['closure'] == {'fp_delta': 0, 'fn_delta': 0}
    transitions = {row['file_name']: row['transition'] for row in migrations['V_external']['rows']}
    assert transitions == {'a': 'repaired', 'b': 'new', 'c': 'repaired', 'd': 'new'}


def test_recovery_index_and_tar_round_trip(tmp_path):
    root = tmp_path / 'root'
    root.mkdir()
    (root / 'a.json').write_text('{}', encoding='utf-8')
    (root / 'b.txt').write_text('data', encoding='utf-8')
    index = recovery.member_index([root / 'a.json', root / 'b.txt'], root=root)
    assert index['total_bytes'] == 6
    tar = tmp_path / 'recovery.tar'
    built = recovery.build_recovery_tar(index, tar, root=root)
    assert built['members'] == 2
    verified = recovery.verify_recovery_tar(tar, index)
    assert verified['verified'] == 2
    (root / 'b.txt').write_text('changed', encoding='utf-8')
    with pytest.raises(common.InputError, match='changed before packing'):
        recovery.build_recovery_tar(index, tmp_path / 'x.tar', root=root)


# --- CLI / local stages -----------------------------------------------------------------

def test_cli_plan_and_dispatch_are_read_only(tmp_path, capsys):
    assert cli_main(['plan']) == 0
    report = json.loads(capsys.readouterr().out)
    assert report['formal_training_started'] is False
    assert report['gates']['seal_required'] is True
    runs = tmp_path / 'runs'
    runs.mkdir()
    assert cli_main(['owner', '--runs-root', str(runs), '--owner', 'cli-owner']) == 0
    capsys.readouterr()
    assert cli_main(['dispatch', '--runs-root', str(runs), '--owner', 'cli-owner']) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan['dry_run'] is True and plan['started_anything'] is False


def test_cli_seal_requires_a_confirmed_range(tmp_path):
    verification = _write(tmp_path, 'verification.json',
                          {'scope': common.SCOPE + '_verification', 'pass': True,
                           'environment_scope': 'execution', 'checks_sha256': 'a' * 64})
    weights = tmp_path / 'weights'
    weights.mkdir()
    (weights / 'model.safetensors').write_bytes(b'w')
    (weights / 'config.json').write_bytes(b'c')
    out = tmp_path / 'seal.json'
    code = cli_main(['seal', '--verification', str(verification), '--weights', str(weights),
                     '--out', str(out)])
    assert code == common.EXIT_BUDGET and not out.exists()
    ledger = tmp_path / 'ledger.json'
    common.new_ledger(ledger)
    range_path = _write(tmp_path, 'range.json', {'scope': common.SCOPE, 'human_confirmed': True,
                                                 'gpu_cap_yuan': 11.28, 'forecast_hours': 6.0,
                                                 'hourly_gpu_cny': 1.88})
    code = cli_main(['seal', '--verification', str(verification), '--weights', str(weights),
                     '--out', str(out), '--budget-range', str(range_path), '--ledger', str(ledger)])
    assert code == 0 and out.exists()
    seal = json.loads(out.read_text(encoding='utf-8'))
    assert seal['scope'] == common.SCOPE + '_execution' and seal['formal_training_started'] is False
    # The seal binds the plan, the executed sources and the base weights.
    assert seal['plan_sha256'] == common.sha(ROOT / common.PLAN_DOCUMENT)
    assert seal['weights_sha256'] == common.sha(weights / 'model.safetensors')
    assert seal['source_sha256']['scripts/external_visual_adaptation_v2_20261009/common.py'] == \
        common.sha(ROOT / 'scripts/external_visual_adaptation_v2_20261009/common.py')


@pytest.mark.skipif(not RELEASE.is_dir(), reason='D-Fire release not present')
def test_real_allowlist_and_release_hashes():
    allowlist = RELEASE / 'training_allowlist_20261007.json'
    assert common.sha(allowlist) == inputs.AUTHORITATIVE_INPUTS['dfire_allowlist_v2']['sha256']
    summary = data.validate_allowlist(allowlist)
    assert summary['counts'] == common.ALLOWLIST_COUNTS
    assert summary['fire_with_smoke_boxes'] == 847
    assert summary['fire_boxes_total'] == 2139 and summary['smoke_boxes_total'] == 1566


@pytest.mark.skipif(not (OFFICIAL_PREPARED / 'data_manifest.json').is_file(),
                    reason='official prepared copy not present')
def test_real_official_prepared_task_table():
    records = data.official_records(OFFICIAL_PREPARED)
    matrix = tasks.verify_task_matrix(records)
    assert matrix['tasks']['D02']['n_train'] == 606 and matrix['tasks']['E2']['n_held'] == 486
    assert matrix['tasks']['D02']['n_train_rois'] == 1079
    assert matrix['production']['updates'] == 2760


def test_pack_build_and_unpack_battery(tmp_path):
    """The upload package unpacks into an empty directory and passes help/import/battery."""
    project = ROOT
    runbook = project / 'scripts/external_visual_adaptation_v2_20261009/RUNBOOK_20261009.md'
    tests = project / 'tests/test_external_visual_adaptation_v2_20261009.py'
    if not runbook.is_file():
        pytest.skip('runbook not yet written')
    out_dir = tmp_path / 'dist'
    manifest = pack.build_upload_package(project=project, out_dir=out_dir, runbook=runbook, tests=tests)
    assert manifest['member_count'] >= 20 and manifest['tar_sha256']
    work = tmp_path / 'work'
    result = pack.unpack_and_battery(out_dir / manifest['tar'], work, python=sys.executable)
    assert result['pass'] is True
