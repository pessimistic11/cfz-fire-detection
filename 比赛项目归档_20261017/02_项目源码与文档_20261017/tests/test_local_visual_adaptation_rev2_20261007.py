"""rev2 contract tests: resume rules, budget guard, cache bindings, tolerances, thresholds, packing."""
import io
import json
import math
import tarfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from scripts.local_visual_adaptation_rev2_20261007 import common, cache, evaluate, acceptance, pack
from scripts.metric_advancement_execution_20261007 import budget

NOW = datetime(2026, 10, 7, 4, 0, tzinfo=timezone.utc)


def ledger_file(tmp_path, spent_hours=0.0, price='1.45', name='gpu_budget.json'):
    path = tmp_path / name
    budget.new_ledger(path)
    if spent_hours:
        start = NOW - timedelta(hours=spent_hours)
        budget.open_session(path, 'session1', start.isoformat(), price,
                            'user recorded platform billing start', 'platform price observed')
    return path


def authorization(**overrides):
    base = {'scope': common.CONTRACT['scope'], 'human_confirmed': True, 'gpu_cap_yuan': 200,
            'tasks': ['D02', 'D12', 'D23', 'D24', 'E2']}
    base.update(overrides)
    return base


# --- phase machine and resume rules ---

def test_transitions_forward_one_step_only():
    state = {'phase': 'RUNNING'}
    trained = common.transitions(state, 'TRAINED')
    scored = common.transitions(trained, 'SCORED')
    verified = common.transitions(scored, 'VERIFIED')
    assert [trained['phase'], scored['phase'], verified['phase']] == ['TRAINED', 'SCORED', 'VERIFIED']
    for bad in ('SCORED', 'VERIFIED', 'UNKNOWN'):
        with pytest.raises(ValueError):
            common.transitions(state, bad)
    with pytest.raises(ValueError):
        common.transitions(trained, 'TRAINED')
    with pytest.raises(ValueError):
        common.transitions(verified, 'VERIFIED')


def test_running_never_reused_and_verified_reuse_with_hash_guard(tmp_path):
    out = tmp_path / 'fit'
    out.mkdir()
    binding = {'k': 'v'}
    running = {'phase': 'RUNNING', 'task': 'D02', 'arm': 'adapted', 'binding': binding, 'artifacts': {}}
    (out / 'state.json').write_text(json.dumps(running), encoding='utf-8')
    with pytest.raises(RuntimeError, match='Incomplete training'):
        common.load_resume(out, out / 'state.json', binding, 'D02', 'adapted')
    with pytest.raises(ValueError, match='identity'):
        common.load_resume(out, out / 'state.json', {'k': 'other'}, 'D02', 'adapted')
    with pytest.raises(ValueError, match='identity'):
        common.load_resume(out, out / 'state.json', binding, 'D12', 'adapted')
    (out / 'last.pt').write_bytes(b'weights')
    verified = {'phase': 'VERIFIED', 'task': 'D02', 'arm': 'adapted', 'binding': binding,
                'artifacts': {'last.pt': common.sha(out / 'last.pt')}}
    (out / 'state.json').write_text(json.dumps(verified), encoding='utf-8')
    assert common.load_resume(out, out / 'state.json', binding, 'D02', 'adapted')['phase'] == 'VERIFIED'
    (out / 'last.pt').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='damaged'):
        common.load_resume(out, out / 'state.json', binding, 'D02', 'adapted')


def test_trained_scoring_failure_stays_trained_and_scored_failure_stays_scored():
    """Scoring/acceptance failures keep their phase; only a passing acceptance may advance."""
    trained = {'phase': 'TRAINED', 'task': 'D02', 'arm': 'frozen', 'binding': {'k': 'v'}, 'artifacts': {}}
    with pytest.raises(ValueError):
        common.transitions(trained, 'VERIFIED')
    scored = {'phase': 'SCORED', 'task': 'D02', 'arm': 'frozen', 'binding': {'k': 'v'}, 'artifacts': {}}
    assert common.acceptance_transition(scored, {'pass': False, 'error': 'x'}) is scored
    assert common.acceptance_transition(scored, {'error': 'x'}) is scored
    advanced = common.acceptance_transition(scored, {'pass': True, 'phase_eligible': 'VERIFIED'})
    assert advanced['phase'] == 'VERIFIED'
    with pytest.raises(ValueError):
        common.acceptance_transition(trained, {'pass': True})  # 跳级仍被状态机拒绝


def test_updates_and_warmup_schedule_contract():
    assert common.updates(606) == 1520
    assert common.updates(8) == 20
    assert common.updates(9) == 40
    total = common.updates(606)
    warm = max(1, math.ceil(total * 0.05))
    assert common.schedule_factor(0, total) == pytest.approx(1 / warm)
    assert common.schedule_factor(warm - 1, total) == pytest.approx(1.0)
    assert common.schedule_factor(warm, total) == pytest.approx(1.0)
    tail = common.schedule_factor(total - 1, total)
    assert 0 < tail < 1e-3


# --- budget guard ---

def test_authorize_rejects_nonpositive_boolean_nonfinite_and_over_limit(tmp_path):
    led = ledger_file(tmp_path)
    for bad in (True, False, None, '200', float('nan'), float('inf'), -1, 0, 200.5, 200.0001):
        with pytest.raises(ValueError):
            common.authorize(authorization(gpu_cap_yuan=bad), 'D02', 'adapted', ledger=led)
    with pytest.raises(ValueError, match='ledger'):
        common.authorize(authorization(), 'D02', 'adapted', ledger=None)
    with pytest.raises(ValueError):
        common.authorize(authorization(human_confirmed='yes'), 'D02', 'adapted', ledger=led)
    with pytest.raises(ValueError):
        common.authorize(authorization(scope='another_scope'), 'D02', 'adapted', ledger=led)
    with pytest.raises(ValueError, match='authorized range'):
        common.authorize(authorization(), 'D03', 'adapted', ledger=led)
    with pytest.raises(ValueError, match='authorized range'):
        common.authorize(authorization(), 'D02', 'both', ledger=led)
    with pytest.raises(ValueError):
        common.authorize(authorization(), 'D02', 'adapted', ledger=led, forecast_hours=1.0)


def test_authorize_contract_check_without_forecast_uses_ledger_spend(tmp_path):
    led = ledger_file(tmp_path, spent_hours=10.0)
    state = common.authorize(authorization(), 'D02', 'adapted', ledger=led, now=NOW)
    assert state['checked'] == 'ledger_contract'
    assert float(state['spent_gpu_cny']) > 0


def test_authorize_admission_counts_current_session_and_over_cap_refused(tmp_path):
    led = ledger_file(tmp_path, spent_hours=184.0, price='1')
    with pytest.raises(ValueError, match='budget guard'):
        common.authorize(authorization(), 'D02', 'adapted', ledger=led,
                         forecast_hours=1.0, hourly_gpu_cny=1.0, now=NOW)
    ok = ledger_file(tmp_path, spent_hours=10.0, price='1.45', name='ok.json')
    state = common.authorize(authorization(), 'D02', 'adapted', ledger=ok,
                             forecast_hours=1.0, hourly_gpu_cny='1.45', now=NOW)
    assert state['allowed'] is True and float(state['spent_gpu_cny']) > 0


def test_run_budget_state_stops_at_warning_envelope(tmp_path):
    led = ledger_file(tmp_path, spent_hours=171.0, price='1')
    stopped = common.run_budget_state(led, now=NOW)
    assert stopped['stop'] is True and stopped['reason'] == 'BUDGET_WARNING_ENVELOPE_REACHED'
    calm = ledger_file(tmp_path, spent_hours=100.0, price='1', name='calm.json')
    running = common.run_budget_state(calm, now=NOW)
    assert running['stop'] is False and float(running['remaining_to_ceiling_cny']) == pytest.approx(70.0)


# --- runtime lock ---

def fake_lock(**overrides):
    names = ['head.bias', 'head.weight',
             'vision.vision_model.embeddings.patch_embedding.weight',
             'vision.vision_model.post_layernorm.weight']
    names += [f'vision.vision_model.encoder.layers.{layer}.layer_norm1.weight' for layer in range(12)]
    lock = {'python': '3.11.0', 'torch': '2.11.0+cu128', 'transformers': '4.57.6', 'cuda': '12.8',
            'bf16_supported': True, 'matmul_tf32': False, 'cudnn_tf32': False, 'attention': 'eager',
            'attention_dropout': 0.0, 'eval_mode': True, 'parameters': sorted(names),
            'trainable': ['head.bias', 'head.weight']}
    lock.update(overrides)
    return lock


def adapted_lock():
    lock = fake_lock()
    expected = [name for name in lock['parameters']
                if name in ('head.bias', 'head.weight')
                or '.encoder.layers.10.' in name or '.encoder.layers.11.' in name]
    return fake_lock(trainable=sorted(expected))


def test_runtime_lock_accepts_locked_contract_and_rejects_any_deviation():
    assert common.validate_runtime_lock(fake_lock(), 'frozen')
    assert common.validate_runtime_lock(adapted_lock(), 'adapted')
    for field, value in [('python', '3.10.0'), ('torch', '2.10.0+cu128'), ('transformers', '4.57.5'),
                         ('cuda', '12.7'), ('bf16_supported', False), ('matmul_tf32', True),
                         ('cudnn_tf32', True), ('attention', 'sdpa'), ('attention_dropout', 0.1),
                         ('eval_mode', False)]:
        with pytest.raises(ValueError, match='Runtime lock'):
            common.validate_runtime_lock(fake_lock(**{field: value}), 'frozen')
    with pytest.raises(ValueError, match='Runtime lock'):
        common.validate_runtime_lock(fake_lock(trainable=['head.bias']), 'frozen')
    with pytest.raises(ValueError, match='Runtime lock'):
        common.validate_runtime_lock(fake_lock(trainable=['head.bias', 'head.weight',
                                                         'vision.vision_model.encoder.layers.9.layer_norm1.weight']), 'frozen')
    # frozen lock must not pass as adapted (extra block trainables required)
    with pytest.raises(ValueError, match='Runtime lock'):
        common.validate_runtime_lock(fake_lock(), 'adapted')


# --- cache bindings, corruption, membership escapes ---

def expected_cache(**overrides):
    base = {'prepared_sha256': 'p', 'weights_sha256': 'w', 'config_sha256': 'c', 'initial_sha256': None,
            'source_sha256': {'a': 'b'}, 'environment': {'e': 1}}
    base.update(overrides)
    return base


def build_cache(tmp_path):
    root = tmp_path / 'cache'
    root.mkdir()
    arrays = {'prefix': np.zeros((21, 576, 768), dtype=np.float32),
              'select_features': np.full((21, 768), 0.5, dtype=np.float32),
              'single_features': np.full((21, 768), 0.25, dtype=np.float32),
              'roi_features': np.full((1, 768), 0.75, dtype=np.float32)}
    files = {}
    for kind, value in arrays.items():
        name = f'img.jpg.{kind}.npy'
        np.save(root / name, value, allow_pickle=False)
        files[kind] = {'path': name, 'sha256': cache.sha(root / name), 'shape': list(value.shape),
                       'dtype': 'float32', 'bytes': (root / name).stat().st_size}
    manifest = {'version': 'rev2_20261007', 'policy': common.CONTRACT['cache_policy'],
                **expected_cache(), 'prefix_parameter_sha256': 'prefix',
                'items': [{'file_name': 'img.jpg', 'image_sha256': 'imgsha', 'roi_ids': [7], 'files': files}],
                'complete_official': False, 'roi_access_policy': 'probe'}
    (root / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    return root


def record(label=1, roi_id=7):
    return {'file_name': 'img.jpg', 'sha256': 'imgsha', 'label': label, 'rois': [{'annotation_id': roi_id}]}


def test_cache_binding_mismatch_is_refused_for_every_parent_key(tmp_path):
    root = build_cache(tmp_path)
    assert cache.CacheReader(root, None, None, None, expected=expected_cache()).array(record(), 'single_features').shape == (21, 768)
    for key, value in [('prepared_sha256', 'other'), ('weights_sha256', 'other'), ('config_sha256', 'other'),
                       ('initial_sha256', 'initial'), ('source_sha256', {'a': 'c'}), ('environment', {'e': 2})]:
        with pytest.raises(ValueError, match='mismatch'):
            cache.CacheReader(root, None, None, None, expected=expected_cache(**{key: value}))


def test_cache_corruption_and_membership_escapes_refused(tmp_path):
    root = build_cache(tmp_path)
    reader = cache.CacheReader(root, None, None, None, expected=expected_cache())
    with pytest.raises(ValueError, match='dependency'):
        reader.array(record(roi_id=8), 'single_features')
    with pytest.raises(ValueError, match='gradients'):
        reader.training_feature(record(), 0, {'other.jpg'})
    with pytest.raises(ValueError, match='positive training'):
        reader.training_roi(record(label=0), 0, {'img.jpg'})
    with pytest.raises(ValueError, match='positive training'):
        reader.training_roi(record(), 0, {'other.jpg'})
    np.save(root / 'img.jpg.single_features.npy', np.zeros((21, 768), dtype=np.float32), allow_pickle=False)
    fresh = cache.CacheReader(root, None, None, None, expected=expected_cache())
    with pytest.raises(ValueError, match='Corrupt'):
        fresh.array(record(), 'single_features')
    for value in ('../x', 'a/../../x', '/abs/x', 'C:/abs/x'):
        with pytest.raises(ValueError):
            common.safe_member(tmp_path, value)
    assert common.safe_member(tmp_path, 'a/b.npy') == (tmp_path / 'a/b.npy').resolve()


# --- step rows: partial final batch, zero-positive groups, schedule integrity ---

def step_rows(n_train, arm='frozen'):
    per_epoch = (n_train + 7) // 8
    total = per_epoch * 20
    warm = max(1, math.ceil(total * .05))
    rows = []
    for zero in range(total):
        n = n_train % 8 if (zero + 1) % per_epoch == 0 and n_train % 8 else 8
        factor = (zero + 1) / warm if zero < warm else (1 + math.cos(math.pi * (zero - warm) / max(1, total - warm))) / 2
        rows.append({'epoch': zero // per_epoch + 1, 'step': zero + 1, 'images': n,
                     'positives': max(0, min(n, n // 2)), 'head_lr': .001 * factor,
                     'backbone_lr': (.00001 * factor if arm == 'adapted' else 0.),
                     'loss': 1.0, 'grad_norm': 1.0, 'seconds': 0.5 + zero})
    return rows


def test_step_rows_partial_last_batch_zero_positive_and_schedule():
    n_train = 606
    rows = step_rows(n_train)
    acceptance.validate_step_rows(rows, n_train, 'frozen')
    assert rows[-1]['images'] == n_train % 8 == 6  # 末批次不足 8 图
    rows[3]['positives'] = 0  # 零正图 batch 合法
    acceptance.validate_step_rows(rows, n_train, 'frozen')
    rows[3]['positives'] = int(rows[3]['images']) + 1
    with pytest.raises(ValueError, match='group count'):
        acceptance.validate_step_rows(rows, n_train, 'frozen')
    rows[3]['positives'] = 1
    bad = [dict(row) for row in rows]
    bad[-1]['images'] = 8
    with pytest.raises(ValueError, match='group count'):
        acceptance.validate_step_rows(bad, n_train, 'frozen')
    for mutate, match in ((lambda r: r.pop(), 'Missing'),
                          (lambda r: r.__setitem__(5, {**r[5], 'step': 7}), 'Missing'),
                          (lambda r: r.__setitem__(0, {**r[0], 'head_lr': .002}), 'schedule'),
                          (lambda r: r.__setitem__(9, {**r[9], 'seconds': 0.1}), 'measurement')):
        bad = [dict(row) for row in rows]
        mutate(bad)
        with pytest.raises(ValueError, match=match):
            acceptance.validate_step_rows(bad, n_train, 'frozen')


def test_step_rows_adapted_backbone_lr_required():
    rows = step_rows(277, 'adapted')
    acceptance.validate_step_rows(rows, 277, 'adapted')
    with pytest.raises(ValueError, match='schedule'):
        acceptance.validate_step_rows(rows, 277, 'frozen')


# --- evaluation math ---

def test_threshold_rule_picks_exact_f1_optimum():
    scores = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
    labels = [0, 0, 0, 1, 0, 1, 1, 1, 1, 0]
    result = evaluate.select_threshold(scores, labels)
    assert result['threshold'] == pytest.approx(0.35)
    assert result['confusion'] == {'tp': 5, 'fp': 2, 'fn': 0, 'tn': 3}
    assert acceptance._scan(scores, labels) == result


def test_stored_score_is_verified_then_used_so_both_paths_share_one_representation():
    logits = [0.0] * 21
    logits[4] = 0.5
    recomputed = 1 / (1 + math.exp(-0.5))
    stored = math.nextafter(recomputed, 1.0)
    row = {'view_logits': logits, 'max_index': 4, 'image_score': stored}
    assert acceptance._sigmoid_checked(row) == stored != recomputed
    drifted = recomputed + 1e-6
    with pytest.raises(ValueError):
        acceptance._sigmoid_checked({**row, 'image_score': drifted})
    with pytest.raises(ValueError):
        acceptance._sigmoid_checked({**row, 'max_index': 5})
    with pytest.raises(ValueError):
        acceptance._sigmoid_checked({**row, 'view_logits': logits[:20]})
    # the plateau midpoint is representation-dependent, so both paths must scan one input
    scores = [0.1, 0.2, 0.3, 0.4]
    labels = [0, 0, 1, 1]
    assert evaluate.select_threshold(scores, labels) == acceptance._scan(scores, labels)
    perturbed = [s + math.ulp(s) for s in scores]
    assert evaluate.select_threshold(scores, labels) != evaluate.select_threshold(perturbed, labels)


def test_candidates_share_one_calibration_rule_and_outer_labels_never_enter_pool():
    main_pool = [(0.2, 1), (0.4, 0), (0.6, 1), (0.8, 0)]
    control_pool = [(0.1, 0), (0.3, 1), (0.5, 0), (0.7, 1)]
    main = evaluate.select_threshold([s for s, _ in main_pool], [y for _, y in main_pool])
    control = evaluate.select_threshold([s for s, _ in control_pool], [y for _, y in control_pool])
    assert main == {'threshold': acceptance._scan([s for s, _ in main_pool], [y for _, y in main_pool])['threshold'],
                    'confusion': acceptance._scan([s for s, _ in main_pool], [y for _, y in main_pool])['confusion']}
    assert control == {'threshold': acceptance._scan([s for s, _ in control_pool], [y for _, y in control_pool])['threshold'],
                       'confusion': acceptance._scan([s for s, _ in control_pool], [y for _, y in control_pool])['confusion']}
    outer_scores = [0.25, 0.75]
    outer_labels = [1, 0]
    flipped = [1 - y for y in outer_labels]
    assert evaluate.select_threshold([s for s, _ in main_pool], [y for _, y in main_pool]) == main
    assert acceptance._auc(outer_scores, outer_labels) != acceptance._auc(outer_scores, flipped)


def test_metrics_and_auc_small_cases():
    confusion = {'tp': 2, 'fp': 1, 'fn': 1, 'tn': 2}
    measured = acceptance._metrics(confusion)
    assert measured['f1'] == pytest.approx(2 / 3) and measured['recall'] == pytest.approx(2 / 3)
    assert measured['precision'] == pytest.approx(2 / 3) and measured['specificity'] == pytest.approx(2 / 3)
    assert acceptance._auc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == pytest.approx(0.75)
    assert acceptance._auc([0.1, 0.2], [0, 0]) is None
    assert evaluate.roc_auc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == pytest.approx(0.75)
    assert evaluate.metrics(confusion) == measured == evaluate.metrics({'tp': 2, 'fp': 1, 'fn': 1, 'tn': 2})


def test_role_map_directed_inner_and_outer_roles():
    manifest = {'tasks': [{'task': 'E2', 'excluded_folds': [2]},
                          {'task': 'D02', 'excluded_folds': [0, 2]},
                          {'task': 'D34', 'excluded_folds': [3, 4]}]}
    mapping = evaluate.role_map(manifest)
    assert mapping['E2'] == [('outer_o2', 2)]
    assert mapping['D02'] == [('inner_o2_i0', 0), ('inner_o0_i2', 2)]
    assert mapping['D34'] == [('inner_o4_i3', 3), ('inner_o3_i4', 4)]


def test_role_tables_slice_two_fold_fit_and_enforce_exact_union():
    folds = {'a': 0, 'b': 0, 'c': 2, 'd': 2, 'e': 1}
    roles = evaluate.role_map({'tasks': [{'task': 'D02', 'excluded_folds': [0, 2]},
                                         {'task': 'E2', 'excluded_folds': [2]}]})
    raw = {'a': .1, 'b': .2, 'c': .3, 'd': .4}
    tables = evaluate.role_tables(raw, folds, roles, 'D02')
    assert tables == {'inner_o2_i0': {'a': .1, 'b': .2}, 'inner_o0_i2': {'c': .3, 'd': .4}}
    assert evaluate.role_tables({'c': .3, 'd': .4}, folds, roles, 'E2') == {'outer_o2': {'c': .3, 'd': .4}}
    with pytest.raises(ValueError):
        evaluate.role_tables({'a': .1, 'c': .3, 'd': .4}, folds, roles, 'D02')
    with pytest.raises(ValueError):
        evaluate.role_tables({**raw, 'e': .5}, folds, roles, 'D02')
    assert acceptance._role_tables(raw, folds, roles, 'D02') == tables
    with pytest.raises(ValueError):
        acceptance._role_tables({**raw, 'e': .5}, folds, roles, 'D02')


def test_pilot_decision_requires_strict_improvement():
    assert evaluate.pilot_decision(0.9, 0.9, 0.9, 0.9)['decision'] == 'STOP_PILOT'
    assert evaluate.pilot_decision(0.91, 0.9, 0.8, 0.9)['decision'] == 'PILOT_CONTINUE_ELIGIBLE_FOR_REMAINING_20'
    assert evaluate.pilot_decision(0.8, 0.9, 0.95, 0.9)['decision'] == 'PILOT_CONTINUE_ELIGIBLE_FOR_REMAINING_20'
    assert evaluate.pilot_decision(None, 0.9, None, 0.9)['decision'] == 'STOP_PILOT'
    assert evaluate.pilot_decision(1.0, 0.0, 1.0, 0.0)['improved_f1'] is True


# --- packing ---

def test_pack_unpack_roundtrip_hash_and_overwrite_guards(tmp_path):
    (tmp_path / 'src').mkdir()
    payload = tmp_path / 'src' / 'a.py'
    payload.write_bytes(b'code')
    archive = tmp_path / 'p.tar'
    members = [{'path': 'pkg/a.py', 'size_bytes': 4, 'sha256': pack.sha(payload)}]
    with tarfile.open(archive, 'x') as tar:
        tar.add(payload, arcname='pkg/a.py')
    manifest = tmp_path / 'm.json'
    manifest.write_text(json.dumps({'members': members}), encoding='utf-8')
    assert pack.unpack(archive, manifest, pack.sha(archive), tmp_path / 'out') == 1
    with pytest.raises(FileExistsError):
        pack.unpack(archive, manifest, pack.sha(archive), tmp_path / 'out')
    with pytest.raises(ValueError, match='Archive SHA'):
        pack.unpack(archive, manifest, 'bad', tmp_path / 'other')
    manifest.write_text(json.dumps({'members': [dict(members[0], sha256='0' * 64)]}), encoding='utf-8')
    with pytest.raises(ValueError, match='member mismatch'):
        pack.unpack(archive, manifest, pack.sha(archive), tmp_path / 'other2')


def test_pack_rejects_traversal_and_protected_paths(tmp_path):
    archive = tmp_path / 'bad.tar'
    entry = tarfile.TarInfo('../escape')
    entry.size = 1
    with tarfile.open(archive, 'x') as tar:
        tar.addfile(entry, io.BytesIO(b'x'))
    manifest = tmp_path / 'm.json'
    manifest.write_text(json.dumps({'members': [{'path': '../escape', 'size_bytes': 1, 'sha256': 'x'}]}), encoding='utf-8')
    with pytest.raises(ValueError):
        pack.unpack(archive, manifest, pack.sha(archive), tmp_path / 'out')
    for guarded in ('x/private/y.py', 'a/blind/b.py', 'z/.git/c', 'q/lockbox/d', 'w/private/x'):
        with pytest.raises(ValueError):
            pack.guarded(guarded)
    assert pack.guarded('train/images/a.jpg') == Path('train/images/a.jpg')
