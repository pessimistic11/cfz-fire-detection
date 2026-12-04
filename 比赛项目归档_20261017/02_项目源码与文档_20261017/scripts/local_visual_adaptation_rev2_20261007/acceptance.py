"""Independent count, score, parent binding and RGB reload checks; no trainer helpers."""
import argparse
import csv
import json
import math
from fractions import Fraction
from pathlib import Path
import numpy as np
from .common import (CONTRACT, PILOT_TASKS, read, sha, validate_prepared, shared_binding,
                     authorize, runtime_lock, validate_runtime_lock, load_image, preprocess)


def validate_rows(rows, expected):
    names = [row['file_name'] for row in rows]
    if set(names) != set(expected) or len(names) != len(set(names)):
        raise ValueError('Scoring coverage')
    for row in rows:
        values = row['view_logits']
        if len(values) != 21 or not all(math.isfinite(value) for value in values):
            raise ValueError('Nonfinite or missing views')
        maximum = max(range(21), key=lambda index: values[index])
        logit = values[maximum]
        score = 1 / (1 + math.exp(-logit)) if logit >= 0 else math.exp(logit) / (1 + math.exp(logit))
        if maximum != row['max_index'] or not math.isfinite(row['image_score']) or abs(row['image_score'] - score) > 1e-7:
            raise ValueError('First-max sigmoid score mismatch')


def validate_route_audit(audit, train_members):
    if not audit or len(audit) > 24:
        raise ValueError('Route audit sample contract')
    seen = set()
    for row in audit:
        name = row['file_name']
        if name not in train_members or name in seen:
            raise ValueError('Route audit membership')
        seen.add(name)
        if row.get('logit_max_diff', math.inf) > CONTRACT['max_selection_logit_diff']:
            raise ValueError('Route audit tolerance')


def validate_step_rows(rows, n_train, arm):
    per_epoch = (n_train + 7) // 8
    expected_steps = per_epoch * 20
    if len(rows) != expected_steps or [int(row['step']) for row in rows] != list(range(1, expected_steps + 1)):
        raise ValueError('Missing, duplicate or extra optimizer updates')
    total_images = 0
    warm = max(1, math.ceil(expected_steps * .05))
    previous_time = -1.
    for zero, row in enumerate(rows):
        if int(row['epoch']) != zero // per_epoch + 1:
            raise ValueError('Epoch/step correspondence')
        n = int(row['images'])
        expected_n = n_train % 8 if (zero + 1) % per_epoch == 0 and n_train % 8 else 8
        if n != expected_n or not 0 <= int(row['positives']) <= n:
            raise ValueError('Optimizer group count')
        total_images += n
        factor = (zero + 1) / warm if zero < warm else (1 + math.cos(math.pi * (zero - warm) / max(1, expected_steps - warm))) / 2
        if abs(float(row['head_lr']) - .001 * factor) > 1e-14 or abs(float(row['backbone_lr']) - (.00001 * factor if arm == 'adapted' else 0.)) > 1e-14:
            raise ValueError('Learning-rate schedule changed')
        if not all(math.isfinite(float(row[key])) for key in ('loss', 'grad_norm', 'seconds')) or float(row['grad_norm']) < 0 or float(row['seconds']) < previous_time:
            raise ValueError('Invalid optimizer measurement')
        previous_time = float(row['seconds'])
    if total_images != n_train * 20:
        raise ValueError('Training image count')


def accept_fit(project, weights, prepared, cache, fit, initial=None, replay=True):
    fit = Path(fit)
    state = read(fit / 'state.json')
    if state['phase'] not in ('SCORED', 'VERIFIED'):
        raise ValueError('A trained checkpoint alone is not a complete fit')
    manifest = validate_prepared(prepared)
    train = read(fit / 'train_manifest.json')
    task = next(item for item in manifest['tasks'] if item['task'] == state['task'])
    if train['task'] != task or train['arm'] != state['arm'] or train['binding'] != state['binding']:
        raise ValueError('Fit/member binding changed')
    binding = shared_binding(prepared, weights, cache, state['binding']['execution_seal_path'], initial)
    auth_path = state['binding']['authorization_path']
    authorize(read(auth_path), state['task'], state['arm'], ledger=state['binding'].get('budget_ledger_path'))
    binding['authorization_sha256'] = sha(auth_path)
    binding['authorization_path'] = auth_path
    binding['budget_ledger_path'] = state['binding'].get('budget_ledger_path')
    if binding != state['binding']:
        raise ValueError('Independent code/environment/execution/authorization binding changed')
    execution = read(binding['execution_seal_path'])
    if execution.get('pass') is not True or execution.get('scope') != 'rev2_cloud_execution':
        raise ValueError('Execution seal scope')
    for key in ('prepared_sha256', 'weights_sha256', 'config_sha256', 'initial_sha256', 'cache_manifest_sha256', 'source_sha256', 'environment', 'contract'):
        if execution.get(key) != binding[key]:
            raise ValueError('Independent execution seal parent mismatch')
    for name, expected in state['artifacts'].items():
        if sha(fit / name) != expected:
            raise ValueError('Artifact hash mismatch: ' + name)
    actual = {
        'prepared_sha256': sha(Path(prepared) / 'data_manifest.json'),
        'weights_sha256': sha(Path(weights) / 'model.safetensors'),
        'config_sha256': sha(Path(weights) / 'config.json'),
        'initial_sha256': sha(initial) if initial else None,
        'cache_manifest_sha256': sha(Path(cache) / 'manifest.json'),
    }
    if any(state['binding'][key] != value for key, value in actual.items()):
        raise ValueError('Independent parent hash mismatch')
    receipt = read(fit / 'training_receipt.json')
    if receipt['epochs'] != 20 or receipt['optimizer_steps'] != ((task['n_train'] + 7) // 8) * 20 or receipt['last_sha256'] != sha(fit / 'last.pt'):
        raise ValueError('Training receipt mismatch')
    validate_runtime_lock(receipt['runtime_lock'], state['arm'])
    with (fit / 'optimizer_steps.csv').open(encoding='utf-8', newline='') as handle:
        validate_step_rows(list(csv.DictReader(handle)), task['n_train'], state['arm'])
    score = read(fit / state['score_path'])
    if score['last_sha256'] != receipt['last_sha256'] or score['task'] != task['task'] or score['arm'] != state['arm'] or score['source'] != 'original_RGB_reloaded_checkpoint':
        raise ValueError('Reloaded scoring identity')
    expected = {record['file_name']: record for record in manifest['records'] if record['fold'] in task['excluded_folds']}
    validate_rows(score['rows'], expected)
    validate_route_audit(score['route_audit'], set(task['train_members']))
    max_difference = 0.
    if replay:
        import torch
        from .model import HybridClassifier, autocast, set_seed
        set_seed(CONTRACT['seed'])
        model = HybridClassifier(str(weights), state['arm'], initial).cuda()
        model.load_state_dict(torch.load(fit / 'last.pt', weights_only=True, map_location='cpu'), strict=True)
        validate_runtime_lock(runtime_lock(model), state['arm'])
        if model.prefix_identity() != receipt['prefix_parameter_sha256']:
            raise ValueError('Frozen prefix changed')
        cache_manifest = read(Path(cache) / 'manifest.json')
        if cache_manifest['prefix_parameter_sha256'] != receipt['prefix_parameter_sha256']:
            raise ValueError('Initialization/cache/fitted-prefix mismatch')
        for row in score['rows']:
            record = expected[row['file_name']]
            path = Path(project) / 'train/images' / record['file_name']
            if sha(path) != record['sha256']:
                raise ValueError('Replay image changed')
            image = load_image(path)
            logits = []
            with torch.no_grad(), autocast():
                for start in range(0, 21, 8):
                    pixels = torch.from_numpy(np.stack([preprocess(image, box) for box in record['views'][start:start + 8]])).cuda()
                    logits.extend(model(pixels).float().cpu().tolist())
            maximum = max(range(21), key=lambda index: logits[index])
            difference = max(abs(a - b) for a, b in zip(logits, row['view_logits']))
            max_difference = max(max_difference, difference)
            if difference != 0 or maximum != row['max_index']:
                raise ValueError('Independent same-environment RGB reload replay differs')
        del model
        torch.cuda.empty_cache()
    return {'pass': True, 'phase_eligible': 'VERIFIED', 'task': task['task'], 'arm': state['arm'], 'score_count': len(score['rows']), 'rgb_replayed': bool(replay), 'max_rgb_replay_logit_difference': max_difference, 'last_sha256': receipt['last_sha256'], 'binding_sha256': sha(fit / 'train_manifest.json')}


# --- independent evaluation acceptance: no evaluate.py helper is imported. ---

def _sigmoid_checked(row):
    """Verify the stored score is the max-view sigmoid, then return the stored value.

    The scan below compares thresholds exactly, so it must consume the same number the
    training run wrote (float32 torch sigmoid). Returning the float64 recomputation instead
    shifts the plateau midpoint by ~4e-8 and makes exact equality unachievable.
    """
    values = row['view_logits']
    if len(values) != 21 or not all(math.isfinite(value) for value in values):
        raise ValueError('Nonfinite or missing views')
    maximum = max(range(21), key=lambda index: values[index])
    logit = values[maximum]
    score = 1 / (1 + math.exp(-logit)) if logit >= 0 else math.exp(logit) / (1 + math.exp(logit))
    if maximum != row['max_index'] or not math.isfinite(row['image_score']) or abs(row['image_score'] - score) > 1e-7:
        raise ValueError('Independent score recomputation mismatch')
    return float(row['image_score'])


def _role_tables(raw, folds, roles, task_id):
    """Independent copy of the per-role fold slicing; a D fit covers two folds in one artifact."""
    covered = set()
    tables = {}
    for role, fold in roles[task_id]:
        expected = {name for name, value in folds.items() if value == fold}
        covered |= expected
        if not expected <= set(raw):
            raise ValueError(f'{task_id} scored membership misses fold {fold}')
        tables[role] = {name: raw[name] for name in expected}
    if set(raw) != covered:
        raise ValueError(f'{task_id} scored membership is not exactly the excluded folds')
    return tables


def _scan(scores, labels):
    unique = sorted(set(float(value) for value in scores))
    if not unique:
        raise ValueError('Empty pool')
    candidates = [(unique[0] / 2, unique[0])]
    for low, high in zip(unique[:-1], unique[1:]):
        middle = (low + high) / 2
        candidates.append((middle if middle > low else high, high - low))
    last = unique[-1]
    top = (last + 1) / 2
    candidates.append((top if top > last else math.nextafter(last, math.inf), 1 - last))
    ordered = sorted((float(s), int(y)) for s, y in zip(scores, labels))
    best = None
    for threshold, width in candidates:
        tp = fp = fn = 0
        for score, label in ordered:
            predicted = score >= threshold
            if label:
                tp += predicted
                fn += not predicted
            else:
                fp += predicted
        key = (Fraction(2 * tp, max(1, 2 * tp + fp + fn)), Fraction(tp, max(1, tp + fn)), width, -threshold)
        if best is None or key > best[0]:
            best = (key, threshold, {'tp': tp, 'fp': fp, 'fn': fn, 'tn': len(ordered) - tp - fp - fn})
    return {'threshold': best[1], 'confusion': best[2]}


def _auc(scores, labels):
    positive = [s for s, y in zip(scores, labels) if y]
    negative = [s for s, y in zip(scores, labels) if not y]
    if not positive or not negative:
        return None
    ordered = sorted((s, y) for s, y in zip(scores, labels))
    ranks = {}
    index = 0
    while index < len(ordered):
        end = index
        while end + 1 < len(ordered) and ordered[end + 1][0] == ordered[index][0]:
            end += 1
        ranks[ordered[index][0]] = (index + end) / 2 + 1
        index = end + 1
    rank_sum = sum(ranks[s] for s, y in zip(scores, labels) if y)
    return (rank_sum - len(positive) * (len(positive) + 1) / 2) / (len(positive) * len(negative))


def _metrics(confusion):
    tp, fp, fn, tn = (confusion[key] for key in ('tp', 'fp', 'fn', 'tn'))
    n = tp + fp + fn + tn
    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn, 'n': n,
            'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            'recall': tp / (tp + fn) if tp + fn else None,
            'precision': tp / (tp + fp) if tp + fp else None,
            'specificity': tn / (fp + tn) if fp + tn else None}


def accept_eval(prepared, fits_root, yn_root, eval_dir, *, pilot=False):
    """Recompute fusion, pooled thresholds, outer confusion and the pilot gate from raw files."""
    eval_dir = Path(eval_dir)
    report = read(eval_dir / 'eval_20261007.json')
    if report.get('pilot') is not bool(pilot):
        raise ValueError('Evaluation pilot flag mismatch')
    manifest = validate_prepared(prepared)
    labels = {record['file_name']: record['label'] for record in manifest['records']}
    folds = {record['file_name']: record['fold'] for record in manifest['records']}
    roles = {}
    for task in manifest['tasks']:
        excluded = sorted(task['excluded_folds'])
        if len(excluded) == 1:
            roles[task['task']] = [(f'outer_o{excluded[0]}', excluded[0])]
        else:
            roles[task['task']] = [(f'inner_o{excluded[1]}_i{excluded[0]}', excluded[0]),
                                   (f'inner_o{excluded[0]}_i{excluded[1]}', excluded[1])]
    task_ids = list(PILOT_TASKS) if pilot else [task['task'] for task in manifest['tasks']]
    expected_roles = {role for task in task_ids for role, _ in roles[task]}
    yn = {}
    for role in sorted(expected_roles):
        path = Path(yn_root) / f'YN_{role}.csv'
        meta = read(path.with_suffix('.meta.json'))
        if meta.get('csv_sha256') != sha(path):
            raise ValueError('YN role meta does not bind its CSV')
        with path.open(encoding='utf-8-sig', newline='') as handle:
            rows = list(csv.DictReader(handle))
        values = {}
        for row in rows:
            if row['file_name'] in values or not math.isfinite(float(row['score'])):
                raise ValueError('YN score member contract')
            values[row['file_name']] = float(row['score'])
        yn[role] = values
    visual = {'adapted': {}, 'frozen': {}}
    checks = 0
    for task in task_ids:
        for arm in ('adapted', 'frozen'):
            fit = Path(fits_root) / f'{task}_{arm}'
            state = read(fit / 'state.json')
            if state.get('phase') != 'VERIFIED' or state.get('task') != task or state.get('arm') != arm:
                raise ValueError('Only VERIFIED fits enter evaluation')
            accepted = sorted(path.name for path in fit.glob('acceptance_attempt*.json'))
            if not accepted or read(fit / accepted[-1]).get('pass') is not True:
                raise ValueError('Final acceptance attempt must pass')
            score = read(fit / state['score_path'])
            if score.get('last_sha256') is None or score.get('source') != 'original_RGB_reloaded_checkpoint':
                raise ValueError('Scoring artifact identity')
            table = {row['file_name']: _sigmoid_checked(row) for row in score['rows']}
            for role, names in _role_tables(table, folds, roles, task).items():
                visual[arm][role] = names
            checks += 1
    full_outers = []
    for outer in range(5):
        inner = [f'inner_o{outer}_i{inner}' for inner in range(5) if inner != outer]
        if all(role in visual['adapted'] and role in visual['frozen'] for role in inner) and f'outer_o{outer}' in visual['adapted']:
            full_outers.append(outer)
    if report.get('evaluated_outers') != full_outers:
        raise ValueError('Evaluated outer coverage mismatch')

    def value(arm, candidate, role, name):
        if candidate == 'main':
            return (yn[role][name] + visual['adapted'][role][name]) / 2
        if candidate == 'control':
            return (yn[role][name] + visual['frozen'][role][name]) / 2
        if candidate == 'visual_only':
            return visual['adapted'][role][name]
        if candidate == 'yn_only':
            return yn[role][name]
        raise ValueError('Unknown candidate')

    arm_candidates = {'adapted': ('main', 'visual_only', 'yn_only'), 'frozen': ('control', 'yn_only')}
    prediction_rows = {}
    for outer in full_outers:
        inner = [f'inner_o{outer}_i{inner}' for inner in range(5) if inner != outer]
        outer_role = f'outer_o{outer}'
        names = sorted(visual['adapted'][outer_role])
        entry = report['outs'].get(str(outer))
        if entry is None or entry.get('pool_size') != 1100 - sum(1 for value in folds.values() if value == outer):
            raise ValueError('Pool size contract')
        for arm in ('adapted', 'frozen'):
            for candidate in arm_candidates[arm]:
                pool_names = [name for role in inner for name in sorted(visual[arm][role])]
                if any(folds[name] == outer for name in pool_names) or any(folds[name] != outer for name in names):
                    raise ValueError('Outer fold leaked into the threshold pool')
                pool_scores = [value(arm, candidate, role, name) for role in inner for name in sorted(visual[arm][role])]
                pool_labels = [labels[name] for role in inner for name in sorted(visual[arm][role])]
                selection = _scan(pool_scores, pool_labels)
                outer_scores = [value(arm, candidate, outer_role, name) for name in names]
                outer_labels = [labels[name] for name in names]
                confusion = {'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0}
                for score, label in zip(outer_scores, outer_labels):
                    predicted = score >= selection['threshold']
                    confusion[('tp' if predicted else 'fn') if label else ('fp' if predicted else 'tn')] += 1
                claimed = entry['arms'][arm][candidate]
                if claimed['threshold'] != selection['threshold'] or claimed['pool_confusion'] != selection['confusion']:
                    raise ValueError('Independent threshold equality failed')
                if claimed['pool_metrics'] != _metrics(selection['confusion']) or claimed['outer_confusion'] != confusion:
                    raise ValueError('Independent confusion equality failed')
                if claimed['outer_metrics'] != _metrics(confusion):
                    raise ValueError('Independent outer metrics equality failed')
                auc = _auc(outer_scores, outer_labels)
                if claimed['outer_roc_auc'] != auc:
                    raise ValueError('Independent AUC equality failed')
                for name, score, label in zip(names, outer_scores, outer_labels):
                    prediction_rows[(outer, arm, candidate, name)] = (label, score, selection['threshold'])
                checks += 1
    with (eval_dir / 'predictions_20261007.csv').open(encoding='utf-8-sig', newline='') as handle:
        saved = list(csv.DictReader(handle))
    if len(saved) != len(prediction_rows):
        raise ValueError('Prediction row count mismatch')
    for row in saved:
        key = (int(row['outer']), row['arm'], row['candidate'], row['file_name'])
        if key not in prediction_rows:
            raise ValueError('Unexpected prediction row')
        label, score, threshold = prediction_rows[key]
        if int(row['true_label']) != label or float(row['score']) != score or float(row['threshold']) != threshold:
            raise ValueError('Saved prediction mismatch')
        checks += 1
    for arm in ('adapted', 'frozen'):
        for candidate in arm_candidates[arm]:
            rows = [(label, score, threshold) for (outer, arm_key, candidate_key, name), (label, score, threshold) in prediction_rows.items() if arm_key == arm and candidate_key == candidate]
            confusion = {'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0}
            for label, score, threshold in rows:
                predicted = score >= threshold
                confusion[('tp' if predicted else 'fn') if label else ('fp' if predicted else 'tn')] += 1
            claimed = report['overall'][arm][candidate]
            if claimed['n'] != len(rows) or claimed['confusion'] != confusion or claimed['metrics'] != _metrics(confusion):
                raise ValueError('Independent overall metrics mismatch')
            checks += 1
    if len(full_outers) == 5:
        main = report['overall']['adapted']['main']['metrics']
        expected_pass = main['f1'] is not None and main['f1'] >= CONTRACT['gate_f1']
        gate = report['screening_gate']
        if gate.get('pass') is not expected_pass or gate.get('f1') != main['f1']:
            raise ValueError('Independent screening gate mismatch')
        checks += 1
    elif report['screening_gate'].get('pass') is not False:
        raise ValueError('Incomplete coverage cannot pass the gate')
    if pilot:
        entry = report['outs'].get('2')
        if entry is None:
            raise ValueError('Pilot needs outer 2')
        main = entry['arms']['adapted']['main']
        control = entry['arms']['frozen']['control']
        improved_f1 = main['outer_metrics']['f1'] is not None and control['outer_metrics']['f1'] is not None and main['outer_metrics']['f1'] > control['outer_metrics']['f1']
        improved_auc = main['outer_roc_auc'] is not None and control['outer_roc_auc'] is not None and main['outer_roc_auc'] > control['outer_roc_auc']
        decision = 'PILOT_CONTINUE_ELIGIBLE_FOR_REMAINING_20' if (improved_f1 or improved_auc) else 'STOP_PILOT'
        gate = report.get('pilot_gate', {})
        if (gate.get('improved_f1') is not improved_f1 or gate.get('improved_roc_auc') is not improved_auc
                or gate.get('decision') != decision):
            raise ValueError('Independent pilot gate mismatch')
        checks += 1
    result = {'pass': True, 'checks': checks, 'pilot': bool(pilot), 'evaluated_outers': full_outers,
              'covered_images': report.get('covered_images'), 'screening_gate': report['screening_gate'],
              'pilot_gate': report.get('pilot_gate'),
              'eval_sha256': sha(eval_dir / 'eval_20261007.json'),
              'predictions_sha256': sha(eval_dir / 'predictions_20261007.csv'),
              'scope': 'Independent recomputation of fusion, pooled thresholds, outer confusion, AUC and pilot gate; outer labels excluded from every pool and threshold'}
    Path(eval_dir / 'acceptance_eval_20261007.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'acceptance_eval': 'PASS', 'checks': checks, 'pilot': bool(pilot)}, ensure_ascii=False))
    return result


def main():
    parser = argparse.ArgumentParser()
    for key in ('project', 'weights', 'prepared', 'cache', 'fit'):
        parser.add_argument('--' + key)
    parser.add_argument('--initial-model')
    parser.add_argument('--yn')
    parser.add_argument('--eval-dir')
    parser.add_argument('--fits')
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    if args.eval_dir:
        accept_eval(args.prepared, args.fits, args.yn, args.eval_dir, pilot=args.pilot)
    else:
        print(accept_fit(args.project, args.weights, args.prepared, args.cache, args.fit, args.initial_model, replay=True))


if __name__ == '__main__':
    main()
