"""Formal evaluation: VERIFIED fits only, pooled thresholds, pilot gate, no promotion by itself.

Layout contract: <fits_root>/<task>_<arm>/ each holding state.json already VERIFIED.
Threshold rule (identical for every arm and candidate): exact F1, then recall, then the
widest score-free plateau, then the lower representative; prediction is score >= threshold.
Outer labels never enter the threshold pool; the pool for outer o is the four inner roles.
"""
import argparse
import csv
import json
import math
from fractions import Fraction
from pathlib import Path

from .common import CONTRACT, PILOT_TASKS, read, write, validate_prepared

ARMS = ('adapted', 'frozen')
# candidate = visual score source; a candidate only exists on the arm that carries it.
ARM_CANDIDATES = {'adapted': ('main', 'visual_only', 'yn_only'),
                  'frozen': ('control', 'yn_only')}


def role_map(manifest):
    """Official role assignment: Dij serves two directed inner roles, Eo one outer role."""
    mapping = {}
    for task in manifest['tasks']:
        excluded = task['excluded_folds']
        if len(excluded) == 1:
            outer = excluded[0]
            mapping[task['task']] = [(f'outer_o{outer}', outer)]
        else:
            first, second = sorted(excluded)
            mapping[task['task']] = [(f'inner_o{second}_i{first}', first),
                                     (f'inner_o{first}_i{second}', second)]
    return mapping


def role_tables(raw, folds, roles, task_id):
    """Slice a fit's flat score table into per-role fold views.

    A two-fold D fit scores both excluded folds in one artifact, so each directed inner
    role receives only its own fold while the artifact must cover exactly the union.
    """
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


def load_csv_scores(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    result = {}
    for row in rows:
        value = float(row['score'])
        if not math.isfinite(value):
            raise ValueError('Nonfinite YN score')
        if row['file_name'] in result:
            raise ValueError('Duplicate score member')
        result[row['file_name']] = value
    return result


def fit_scores(fit_dir):
    state = read(Path(fit_dir) / 'state.json')
    if state.get('phase') != 'VERIFIED':
        raise ValueError('Only VERIFIED fits enter evaluation: ' + str(fit_dir))
    score = read(Path(fit_dir) / state['score_path'])
    if score.get('source') != 'original_RGB_reloaded_checkpoint' or not score.get('last_sha256'):
        raise ValueError('Fit scores are not the reloaded-RGB scoring artifact')
    return {row['file_name']: float(row['image_score']) for row in score['rows']}


def select_threshold(scores, labels):
    """Brute force every plateau with exact rational F1/recall comparison."""
    unique = sorted(set(float(value) for value in scores))
    if not unique:
        raise ValueError('Empty threshold pool')
    candidates = [(unique[0] / 2, unique[0])]
    for low, high in zip(unique[:-1], unique[1:]):
        middle = (low + high) / 2
        candidates.append((middle if middle > low else high, high - low))
    last = unique[-1]
    top = (last + 1) / 2
    candidates.append((top if top > last else math.nextafter(last, math.inf), 1 - last))
    ordered = sorted((float(s), int(y)) for s, y in zip(scores, labels))
    total = len(ordered)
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
            best = (key, threshold, {'tp': tp, 'fp': fp, 'fn': fn, 'tn': total - tp - fp - fn})
    return {'threshold': best[1], 'confusion': best[2]}


def metrics(confusion):
    tp, fp, fn, tn = (confusion[key] for key in ('tp', 'fp', 'fn', 'tn'))
    n = tp + fp + fn + tn
    positives = tp + fn
    negatives = fp + tn
    return {
        'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn, 'n': n,
        'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        'recall': tp / positives if positives else None,
        'precision': tp / (tp + fp) if tp + fp else None,
        'specificity': tn / negatives if negatives else None,
    }


def roc_auc(scores, labels):
    """Rank-based AUC with average ranks for ties; None when the fold is single-class."""
    positives = [s for s, y in zip(scores, labels) if y]
    negatives = [s for s, y in zip(scores, labels) if not y]
    if not positives or not negatives:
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
    rank_sum = sum(ranks[score] for score, label in zip(scores, labels) if label)
    return (rank_sum - len(positives) * (len(positives) + 1) / 2) / (len(positives) * len(negatives))


def discovery(fits_root, manifest, tasks):
    fits_root = Path(fits_root)
    expected = {f'{task}_{arm}' for task in tasks for arm in ARMS}
    found = {path.name for path in fits_root.iterdir() if path.is_dir()}
    missing = expected - found
    extra = found - expected
    if missing or extra:
        raise ValueError('Fit directory set mismatch: missing=' + ','.join(sorted(missing)) + ' extra=' + ','.join(sorted(extra)))
    return {(task, arm): fits_root / f'{task}_{arm}' for task in tasks for arm in ARMS}


def pilot_decision(main_f1, control_f1, main_auc, control_auc):
    """STOP_PILOT unless the adapted fusion strictly improves F1 or ROC-AUC on outer 2."""
    improved_f1 = main_f1 is not None and control_f1 is not None and main_f1 > control_f1
    improved_auc = main_auc is not None and control_auc is not None and main_auc > control_auc
    return {'improved_f1': bool(improved_f1), 'improved_roc_auc': bool(improved_auc),
            'decision': 'PILOT_CONTINUE_ELIGIBLE_FOR_REMAINING_20' if (improved_f1 or improved_auc) else 'STOP_PILOT'}


def evaluate(prepared, fits_root, yn_root, out, *, pilot=False):
    manifest = validate_prepared(prepared)
    roles = role_map(manifest)
    labels = {record['file_name']: record['label'] for record in manifest['records']}
    folds = {record['file_name']: record['fold'] for record in manifest['records']}
    task_ids = list(PILOT_TASKS) if pilot else [task['task'] for task in manifest['tasks']]
    table = discovery(fits_root, manifest, task_ids)
    expected_roles = {role for task in task_ids for role, _ in roles[task]}
    yn = {role: load_csv_scores(Path(yn_root) / f'YN_{role}.csv') for role in sorted(expected_roles)}
    visual = {arm: {} for arm in ARMS}
    for task in task_ids:
        for arm in ARMS:
            raw = fit_scores(table[(task, arm)])
            visual[arm].update(role_tables(raw, folds, roles, task))

    def combined(arm, candidate, role, name):
        if candidate == 'main':
            return (yn[role][name] + visual['adapted'][role][name]) / 2
        if candidate == 'control':
            return (yn[role][name] + visual['frozen'][role][name]) / 2
        if candidate == 'visual_only':
            return visual['adapted'][role][name]
        if candidate == 'yn_only':
            return yn[role][name]
        raise ValueError('Unknown candidate')

    full_outers = []
    for outer in range(5):
        inner_roles = [f'inner_o{outer}_i{inner}' for inner in range(5) if inner != outer]
        if all(role in visual['adapted'] and role in visual['frozen'] for role in inner_roles) and f'outer_o{outer}' in visual['adapted']:
            full_outers.append(outer)
    report = {'schema_version': 1, 'scope': CONTRACT['scope'], 'pilot': bool(pilot),
              'threshold_rule': 'exact F1, recall, widest plateau, lower representative; >=',
              'candidate': 'main = (YN_3seed_mean + adapted_visual) / 2',
              'control': 'control = (YN_3seed_mean + frozen_visual) / 2',
              'ablation': 'visual_only = adapted_visual alone; yn_only = YN_3seed_mean alone',
              'outs': {}, 'evaluated_outers': full_outers,
              'scope_note': 'source-isolated internal validation over repeatedly studied data; not an independent blind test and not the official score'}
    predictions = []
    for outer in full_outers:
        inner_roles = [f'inner_o{outer}_i{inner}' for inner in range(5) if inner != outer]
        outer_role = f'outer_o{outer}'
        pool_names = sorted(name for role in inner_roles for name in visual['adapted'][role])
        outer_names = sorted(name for name in visual['adapted'][outer_role])
        if len(pool_names) != 1100 - sum(1 for value in folds.values() if value == outer):
            raise ValueError('Threshold pool is not the complement of the outer fold')
        if any(folds[name] == outer for name in pool_names) or any(folds[name] != outer for name in outer_names):
            raise ValueError('Outer fold leaked into the threshold pool')
        entry = {'pool_size': len(pool_names), 'outer_size': len(outer_names), 'arms': {}}
        for arm in ARMS:
            arm_entry = {}
            for candidate in ARM_CANDIDATES[arm]:
                pool_scores = [combined(arm, candidate, role, name) for role in inner_roles for name in sorted(visual[arm][role])]
                pool_labels = [labels[name] for role in inner_roles for name in sorted(visual[arm][role])]
                selection = select_threshold(pool_scores, pool_labels)
                outer_scores = [combined(arm, candidate, outer_role, name) for name in outer_names]
                outer_labels = [labels[name] for name in outer_names]
                confusion = {'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0}
                for score, label in zip(outer_scores, outer_labels):
                    predicted = score >= selection['threshold']
                    confusion[('tp' if predicted else 'fn') if label else ('fp' if predicted else 'tn')] += 1
                arm_entry[candidate] = {'threshold': selection['threshold'],
                                        'pool_confusion': selection['confusion'],
                                        'pool_metrics': metrics(selection['confusion']),
                                        'outer_confusion': confusion, 'outer_metrics': metrics(confusion),
                                        'outer_roc_auc': roc_auc(outer_scores, outer_labels)}
                for name in outer_names:
                    predictions.append({'outer': outer, 'arm': arm, 'candidate': candidate, 'file_name': name,
                                        'true_label': labels[name], 'score': combined(arm, candidate, outer_role, name),
                                        'threshold': selection['threshold']})
            entry['arms'][arm] = arm_entry
        report['outs'][str(outer)] = entry
    overall = {}
    for arm in ARMS:
        overall[arm] = {}
        for candidate in ARM_CANDIDATES[arm]:
            rows = [row for row in predictions if row['arm'] == arm and row['candidate'] == candidate]
            confusion = {'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0}
            for row in rows:
                predicted = row['score'] >= row['threshold']
                confusion[('tp' if predicted else 'fn') if row['true_label'] else ('fp' if predicted else 'tn')] += 1
            overall[arm][candidate] = {'n': len(rows), 'confusion': confusion, 'metrics': metrics(confusion)}
    report['overall'] = overall
    report['covered_images'] = overall['adapted']['main']['n']
    if len(full_outers) == 5:
        main = overall['adapted']['main']['metrics']
        passing = main['f1'] is not None and main['f1'] >= CONTRACT['gate_f1']
        report['screening_gate'] = {'gate_f1': CONTRACT['gate_f1'], 'f1': main['f1'], 'pass': bool(passing),
                                    'meaning': 'eligible for final qualification review only with independent acceptance; never the official score'}
    else:
        report['screening_gate'] = {'pass': False, 'reason': 'INCOMPLETE_OUTER_COVERAGE', 'evaluated_outers': full_outers}
    if pilot:
        entry = report['outs'].get('2')
        if entry is None:
            raise ValueError('Pilot evaluation needs outer 2')
        main = entry['arms']['adapted']['main']['outer_metrics']
        control = entry['arms']['frozen']['control']['outer_metrics']
        main_auc = entry['arms']['adapted']['main']['outer_roc_auc']
        control_auc = entry['arms']['frozen']['control']['outer_roc_auc']
        decision = pilot_decision(main['f1'], control['f1'], main_auc, control_auc)
        report['pilot_gate'] = {
            'baseline': 'outer2 metrics, adapted-fusion vs frozen-fusion',
            'main_outer_f1': main['f1'], 'control_outer_f1': control['f1'],
            'main_outer_roc_auc': main_auc, 'control_outer_roc_auc': control_auc,
            **decision,
            'meaning': 'A pilot never promotes 1100 images; STOP_PILOT ends the official-fine-tune extension.'}
    out = Path(out)
    if out.exists():
        raise FileExistsError('Preserve evaluation attempts')
    out.mkdir(parents=True)
    write(out / 'eval_20261007.json', report)
    with (out / 'predictions_20261007.csv').open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['outer', 'arm', 'candidate', 'file_name', 'true_label', 'score', 'threshold'])
        writer.writeheader()
        writer.writerows(predictions)
    write(out / 'role_scores_20261007.json', {'yn': yn,
                                              'visual': {arm: {role: value for role, value in sorted(visual[arm].items())} for arm in ARMS}})
    print(json.dumps({'evaluated_outers': full_outers, 'pilot': bool(pilot),
                      'pilot_gate': report.get('pilot_gate', {}).get('decision'),
                      'screening_gate': report['screening_gate']}, ensure_ascii=False))
    return report


def main():
    parser = argparse.ArgumentParser()
    for key in ('prepared', 'fits', 'yn', 'out'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    evaluate(args.prepared, args.fits, args.yn, args.out, pilot=args.pilot)


if __name__ == '__main__':
    main()
