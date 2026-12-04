"""D5 evaluation: nested thresholds for the two fixed outputs, migration tables, resampling.

Only VERIFIED fits enter. For every outer o the four inner roles give the threshold pool
(1100 minus the outer fold); the threshold rule is exact rational F1, then recall, then the
widest score-free plateau, then the lower representative, with prediction `score >= threshold`.
V_external is the external-initialized visual probability; F_external is
`0.5 * YN_3seed_mean + 0.5 * V_external`, with the YN roles reused from the frozen rev2
role scores. The old V_official reference is recomputed from its own role scores under the
same rule, and the pilot gate compares V_external outer-2 F1/ROC-AUC against the
authoritative V_official values. Source-level metrics report NA (never 0) for single-class
sources, and the 3125 with-replacement source resamplings are auxiliary evidence only.
"""
import csv
from bisect import bisect_left
import math
from fractions import Fraction
from itertools import product
from pathlib import Path

from .common import (CONTRACT, PILOT_GATE, PILOT_TASKS, PRODUCTION_TASK, TASK_TABLE, InputError,
                     SchemaFailure, object_sha, pilot_gate_decision, read, role_map, sha, write)

OUTPUTS = ('V_external', 'F_external')
OLD_OUTPUT = 'V_official_old'
CANDIDATE_ORDER = (OUTPUTS[0], OUTPUTS[1], OLD_OUTPUT)


def select_threshold(scores, labels):
    """Every plateau, exact rational comparison; counts use sorted prefix sums."""
    if len(scores) != len(labels) or any(not math.isfinite(float(s)) or not 0 <= float(s) <= 1 for s in scores) \
            or any(type(label) is not int or label not in (0, 1) for label in labels):
        raise InputError('Invalid threshold score/label pool')
    unique = sorted(set(float(value) for value in scores))
    if not unique:
        raise InputError('Empty threshold pool')
    candidates = [(unique[0] / 2, unique[0])]
    for low, high in zip(unique[:-1], unique[1:]):
        middle = (low + high) / 2
        candidates.append((middle if middle > low else high, high - low))
    last = unique[-1]
    top = (last + 1) / 2
    candidates.append((top if top > last else math.nextafter(last, math.inf), 1 - last))
    order = sorted(range(len(scores)), key=lambda index: float(scores[index]))
    ordered_scores = [float(scores[index]) for index in order]
    prefix = [0]
    for index in order:
        prefix.append(prefix[-1] + labels[index])
    total = len(order)
    positives = prefix[-1]
    best = None
    for threshold, width in candidates:
        index = bisect_left(ordered_scores, threshold)
        fn = prefix[index]
        tp = positives - fn
        fp = total - index - tp
        key = (Fraction(2 * tp, max(1, 2 * tp + fp + fn)), Fraction(tp, max(1, tp + fn)), width, -threshold)
        if best is None or key > best[0]:
            best = (key, threshold, {'tp': tp, 'fp': fp, 'fn': fn, 'tn': total - tp - fp - fn})
    return {'threshold': best[1], 'confusion': best[2]}


def metrics(confusion):
    tp, fp, fn, tn = (confusion[key] for key in ('tp', 'fp', 'fn', 'tn'))
    positives, negatives = tp + fn, fp + tn
    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn, 'n': tp + fp + fn + tn,
            'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            'recall': tp / positives if positives else None,
            'precision': tp / (tp + fp) if tp + fp else None,
            'specificity': tn / negatives if negatives else None}


def source_metrics(confusion):
    """Source-level report rule: a single-class (all-negative) source reports NA, never 0.

    The generic confusion formula would return F1=0 when such a source has FPs; the
    pre-registered report rule converts F1/Recall/Precision to NA and keeps FP/TN/Specificity.
    """
    report = metrics(confusion)
    if confusion['tp'] + confusion['fn'] == 0:
        report['f1'] = None
        report['recall'] = None
        report['precision'] = None
    return report


def roc_auc(scores, labels):
    """Rank-based AUC with average ranks for ties; None when the fold is single-class."""
    positives = [score for score, label in zip(scores, labels) if label]
    negatives = [score for score, label in zip(scores, labels) if not label]
    if not positives or not negatives:
        return None
    ordered = sorted((score, label) for score, label in zip(scores, labels))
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


def average_precision(scores, labels):
    """Non-interpolated AP: sum over distinct thresholds of (R_n - R_{n-1}) * P_n."""
    positives = sum(1 for label in labels if label)
    if positives == 0:
        return None
    ordered = sorted(zip(scores, labels), key=lambda pair: -pair[0])
    total = len(ordered)
    previous_recall = 0.0
    area = 0.0
    index = 0
    tp = fp = 0
    while index < total:
        end = index
        while end + 1 < total and ordered[end + 1][0] == ordered[index][0]:
            end += 1
        for position in range(index, end + 1):
            if ordered[position][1]:
                tp += 1
            else:
                fp += 1
        recall = tp / positives
        precision = tp / (tp + fp) if tp + fp else 0.0
        area += (recall - previous_recall) * precision
        previous_recall = recall
        index = end + 1
    return area


def source_level(prediction_rows, labels, folds):
    """Per-source metrics under each image's applied outer threshold; NA for single-class folds."""
    result = {}
    for output in CANDIDATE_ORDER:
        rows = [row for row in prediction_rows if row['output'] == output]
        by_fold = {}
        for fold in sorted(set(folds.values())):
            fold_rows = [row for row in rows if folds[row['file_name']] == fold]
            if not fold_rows:
                continue
            confusion = {'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0}
            for row in fold_rows:
                predicted = row['score'] >= row['threshold']
                confusion[('tp' if predicted else 'fn') if row['true_label'] else ('fp' if predicted else 'tn')] += 1
            scores = [row['score'] for row in fold_rows]
            fold_labels = [row['true_label'] for row in fold_rows]
            by_fold[fold] = {'n': len(fold_rows), 'confusion': confusion,
                             'metrics': source_metrics(confusion),
                             'roc_auc': roc_auc(scores, fold_labels),
                             'pr_auc': average_precision(scores, fold_labels)}
        result[output] = by_fold
    return result


def confusion_at(scores, labels, threshold):
    confusion = {'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0}
    for score, label in zip(scores, labels):
        predicted = score >= threshold
        confusion[('tp' if predicted else 'fn') if label else ('fp' if predicted else 'tn')] += 1
    return confusion


def load_role_scores(path):
    from .inputs import AUTHORITATIVE_INPUTS
    if sha(path) != AUTHORITATIVE_INPUTS['old_role_scores']['sha256']:
        raise InputError('Frozen YN/control role-score SHA changed')
    document = read(path)
    return {'yn': document['yn'], 'old_visual': document['visual']['adapted']}


def fit_scores(fit_dir):
    state = read(Path(fit_dir) / 'state.json')
    if state.get('phase') != 'VERIFIED':
        raise SchemaFailure('Only VERIFIED fits enter evaluation: ' + str(fit_dir))
    required = {'last.pt', 'train_manifest.json', 'training_receipt.json', 'optimizer_steps.csv', state.get('score_path')}
    if not required <= set(state.get('artifacts', {})):
        raise SchemaFailure('VERIFIED state is missing required artifact bindings')
    for name, expected in state.get('artifacts', {}).items():
        if sha(Path(fit_dir) / name) != expected:
            raise InputError('VERIFIED fit artifact changed: ' + name)
    accepted = sorted((name for name in state.get('artifacts', {}) if name.startswith('acceptance_attempt')),
                      key=lambda name: int(name.removeprefix('acceptance_attempt').split('.')[0]))
    if not accepted or read(Path(fit_dir) / accepted[-1]).get('pass') is not True:
        raise SchemaFailure('Final acceptance attempt must pass: ' + str(fit_dir))
    score = read(Path(fit_dir) / state['score_path'])
    if score.get('source') != 'original_RGB_reloaded_checkpoint' or not score.get('last_sha256'):
        raise SchemaFailure('Fit scores are not the reloaded-RGB artifact: ' + str(fit_dir))
    from .accept import validate_rows
    validate_rows(score['rows'], [row['file_name'] for row in score['rows']])
    if score['last_sha256'] != state['artifacts']['last.pt']:
        raise InputError('Scoring checkpoint binding changed')
    return {row['file_name']: float(row['image_score']) for row in score['rows']}


def role_tables(raw, folds, roles, task_id):
    """Slice a fit's flat score table into per-role fold views (independent copy)."""
    covered = set()
    tables = {}
    for role, fold in roles[task_id]:
        expected = {name for name, value in folds.items() if value == fold}
        covered |= expected
        if not expected <= set(raw):
            raise SchemaFailure('%s scored membership misses fold %d' % (task_id, fold))
        tables[role] = {name: raw[name] for name in expected}
    if set(raw) != covered:
        raise SchemaFailure('%s scored membership is not exactly the excluded folds' % task_id)
    return tables


def discovery(fits_root, task_ids):
    fits_root = Path(fits_root)
    expected = set(task_ids)
    found = {path.name for path in fits_root.iterdir() if path.is_dir() and (path / 'state.json').exists()}
    missing = expected - found
    # External pretraining shares the run root, but cannot contribute official scores.
    from .common import EXTERNAL_TASK
    extra = found - expected - {EXTERNAL_TASK, PRODUCTION_TASK}
    if missing:
        raise SchemaFailure('Missing fit directories: ' + ','.join(sorted(missing)))
    if extra:
        raise SchemaFailure('Unexpected fit directories: ' + ','.join(sorted(extra)))
    return {task: fits_root / task for task in task_ids}


def resample_3125(*, outputs, labels, folds, source_folds):
    """All 5^5 with-replacement ordered source resamplings; NA when a draw is single-class.

    Confusions are precomputed per source and output (each image under its applied outer
    threshold), so each of the 3125 draws is a weighted sum. Quantiles are auxiliary
    evidence and use the documented linear interpolation.
    """
    per_source = {}
    for output, table in outputs.items():
        per_source[output] = {}
        for fold in source_folds:
            names = [name for name, value in folds.items() if value == fold]
            confusion = {'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0}
            for name in names:
                predicted = table['score'][name] >= table['threshold'][name]
                confusion[('tp' if predicted else 'fn') if labels[name] else ('fp' if predicted else 'tn')] += 1
            per_source[output][fold] = confusion
    draws = []
    for combination in product(range(5), repeat=5):
        entry = {'combination': list(combination)}
        for output in outputs:
            total = {'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0}
            for fold in combination:
                for key in total:
                    total[key] += per_source[output][fold][key]
            entry[output] = {'confusion': total, **metrics(total)}
        draws.append(entry)
    summary = {}
    for output in outputs:
        f1_values = [entry[output]['f1'] for entry in draws if entry[output]['f1'] is not None]
        recall_values = [entry[output]['recall'] for entry in draws if entry[output]['recall'] is not None]
        summary[output] = {
            'f1_na_draws': sum(1 for entry in draws if entry[output]['f1'] is None),
            'f1_quantiles': _quantiles(f1_values),
            'recall_quantiles': _quantiles(recall_values)}
    return {'draws': len(draws), 'quantile_method': 'linear interpolation between order statistics',
            'meaning': 'auxiliary evidence only; five sources cannot prove significance or external '
                       'generalisation', 'summary': summary, 'rows': draws}


def _quantiles(values):
    if not values:
        return None
    ordered = sorted(values)
    result = {}
    for label, q in (('p05', 0.05), ('p25', 0.25), ('p50', 0.50), ('p75', 0.75), ('p95', 0.95)):
        position = q * (len(ordered) - 1)
        low = int(math.floor(position))
        high = min(low + 1, len(ordered) - 1)
        weight = position - low
        result[label] = ordered[low] * (1 - weight) + ordered[high] * weight
    return result


def migration_table(*, output_scores, output_threshold, reference_scores, reference_threshold,
                    labels, folds, sources):
    """Per-image repaired/new FP and FN against a reference branch; counts close exactly."""
    rows = []
    counts = {'fp_repaired': 0, 'fp_new': 0, 'fn_repaired': 0, 'fn_new': 0, 'unchanged': 0}
    for name in sorted(labels):
        label = labels[name]
        new_pred = output_scores[name] >= output_threshold
        old_pred = reference_scores[name] >= reference_threshold
        if label == 0:
            category = 'FP'
            if old_pred and not new_pred:
                transition, counts['fp_repaired'] = 'repaired', counts['fp_repaired'] + 1
            elif not old_pred and new_pred:
                transition, counts['fp_new'] = 'new', counts['fp_new'] + 1
            else:
                transition, counts['unchanged'] = 'both_wrong' if new_pred else 'both_right', counts['unchanged'] + 1
        else:
            category = 'FN'
            if old_pred and not new_pred:
                transition, counts['fn_new'] = 'new', counts['fn_new'] + 1
            elif not old_pred and new_pred:
                transition, counts['fn_repaired'] = 'repaired', counts['fn_repaired'] + 1
            else:
                transition, counts['unchanged'] = 'both_right' if new_pred else 'both_wrong', counts['unchanged'] + 1
        rows.append({'file_name': name, 'true_label': label, 'fold': folds[name],
                     'source_family': sources.get(name), 'error_category': category,
                     'transition': transition, 'score': output_scores[name],
                     'threshold': output_threshold, 'reference_score': reference_scores[name],
                     'reference_threshold': reference_threshold})
    return {'counts': counts, 'rows': rows}


def evaluate(*, prepared, fits_root, out, yn_role_scores, old_role_scores, pilot=False,
             n3_reference=None, old_predictions=None):
    """The nested evaluation for the two fixed outputs; pilot mode evaluates outer 2 only."""
    manifest = read(Path(prepared) / 'data_manifest.json')
    records = manifest['records']
    labels = {record['file_name']: int(record['label']) for record in records}
    folds = {record['file_name']: int(record['fold']) for record in records}
    sources = {record['file_name']: record.get('source_family') for record in records}
    roles = role_map()
    task_ids = list(PILOT_TASKS) if pilot else sorted(TASK_TABLE)
    table = discovery(fits_root, task_ids)
    yn = load_role_scores(yn_role_scores)
    expected_roles = {role for task in task_ids for role, _ in roles[task]}
    missing_yn = sorted(role for role in expected_roles if role.startswith('inner_') and role not in yn['yn'])
    if missing_yn:
        raise SchemaFailure('YN role scores missing roles: ' + ','.join(missing_yn))
    visual = {}
    for task in task_ids:
        raw = fit_scores(table[task])
        visual.update(role_tables(raw, folds, roles, task))
    old_visual = yn['old_visual']
    full_outers = []
    for outer in range(5):
        inner_roles = [f'inner_o{outer}_i{inner}' for inner in range(5) if inner != outer]
        if all(role in visual for role in inner_roles) and f'outer_o{outer}' in visual:
            full_outers.append(outer)
    if pilot and full_outers != [PILOT_GATE['outer']]:
        raise SchemaFailure('Pilot coverage must be exactly outer %d, found %s'
                            % (PILOT_GATE['outer'], full_outers))

    def score_of(output, role, name):
        if output == 'V_external':
            return visual[role][name]
        if output == 'F_external':
            return (yn['yn'][role][name] + visual[role][name]) / 2
        if output == OLD_OUTPUT:
            return old_visual[role][name]
        raise InputError('Unknown output: ' + str(output))

    report = {'schema_version': 1, 'scope': CONTRACT['scope'], 'pilot': bool(pilot),
              'threshold_rule': 'exact F1, recall, widest plateau, lower representative; >=',
              'outputs': {'V_external': 'external-initialized visual probability',
                          'F_external': '0.5 * YN_3seed_mean + 0.5 * V_external',
                          'V_official_old': 'old adapted visual role scores under the same rule'},
              'scope_note': 'source-isolated internal validation over repeatedly studied data; not an '
                            'independent blind test and not the official score',
              'outs': {}, 'evaluated_outers': full_outers}
    prediction_rows = []
    for outer in full_outers:
        inner_roles = [f'inner_o{outer}_i{inner}' for inner in range(5) if inner != outer]
        outer_role = f'outer_o{outer}'
        pool_names = sorted(name for role in inner_roles for name in visual[role])
        outer_names = sorted(name for name in visual[outer_role])
        if len(pool_names) != 1100 - sum(1 for value in folds.values() if value == outer):
            raise SchemaFailure('Threshold pool is not the complement of the outer fold')
        if any(folds[name] == outer for name in pool_names) or any(folds[name] != outer for name in outer_names):
            raise SchemaFailure('Outer fold leaked into the threshold pool')
        entry = {'pool_size': len(pool_names), 'outer_size': len(outer_names), 'outputs': {}}
        for output in CANDIDATE_ORDER:
            pool_scores = [score_of(output, role, name) for role in inner_roles for name in sorted(visual[role])]
            pool_labels = [labels[name] for role in inner_roles for name in sorted(visual[role])]
            selection = select_threshold(pool_scores, pool_labels)
            outer_scores = [score_of(output, outer_role, name) for name in outer_names]
            outer_labels = [labels[name] for name in outer_names]
            confusion = confusion_at(outer_scores, outer_labels, selection['threshold'])
            entry['outputs'][output] = {
                'threshold': selection['threshold'], 'pool_confusion': selection['confusion'],
                'pool_metrics': metrics(selection['confusion']),
                'outer_confusion': confusion, 'outer_metrics': metrics(confusion),
                'outer_roc_auc': roc_auc(outer_scores, outer_labels),
                'outer_pr_auc': average_precision(outer_scores, outer_labels)}
            for name in outer_names:
                prediction_rows.append({'outer': outer, 'output': output, 'file_name': name,
                                        'true_label': labels[name],
                                        'score': score_of(output, outer_role, name),
                                        'threshold': selection['threshold']})
        report['outs'][str(outer)] = entry
    overall = {}
    for output in CANDIDATE_ORDER:
        rows = [row for row in prediction_rows if row['output'] == output]
        confusion = {'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0}
        for row in rows:
            predicted = row['score'] >= row['threshold']
            confusion[('tp' if predicted else 'fn') if row['true_label'] else ('fp' if predicted else 'tn')] += 1
        scores = [row['score'] for row in rows]
        labels_flat = [row['true_label'] for row in rows]
        overall[output] = {'n': len(rows), 'confusion': confusion, 'metrics': metrics(confusion),
                           'roc_auc': roc_auc(scores, labels_flat),
                           'pr_auc': average_precision(scores, labels_flat)}
    report['overall'] = overall
    report['covered_images'] = overall['V_external']['n']
    if pilot:
        gate = report['outs'].get(str(PILOT_GATE['outer']))
        if gate is None:
            raise SchemaFailure('Pilot evaluation needs the outer-2 entry')
        main = gate['outputs']['V_external']
        old = gate['outputs'][OLD_OUTPUT]
        decision = pilot_gate_decision(main['outer_metrics']['f1'], main['outer_roc_auc'])
        reference_reproduced = (
            old['outer_metrics']['f1'] == PILOT_GATE['v_official_f1']
            and old['outer_roc_auc'] == PILOT_GATE['v_official_roc_auc']
            and old['outer_confusion'] == PILOT_GATE['v_official_confusion'])
        if not reference_reproduced:
            raise SchemaFailure('Old V_official outer-2 reference was not reproduced exactly')
        report['pilot_gate'] = {
            'baseline': 'authoritative V_official outer-2 F1/ROC-AUC from the statistics receipt',
            'v_official_f1': PILOT_GATE['v_official_f1'], 'v_official_roc_auc': PILOT_GATE['v_official_roc_auc'],
            'v_external_f1': main['outer_metrics']['f1'], 'v_external_roc_auc': main['outer_roc_auc'],
            'v_external_confusion': main['outer_confusion'],
            'old_reference_reproduced': True, **decision,
            'meaning': 'a pilot never promotes 1100 images; STOP ends the external extension'}
    else:
        passing = overall['V_external']['metrics']['f1'] is not None \
            and overall['V_external']['metrics']['f1'] >= CONTRACT['gate_f1_min']
        replacement = {}
        for output in OUTPUTS:
            f1 = overall[output]['metrics']['f1']
            recall = overall[output]['metrics']['recall']
            from .common import replacement_decision
            replacement[output] = {'f1': f1, 'recall': recall,
                                   **replacement_decision(f1, recall),
                                   'note': 'F1 first, then Recall, then same-machine measured inference time'}
        report['screening_gate'] = {'gate_f1': CONTRACT['gate_f1_min'],
                                    'V_external_f1': overall['V_external']['metrics']['f1'],
                                    'pass': bool(passing),
                                    'meaning': 'eligible for final qualification review only with independent acceptance'}
        report['replacement_check'] = replacement
    # Migration, source-level metrics and resampling run on the evaluated outers' predictions.
    applied = {output: {row['file_name']: row['threshold'] for row in prediction_rows if row['output'] == output}
               for output in CANDIDATE_ORDER}
    report['migrations'] = _migrations(report, prediction_rows, labels, folds, sources, old_visual)
    report['source_level'] = source_level(prediction_rows, labels, folds)
    if n3_reference is not None:
        n3_scores, n3_threshold = n3_reference
        report['n3_reference'] = {'threshold': n3_threshold, 'source': 'paired_migration CSV',
                                  'note': 'historical pooled OOF calibration differs from nested calibration'}
    report['resampling_3125'] = ({'draws': 0, 'applicable': False,
        'reason': 'Pilot covers outer2 only; five-source resampling requires full coverage'} if pilot else resample_3125(
        outputs={output: {'score': {row['file_name']: row['score'] for row in prediction_rows if row['output'] == output},
                          'threshold': applied[output]} for output in OUTPUTS},
        labels=labels, folds=folds, source_folds=sorted(set(folds.values()))))
    out = Path(out)
    if out.exists():
        raise InputError('Preserve evaluation attempts: ' + str(out))
    out.mkdir(parents=True)
    write(out / 'eval_20261009.json', report)
    with (out / 'predictions_20261009.csv').open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['outer', 'output', 'file_name', 'true_label', 'score', 'threshold'])
        writer.writeheader()
        writer.writerows(prediction_rows)
    write(out / 'role_scores_20261009.json', {'yn': yn['yn'], 'visual': dict(sorted(visual.items())),
                                               'old_visual': old_visual})
    return report


def _migrations(report, prediction_rows, labels, folds, sources, old_visual):
    """Per-image repaired/new FP/FN for both outputs against the old V_official branch.

    The reference predictions apply the old branch's own nested threshold (recomputed above
    under the same rule); the FP/FN deltas must close exactly against the confusion change.
    """
    old_applied = {}
    for outer_str, entry in report['outs'].items():
        outer = int(outer_str)
        threshold = entry['outputs'][OLD_OUTPUT]['threshold']
        outer_role = f'outer_o{outer}'
        for name in old_visual[outer_role]:
            old_applied[name] = (old_visual[outer_role][name], threshold)
    migrations = {}
    for output in OUTPUTS:
        rows = {row['file_name']: row for row in prediction_rows if row['output'] == output}
        counts = {'fp_repaired': 0, 'fp_new': 0, 'fn_repaired': 0, 'fn_new': 0,
                  'fp_unchanged': 0, 'fn_unchanged': 0}
        entries = []
        for name in sorted(rows):
            label = labels[name]
            new_pred = rows[name]['score'] >= rows[name]['threshold']
            old_score, old_threshold = old_applied[name]
            old_pred = old_score >= old_threshold
            if label == 0:
                if old_pred == new_pred:
                    transition = 'both_wrong' if new_pred else 'both_right'
                    counts['fp_unchanged'] += 1
                else:
                    transition = 'repaired' if old_pred and not new_pred else 'new'
                    counts['fp_' + transition] += 1
            else:
                if old_pred == new_pred:
                    transition = 'both_right' if new_pred else 'both_wrong'
                    counts['fn_unchanged'] += 1
                else:
                    transition = 'repaired' if new_pred and not old_pred else 'new'
                    counts['fn_' + transition] += 1
            entries.append({'file_name': name, 'true_label': label, 'fold': folds[name],
                            'source_family': sources.get(name), 'new_prediction': int(new_pred),
                            'old_prediction': int(old_pred), 'score': rows[name]['score'],
                            'threshold': rows[name]['threshold'], 'old_score': old_score,
                            'old_threshold': old_threshold, 'transition': transition})
        fp_delta = counts['fp_new'] - counts['fp_repaired']
        fn_delta = counts['fn_new'] - counts['fn_repaired']
        new_fp = sum(1 for entry in entries if entry['true_label'] == 0 and entry['new_prediction'])
        old_fp = sum(1 for entry in entries if entry['true_label'] == 0 and entry['old_prediction'])
        new_fn = sum(1 for entry in entries if entry['true_label'] == 1 and not entry['new_prediction'])
        old_fn = sum(1 for entry in entries if entry['true_label'] == 1 and not entry['old_prediction'])
        if fp_delta != new_fp - old_fp or fn_delta != new_fn - old_fn:
            raise SchemaFailure('Migration counts do not close against the confusion change: ' + output)
        migrations[output] = {'counts': counts, 'closure': {'fp_delta': fp_delta, 'fn_delta': fn_delta},
                              'rows': entries}
    return migrations
