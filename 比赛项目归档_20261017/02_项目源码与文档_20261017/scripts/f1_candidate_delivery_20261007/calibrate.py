"""calibrate: freeze the two production thresholds once, from the five-Eo source-OOF scores.

The pool is the established global source-OOF calibration: every official image scored by
the fit that excluded its source family (the review's five `outer_o*` role pools). The
calibration maximum F1 selects a submission threshold only; it is never reported as a new
generalization score, and no official test image and no model self-scoring enters the pool.
The pooled candidate scores are also re-derived from the role-score provenance file, so the
declared F_official/V_official definitions are verified rather than assumed.
"""
import argparse
import csv
import json
import math
from pathlib import Path

from .common import (CONTRACT, FROZEN, SCOPE, InputError, check_sha, guarded, now_utc, object_sha,
                     read, review_inputs, write)
from .thresholds import choose_threshold, cross_check_statistics, metrics

CANDIDATE_BRANCHES = {'F_official': ('adapted', 'main'), 'V_official': ('adapted', 'visual_only')}
ROLE_OUTERS = ('0', '1', '2', '3', '4')
FUSION_TOLERANCE = 1e-12


def load_predictions(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        expected = ['outer', 'arm', 'candidate', 'file_name', 'true_label', 'score', 'threshold']
        if reader.fieldnames != expected:
            raise InputError('Prediction columns: ' + str(reader.fieldnames))
        rows = list(reader)
    if len(rows) != 5500:
        raise InputError('Prediction row count: ' + str(len(rows)))
    return rows


def pooled(rows, arm, branch):
    """One row per official image: the score of the fit that excluded its source family."""
    result = {}
    for row in rows:
        if row['arm'] != arm or row['candidate'] != branch:
            continue
        key = (row['outer'], row['file_name'])
        if key in result:
            raise InputError('Duplicate pooled prediction: ' + str(key))
        result[key] = {'label': int(row['true_label']), 'score': float(row['score'])}
    return result


def validate_pool_identity(rows, role_scores_path, labels):
    """The five outer role pools must reproduce the declared candidate definitions."""
    roles = read(role_scores_path)
    visual, yn = roles['visual']['adapted'], roles['yn']
    main = pooled(rows, 'adapted', 'main')
    visual_only = pooled(rows, 'adapted', 'visual_only')
    yn_only = pooled(rows, 'adapted', 'yn_only')
    seen, maximum, per_outer = {}, 0.0, {}
    for outer in ROLE_OUTERS:
        key = 'outer_o' + outer
        if key not in visual or key not in yn:
            raise InputError('Role pool missing: ' + key)
        if set(visual[key]) != set(yn[key]):
            raise InputError('Role pool membership mismatch: ' + key)
        for name, visual_score in visual[key].items():
            if name in seen:
                raise InputError('Official image appears in two outer role pools: ' + name)
            seen[name] = outer
            index = (outer, name)
            if index not in main or index not in visual_only or index not in yn_only:
                raise InputError('Role pool image missing from the pooled predictions: ' + str(index))
            if labels[name] != main[index]['label']:
                raise InputError('Role pool label disagrees with the official authority: ' + name)
            fusion = 0.5 * yn[key][name] + 0.5 * visual_score
            difference = max(abs(fusion - main[index]['score']),
                             abs(visual_score - visual_only[index]['score']),
                             abs(yn[key][name] - yn_only[index]['score']))
            maximum = max(maximum, difference)
            if difference > FUSION_TOLERANCE:
                raise InputError('Pooled score does not reproduce the declared definition: ' + str(index))
        per_outer[key] = len(visual[key])
    if len(seen) != 1100 or set(seen) != set(labels):
        raise InputError('Outer role pools are not the official 1100-image partition')
    return {'images': len(seen), 'pools': per_outer, 'max_definition_difference': maximum,
            'tolerance': FUSION_TOLERANCE,
            'definition': 'F_official = 0.5 * YN_3seed_mean + 0.5 * adapted_visual_probability; '
                          'V_official = adapted_visual_probability'}


def run(statistics_dir, labels_csv, out, predictions_csv=None, role_scores=None):
    out = Path(guarded(out))
    if out.exists():
        raise FileExistsError('Preserve the existing calibration: ' + str(out))
    paths = review_inputs(statistics_dir, predictions_csv, role_scores)
    check_sha(labels_csv, FROZEN['official_folds_csv_sha256'], 'Official folds CSV')
    labels = {}
    with Path(labels_csv).open(encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            labels[row['file_name']] = int(row['label'])
    if len(labels) != 1100 or sum(labels.values()) != 864:
        raise InputError('Official label authority')
    rows = load_predictions(paths['predictions_csv'])
    identity = validate_pool_identity(rows, paths['role_scores'], labels)
    candidates = {}
    for candidate, (arm, branch) in CANDIDATE_BRANCHES.items():
        pool = pooled(rows, arm, branch)
        if len(pool) != 1100 or len({name for _, name in pool}) != 1100:
            raise InputError('Candidate pool coverage: ' + candidate)
        for (_, name), entry in pool.items():
            if labels[name] != entry['label']:
                raise InputError('Prediction label disagrees with the official authority: ' + name)
        ordered = sorted(pool)
        pool_labels = [pool[key]['label'] for key in ordered]
        pool_scores = [pool[key]['score'] for key in ordered]
        threshold, counts, trace = choose_threshold(pool_labels, pool_scores)
        if not (math.isfinite(threshold) and 0.0 < threshold <= 1.0):
            raise InputError('Non-finite or out-of-range threshold: ' + candidate)
        candidates[candidate] = {
            'definition': CONTRACT['candidates'][candidate], 'branch': f'{arm}/{branch}',
            'threshold': repr(float(threshold)), 'threshold_float': float(threshold),
            'pool_size': len(pool_scores), 'pooled_confusion': counts, 'pooled_metrics': metrics(counts),
            'pool_names_sha256': object_sha([name for _, name in ordered]),
            'pool_scores_sha256': object_sha({name: repr(pool[(outer, name)]['score']) for outer, name in ordered}),
            'cross_check_independent_review': cross_check_statistics(pool_labels, pool_scores, threshold),
            'tie_break_trace_sha256': object_sha(trace),
            'calibration_note': 'threshold selection only; the pooled maximum F1 is not a generalization claim',
        }
    receipt = {
        'schema_version': 1, 'scope': SCOPE + '_calibration', 'pass': True,
        'rule': {
            'decision': 'score >= threshold',
            'tie_break': ['exact rational F1', 'recall', 'widest score-free plateau', 'lower representative'],
            'midpoint': 'adjacent representable floats without a representable midpoint use the upper endpoint; '
                        'rounding must never include a lower-scored sample',
            'pool': 'global pooled five-Eo source-OOF fixed branch scores (1100 images, each scored by a fit that excluded its source family)',
            'forbidden': ['official test images', 'model self-scoring on the training run', 'recall floor',
                          'per-source thresholds', 'epsilon merging of near scores'],
        },
        'basis': {'statistics_receipt_sha256': FROZEN['statistics_receipt_sha256'],
                  'predictions_csv_sha256': FROZEN['predictions_csv_sha256'],
                  'role_scores_sha256': FROZEN['role_scores_sha256'],
                  'independent_thresholds_sha256': FROZEN['independent_thresholds_sha256'],
                  'official_folds_csv_sha256': FROZEN['official_folds_csv_sha256'],
                  'official_labels_sha256': object_sha({name: labels[name] for name in sorted(labels)}),
                  'screening_f1_per_outer_overall': 0.9064906490649065,
                  'screening_note': 'the per-outer-threshold screening F1 stays the qualification figure'},
        'pool_identity': identity,
        'candidates': candidates,
        'frozen_at_utc': now_utc(), 'production_ready': sorted(candidates),
        'frozen_once': True,
    }
    out.mkdir(parents=True)
    write(out / 'calibration_20261007.json', receipt)
    print(json.dumps({'CALIBRATED': True, 'thresholds': {name: value['threshold'] for name, value in candidates.items()}},
                     ensure_ascii=False))
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--statistics-dir', required=True)
    parser.add_argument('--labels-csv', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--predictions-csv', help='Five-branch predictions CSV (default: frozen review path)')
    parser.add_argument('--role-scores', help='Five-Eo role scores JSON (default: frozen review path)')
    args = parser.parse_args()
    run(args.statistics_dir, args.labels_csv, args.out, args.predictions_csv, args.role_scores)


if __name__ == '__main__':
    main()
