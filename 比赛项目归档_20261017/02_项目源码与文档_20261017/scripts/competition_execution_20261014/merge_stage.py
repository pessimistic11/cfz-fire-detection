"""merge: deterministic full-set recombination of VERIFIED shards.

The merge refuses anything short of the complete plan: every shard of the plan must be
present, VERIFIED, carry the same bindings, and re-derive from bytes here before its rows
are accepted. Rows are sorted by original file name; the two probabilities and the single
frozen threshold are recomputed row by row and must equal the stored values. The merged
receipt is explicitly a new competition-day artifact, never a fake of the original
single-process C1 receipt. Baseline (equality gate) and reference (informational)
comparisons support the 31-image engineering equivalence check.
"""
import csv
import json
from pathlib import Path

from .common import (InputError, SUBMISSION_COLUMNS, TEST_MANIFEST_SHA, check_equal,
                     check_finite_unit, now_utc, object_sha, read, sha, source_binding,
                     verify_c1_package, write)
from .executor import BINDING_KEYS, default_contract, load_verified_shard
from .plan_stage import validate_plan


def _read_rows(path):
    with Path(path).open(encoding='utf8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    if not rows or list(rows[0]) != SUBMISSION_COLUMNS:
        raise InputError('CSV columns mismatch: %s' % path)
    return rows


def _compare_table(actual_rows, baseline_path):
    baseline_rows = _read_rows(baseline_path)
    actual = {row['file_name']: row for row in actual_rows}
    baseline = {row['file_name']: row for row in baseline_rows}
    if set(actual) != set(baseline):
        raise InputError('Comparison membership: missing=%d extra=%d'
                         % (len(set(baseline) - set(actual)), len(set(actual) - set(baseline))))
    worst = {'old_visual_score': 0.0, 'ext_visual_score': 0.0, 'c1_score': 0.0}
    label_changes, threshold_changes = 0, 0
    for name in sorted(actual):
        left, right = actual[name], baseline[name]
        for column in worst:
            worst[column] = max(worst[column], abs(float(left[column]) - float(right[column])))
        if int(left['label']) != int(right['label']):
            label_changes += 1
        if float(left['threshold']) != float(right['threshold']):
            threshold_changes += 1
    exact = all(value == 0.0 for value in worst.values()) and label_changes == 0 \
        and threshold_changes == 0
    return {'path': str(Path(baseline_path).resolve()), 'sha256': sha(baseline_path),
            'rows': len(actual), 'max_abs_difference': worst,
            'label_changes': label_changes, 'threshold_changes': threshold_changes,
            'exact': exact}


def merge_stage(*, plan_path, run_root, out_dir, baseline=None, reference=None, contract=None,
                verify_images=False, manifest_path=None):
    contract = contract or default_contract()
    plan = read(plan_path)
    validate_plan(plan, formal_manifest_sha=TEST_MANIFEST_SHA if plan.get('mode') == 'formal' else None)
    if plan['mode'] == 'formal' and not verify_images:
        raise InputError('Formal merge requires --verify-images (and --manifest): the full set '
                         'must be re-hashed from bytes during the merge; the fast path is for '
                         'engineering fixtures only')
    run_root = Path(run_root)
    if not run_root.is_dir():
        raise InputError('Run root does not exist: ' + str(run_root))
    lock_path = run_root / 'run.lock'
    if not lock_path.is_file():
        raise InputError('No run.lock; not a dispatcher attempt root: ' + str(run_root))
    from .common import pid_alive
    lock = read(lock_path)
    if pid_alive(lock.get('pid')):
        raise InputError('Execution still active in %s (pid %s); merge refuses half-written data'
                         % (run_root, lock.get('pid')))
    manifest_path_attempt = run_root / 'run_manifest_20261014.json'
    if not manifest_path_attempt.is_file():
        raise InputError('Attempt has no run manifest (aborted before shards): ' + str(run_root))
    run_manifest = read(manifest_path_attempt)
    if verify_images:
        if plan['mode'] != 'formal' or not manifest_path:
            raise InputError('--verify-images is only valid for the formal plan with a manifest')
        from .verify_stage import verify_inputs
        verify_inputs(plan, manifest_path=manifest_path)

    rows_by_shard = []
    receipt_bindings = {}
    shard_summaries = []
    packages = set()
    for shard in plan['shards']:
        shard_dir = run_root / 'chunks' / shard['name']
        try:
            state, stored, _rederived = load_verified_shard(shard_dir, shard=shard, contract=contract)
        except InputError as exc:
            raise InputError('Shard %s is not a fully valid VERIFIED shard (%s); merge needs '
                             'all %d shards' % (shard['name'], exc, plan['shard_count'])) from exc
        receipt_bindings[shard['name']] = tuple(stored.get(key) for key in BINDING_KEYS)
        packages.add(stored.get('entry', {}).get('package'))
        rows_by_shard.append(_read_rows(shard_dir / 'c1' / 'predictions_20261011.csv'))
        summary = {'shard': shard['name'], 'count': shard['count'],
                   'receipt_sha256': sha(shard_dir / 'shard_receipt_20261014.json'),
                   'shard_predictions_sha256': sha(shard_dir / 'c1' / 'predictions_20261011.csv'),
                   'state_sha256': sha(shard_dir / 'chunk_state.json')}
        if state.get('reused_from'):
            summary['reused_from'] = state['reused_from']
        shard_summaries.append(summary)
    unique_bindings = set(receipt_bindings.values())
    if len(unique_bindings) != 1:
        raise InputError('Shards carry %d distinct binding sets; mixed attempts are refused'
                         % len(unique_bindings))
    attempt_bindings = dict(zip(BINDING_KEYS, next(iter(unique_bindings))))
    run_bindings = run_manifest.get('bindings', {})
    for key in BINDING_KEYS:
        if run_bindings.get(key) != attempt_bindings.get(key):
            raise InputError('Run manifest %s differs from shard receipts' % key)

    # Byte and identity closure: the incoming plan file, the mode, the test manifest, the
    # dispatcher source, the environment object and the model package must all re-derive to
    # what the shards were bound to; anything else is a different attempt.
    plan_sha = sha(plan_path)
    if plan_sha != attempt_bindings['plan_sha256']:
        raise InputError('Incoming plan bytes (sha %s) differ from the attempt plan binding '
                         '(%s); merge accepts only the exact plan file the shards were bound to'
                         % (plan_sha, attempt_bindings['plan_sha256']))
    if run_bindings.get('mode') != plan['mode']:
        raise InputError('Run manifest mode %r differs from the plan mode %r'
                         % (run_bindings.get('mode'), plan['mode']))
    if plan['mode'] == 'formal':
        check_equal(run_bindings.get('test_manifest_sha256'), plan['manifest']['sha256'],
                    'Run manifest test manifest SHA vs plan')
        if attempt_bindings['acceptance_receipt_sha256'] is None:
            raise InputError('Formal merge requires an acceptance-bound attempt (no acceptance '
                             'receipt SHA in the shard bindings)')
    current_source_sha = source_binding()['source_sha256']
    if current_source_sha != attempt_bindings['source_sha256']:
        raise InputError('Dispatcher source changed since the attempt (current %s != attempt %s); '
                         'merge refuses a run produced by different source bytes'
                         % (current_source_sha, attempt_bindings['source_sha256']))
    environment_path = run_root / 'environment_20261014.json'
    if not environment_path.is_file() or \
            sha(environment_path) != run_manifest.get('environment_receipt_sha256'):
        raise InputError('Attempt environment receipt bytes != run manifest record')
    environment_receipt = read(environment_path)
    if object_sha(environment_receipt.get('core')) != attempt_bindings['environment_sha256']:
        raise InputError('Attempt environment core re-derivation != bound environment_sha256')
    if len(packages) != 1 or None in packages:
        raise InputError('Shard receipts do not agree on one package path: %r'
                         % sorted(str(item) for item in packages))
    verify_c1_package(Path(next(iter(packages))),
                      expect_logical=attempt_bindings['package_logical_sha256'],
                      expect_manifest_sha=attempt_bindings['combined_manifest_sha256'],
                      expect_threshold=contract['threshold'],
                      expect_branches=contract['branch_shas'])

    merged = [row for rows in rows_by_shard for row in rows]
    names = [row['file_name'] for row in merged]
    if len(names) != len(set(names)) or len(names) != plan['expect_count']:
        raise InputError('Merged membership: %d rows, %d unique, expected %d'
                         % (len(names), len(set(names)), plan['expect_count']))
    plan_names = {name for shard in plan['shards'] for name in shard['names']}
    if set(names) != plan_names:
        raise InputError('Merged members differ from the plan')
    merged.sort(key=lambda row: row['file_name'])
    if [row['file_name'] for row in merged] != sorted(plan_names):
        raise InputError('Merged order is not the ascending file-name order')

    document = {}
    for row in merged:
        name = row['file_name']
        old = check_finite_unit(row['old_visual_score'], 'Merged old score %s' % name)
        ext = check_finite_unit(row['ext_visual_score'], 'Merged ext score %s' % name)
        fused = check_finite_unit(row['c1_score'], 'Merged c1 score %s' % name)
        if row['threshold'] != contract['threshold_repr']:
            raise InputError('Merged threshold repr drifted: %s' % name)
        if fused != (old + ext) / 2.0:
            raise InputError('Merged fusion arithmetic mismatch: ' + name)
        label = int(fused >= contract['threshold'])
        if int(row['label']) != label:
            raise InputError('Merged label vs recomputed threshold: ' + name)
        document[name] = label

    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise InputError('Preserve the existing output directory: ' + str(out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = out_dir / 'predictions_20261014.csv'
    with predictions_path.open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=SUBMISSION_COLUMNS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(merged)
    submission_path = out_dir / 'submission_20261014.json'
    write(submission_path, {name: document[name] for name in sorted(document)})
    receipt = {'schema_version': 1, 'scope': 'competition_execution_20261014_merged',
               'pass': True,  # merge closures all passed and the outputs below were written;
                              # NOT an independent acceptance (D) and NOT a submission approval
               'created_at_utc': now_utc(), 'candidate': 'C1',
               'threshold_repr': contract['threshold_repr'],
               'formula': contract['fusion'], 'mode': plan['mode'],
               'images': len(document), 'labels_positive': sum(document.values()),
               'plan_sha256': plan_sha, 'names_sha256': object_sha(sorted(document)),
               'run_root': str(run_root.resolve()),
               'run_manifest_sha256': sha(manifest_path_attempt),
               'bindings': attempt_bindings,
               'shards': shard_summaries,
               'artifacts': {'predictions_20261014.csv': sha(predictions_path),
                             'submission_20261014.json': sha(submission_path)},
               'note': ('assembled from %d independent serial shard runs of the frozen C1 entry; '
                        'this is a new competition-day artifact and is NOT the original '
                        'single-process full-batch C1 receipt' % plan['shard_count']),
               'formal_test_inference_started': plan['mode'] == 'formal'}
    write(out_dir / 'merged_run_receipt_20261014.json', receipt)
    print(json.dumps({'merge': 'PASS', 'images': len(document),
                      'labels_positive': sum(document.values()),
                      'submission_sha256': receipt['artifacts']['submission_20261014.json']}),
          flush=True)
    if baseline or reference:
        equivalence = {'schema_version': 1, 'scope': 'competition_execution_20261014_equivalence',
                       'created_at_utc': now_utc(), 'candidate': 'C1',
                       'merged_predictions_sha256': receipt['artifacts']['predictions_20261014.csv'],
                       'merged_submission_sha256': receipt['artifacts']['submission_20261014.json'],
                       'baseline': _compare_table(merged, baseline) if baseline else None,
                       'reference': _compare_table(merged, reference) if reference else None,
                       'boundary': ('engineering equivalence material only; not a test-set score, '
                                    'not a substitute for the independent acceptance stage')}
        if baseline:
            equivalence['pass'] = equivalence['baseline']['exact']
            equivalence['gate'] = 'baseline_exact_equal'
        else:
            equivalence['pass'] = None
            equivalence['gate'] = 'reference_only_informational'
        write(out_dir / 'equivalence_20261014.json', equivalence)
        print(json.dumps({'equivalence': equivalence['gate'], 'pass': equivalence['pass'],
                          'baseline': equivalence['baseline'] and
                          {'exact': equivalence['baseline']['exact'],
                           'label_changes': equivalence['baseline']['label_changes'],
                           'max_abs_difference': equivalence['baseline']['max_abs_difference']}},
                         ensure_ascii=False), flush=True)
        if baseline and not equivalence['pass']:
            raise InputError('Baseline equivalence failed (exact equality required); '
                             'material preserved for review')
    return receipt
