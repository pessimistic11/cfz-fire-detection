"""verify: independent CPU re-derivation of the portfolio outputs from the same inputs.

Re-opens a derive output directory, re-runs the full attempt closure, recomputes every
selected candidate from the frozen branch outputs and byte-compares the stored artifacts,
receipts, duplicates report, completeness flag and C1 reference against that recomputation.
A verify receipt is written only when everything matches; any mismatch is refused with the
stored material left untouched for review.
"""
import json
from pathlib import Path

from .common import (BINDING_KEYS, CANDIDATE_REGISTRY, TEST_MANIFEST_SHA, VERIFY_SCOPE,
                     InputError, check_int_label_json, check_merged_c1_reference,
                     duplicate_pairs, now_utc, portfolio_source_binding_stable, read, sha,
                     verify_attempt_closures, write)
from .derive_stage import (BOUNDARY_ENGINEERING, BOUNDARY_FORMAL, _registry_view,
                           compute_candidates)
from scripts.competition_execution_20261014.plan_stage import validate_plan

VOLATILE_RECEIPT_KEYS = ('created_at_utc', 'artifacts')


def _stable(receipt):
    return {key: value for key, value in receipt.items() if key not in VOLATILE_RECEIPT_KEYS}


def _require_exact(actual, expected, what):
    """Recursive strict comparison: types must match exactly (no bool/int coercion)."""
    if type(actual) is not type(expected):
        raise InputError(what + ' type mismatch')
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            raise InputError(what + ' keys mismatch')
        for key in expected:
            _require_exact(actual[key], expected[key], what + '.' + key)
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise InputError(what + ' length mismatch')
        for index, value in enumerate(expected):
            _require_exact(actual[index], value, what + '[%d]' % index)
    elif actual != expected:
        raise InputError(what + ' differs from the frozen metadata')


def _resolve_inside(portfolio_dir, relative):
    path = (portfolio_dir / relative).resolve()
    if not path.is_relative_to(portfolio_dir.resolve()):
        raise InputError('Portfolio artifact path escapes the output directory: ' + relative)
    if not path.is_file():
        raise InputError('Portfolio artifact missing: ' + str(path))
    return path


def verify_stage(*, portfolio_dir, plan_path, run_root, merged_receipt=None, contract=None):
    portfolio_dir = Path(portfolio_dir)
    manifest_path = portfolio_dir / 'portfolio_manifest_20261014.json'
    if not manifest_path.is_file():
        raise InputError('No portfolio manifest in ' + str(portfolio_dir))
    manifest = read(manifest_path)
    if manifest.get('scope') != 'competition_portfolio_20261014_manifest' or \
            manifest.get('pass') is not True:
        raise InputError('Portfolio manifest scope/pass')
    plan = read(plan_path)
    validate_plan(plan, formal_manifest_sha=TEST_MANIFEST_SHA
                  if plan.get('mode') == 'formal' else None)
    closure = verify_attempt_closures(plan_path=plan_path, plan=plan, run_root=run_root,
                                      contract=contract)
    if manifest.get('plan_sha256') != closure['plan_sha'] or \
            manifest.get('run_manifest_sha256') != closure['run_manifest_sha256']:
        raise InputError('Manifest plan/run-manifest closure differs from the attempt')
    if manifest.get('mode') != plan['mode']:
        raise InputError('Manifest mode differs from the plan mode')
    for key in BINDING_KEYS:
        if manifest.get('bindings', {}).get(key) != closure['bindings'].get(key):
            raise InputError('Manifest binding %s differs from the attempt' % key)

    selected = manifest.get('selected')
    if not isinstance(selected, list) or not selected or \
            any(type(name) is not str for name in selected):
        raise InputError('Manifest selected must be a non-empty candidate-name list')
    if len(selected) != len(set(selected)):
        raise InputError('Manifest selected contains duplicate candidates')
    for name in selected:
        if name not in CANDIDATE_REGISTRY:
            raise InputError('Manifest selects unregistered candidate: ' + name)
    if not isinstance(manifest.get('candidates'), dict) or \
            set(manifest['candidates']) != set(selected):
        raise InputError('Manifest candidate records differ from selected candidates')
    # The manifest's own metadata must equal the frozen registry, the live dependency
    # identities and the generation contract; C and R2 read formulas, thresholds and
    # source identities from here, so a verify pass must cover them.
    _require_exact(manifest.get('registry'),
                   {name: _registry_view(spec) for name, spec in CANDIDATE_REGISTRY.items()},
                   'Manifest registry')
    _require_exact(manifest.get('portfolio_source_binding'), portfolio_source_binding_stable(),
                   'Manifest portfolio_source_binding')
    _require_exact(manifest.get('package'), closure['package'], 'Manifest package')
    _require_exact(manifest.get('run_root'), str(Path(run_root).resolve()), 'Manifest run_root')
    _require_exact(manifest.get('c1_threshold_repr'), '0.013605316169559956',
                   'Manifest C1 threshold')
    _require_exact(manifest.get('duplicates'), 'duplicates_20261014.json',
                   'Manifest duplicates path')
    _require_exact(manifest.get('formal_test_inference_started'), plan['mode'] == 'formal',
                   'Manifest formal flag')
    _require_exact(manifest.get('boundary'),
                   BOUNDARY_FORMAL if plan['mode'] == 'formal' else BOUNDARY_ENGINEERING,
                   'Manifest boundary')
    recomputed = compute_candidates(plan=plan, plan_path=plan_path, closure=closure,
                                    run_root=run_root, selected=selected, contract=contract)

    details = {}
    for name in selected:
        record = manifest.get('candidates', {}).get(name)
        if not isinstance(record, dict):
            raise InputError('Manifest candidate record missing: ' + name)
        spec = CANDIDATE_REGISTRY[name]
        expected_metadata = {
            'kind': spec['kind'], 'formula': spec['formula'],
            'thresholds': recomputed[name]['receipt']['thresholds'],
            'optional': spec['optional'], 'priority': spec['priority'],
            'images': recomputed[name]['receipt']['images'],
            'labels_positive': recomputed[name]['receipt']['labels_positive'],
        }
        for key, value in expected_metadata.items():
            _require_exact(record.get(key), value, 'Manifest candidate ' + name + '.' + key)
        submission_path = _resolve_inside(portfolio_dir, record['submission']['path'])
        receipt_path = _resolve_inside(portfolio_dir, record['receipt']['path'])
        document = check_int_label_json(read(submission_path), recomputed[name]['document'],
                                        'Candidate %s submission' % name)
        if document != recomputed[name]['document']:
            raise InputError('Candidate %s stored labels differ from the recomputation' % name)
        if sha(submission_path) != record['submission']['sha256']:
            raise InputError('Candidate %s submission bytes != manifest record' % name)
        receipt = read(receipt_path)
        if sha(receipt_path) != record['receipt']['sha256']:
            raise InputError('Candidate %s receipt bytes != manifest record' % name)
        if receipt.get('artifacts', {}).get('submission_20261014.json') != \
                record['submission']['sha256']:
            raise InputError('Candidate %s receipt artifact record != manifest' % name)
        if _stable(receipt) != _stable(recomputed[name]['receipt']):
            raise InputError('Candidate %s receipt differs from the recomputation' % name)
        details[name] = {'submission_sha256': record['submission']['sha256'],
                         'receipt_sha256': record['receipt']['sha256'],
                         'images': receipt['images'],
                         'labels_positive': receipt['labels_positive'],
                         'matches_recomputation': True}

    reference_record = manifest.get('c1_reference')
    c1_detail = None
    documents = {name: recomputed[name]['document'] for name in selected}
    if reference_record is None:
        if merged_receipt is not None:
            raise InputError('Manifest records no C1 reference, but --merged-receipt was '
                             'supplied; the manifest and inputs disagree')
    else:
        if merged_receipt is None:
            raise InputError('Manifest references the merged C1 outputs; pass --merged-receipt '
                             'to re-verify them')
        reference = check_merged_c1_reference(merged_receipt, plan=plan,
                                              plan_sha=closure['plan_sha'],
                                              bindings=closure['bindings'])
        for key in ('merged_receipt', 'artifacts'):
            if reference[key] != reference_record.get(key):
                raise InputError('C1 reference %s differs from the manifest record' % key)
        if reference['labels_positive'] != reference_record.get('labels_positive'):
            raise InputError('C1 reference positive count differs from the manifest record')
        documents['C1'] = reference['document']
        c1_detail = {'merged_receipt_sha256': reference['merged_receipt']['sha256'],
                     'submission_sha256': reference['artifacts']['submission_20261014.json'],
                     'predictions_sha256': reference['artifacts']['predictions_20261014.csv'],
                     'labels_positive': reference['labels_positive'], 'reverified': True}

    duplicates = duplicate_pairs(documents)
    stored_duplicates = read(portfolio_dir / 'duplicates_20261014.json')
    if stored_duplicates.get('pairs') != duplicates or \
            manifest.get('duplicate_pairs') != duplicates:
        raise InputError('Duplicates report differs from the recomputation')
    missing = [name for name, spec in CANDIDATE_REGISTRY.items()
               if not spec['optional'] and name not in selected]
    if reference_record is None:
        missing.append('C1_reference')
    if type(manifest.get('complete')) is not bool or manifest['complete'] != (not missing) or \
            sorted(manifest.get('missing', [])) != sorted(missing):
        raise InputError('Completeness flag differs from the recomputation')

    receipt = {'schema_version': 1, 'scope': VERIFY_SCOPE, 'pass': True,
               'created_at_utc': now_utc(), 'portfolio_dir': str(portfolio_dir.resolve()),
               'manifest_sha256': sha(manifest_path), 'plan_sha256': closure['plan_sha'],
               'run_root': str(Path(run_root).resolve()),
               'run_manifest_sha256': closure['run_manifest_sha256'],
               'bindings': closure['bindings'], 'mode': plan['mode'],
               'portfolio_source_binding': portfolio_source_binding_stable(),
               'candidates': details, 'c1_reference': c1_detail,
               'duplicates': {'pairs': duplicates, 'recomputed_equal': True},
               'complete': manifest['complete'],
               'boundary': ('CPU re-derivation check of the portfolio artifacts; this receipt '
                            'is not an independent acceptance and not a submission approval'),
               'formal_test_inference_started': plan['mode'] == 'formal'}
    write(portfolio_dir / 'verify_receipt_20261014.json', receipt)
    print(json.dumps({'verify': 'PASS', 'candidates': {name: details[name]['labels_positive']
                                                       for name in selected},
                      'c1_reference': c1_detail is not None,
                      'duplicate_pairs': duplicates, 'complete': manifest['complete']},
                     ensure_ascii=False), flush=True)
    return receipt
