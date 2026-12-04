"""derive: CPU recombination of the frozen branch outputs into candidate submissions.

Reads one fully valid attempt root (all shards VERIFIED, one binding set, mainline source,
environment and model package re-derived) plus the mainline merged C1 receipt, and writes
NEW portfolio-scope artifacts:

    candidates/V_external/submission_20261014.json   branch integer JSON, re-verified
    candidates/V_official/submission_20261014.json   branch integer JSON, re-verified
    candidates/V_OR/submission_20261014.json         both branches positive at their own
    candidates/V_AND/submission_20261014.json        frozen thresholds (optional, low prio)
    portfolio_manifest_20261014.json                 whitelist, formulas, SHAs, closure
    duplicates_20261014.json                         identical-mapping pairs (dedup rule)

V_official / V_external prefer the integer JSON the frozen entry itself wrote and
re-verify it against the raw scores recomputed from the branch CSV; the C1 merged outputs
are referenced as-is. Nothing here re-runs a visual model, touches the GPU or overwrites
an existing artifact directory. Engineering-mode plans are explicitly NOT official
results; `formal_test_inference_started` follows the plan mode.
"""
import json
from pathlib import Path

from .common import (BRANCH_CONTRACT, C1_THRESHOLD_REPR, CANDIDATE_REGISTRY, DERIVE_SCOPE,
                     MANIFEST_SCOPE, TEST_MANIFEST_SHA, InputError, check_branch_shard,
                     check_merged_c1_reference, duplicate_pairs, now_utc, object_sha,
                     portfolio_source_binding_stable, read, select_candidates, sha,
                     verify_attempt_closures, write)
from scripts.competition_execution_20261014.plan_stage import validate_plan

BOUNDARY_ENGINEERING = ('CPU derivation from frozen branch outputs of an engineering-mode '
                        'plan; this is NOT an official test result and NOT a submission '
                        'approval')
BOUNDARY_FORMAL = ('CPU derivation from frozen branch outputs of the formal 5313-image '
                   'attempt; a new portfolio-scope artifact, not the original single-model '
                   'receipt and not an independent acceptance')


def _registry_view(spec):
    view = {'kind': spec['kind'], 'formula': spec['formula'], 'optional': spec['optional'],
            'priority': spec['priority']}
    if spec['kind'] == 'branch':
        view['branch'] = spec['branch']
        view['threshold_repr'] = spec['threshold_repr']
    else:
        view['op'] = spec['op']
        view['threshold_old_repr'] = CANDIDATE_REGISTRY['V_official']['threshold_repr']
        view['threshold_ext_repr'] = CANDIDATE_REGISTRY['V_external']['threshold_repr']
    return view


def _read_branch_data(closure, plan, branch):
    """All shards of one branch: verified per-shard reads, merged scores and labels."""
    merged_scores, merged_labels, per_shard = {}, {}, []
    for shard in plan['shards']:
        got = check_branch_shard(closure['shard_dirs'][shard['name']], shard, branch)
        overlap = set(got['scores']) & set(merged_scores)
        if overlap:
            raise InputError('Branch %s repeats members across shards: %s'
                             % (branch, sorted(overlap)[:3]))
        merged_scores.update(got['scores'])
        merged_labels.update(got['labels'])
        per_shard.append({'shard': shard['name'], 'count': shard['count'],
                          'sources': got['sources']})
    plan_names = [name for shard in plan['shards'] for name in shard['names']]
    if sorted(merged_labels) != sorted(plan_names) or len(merged_labels) != plan['expect_count']:
        raise InputError('Branch %s merged membership: %d members, expected %d'
                         % (branch, len(merged_labels), plan['expect_count']))
    return {'scores': merged_scores, 'labels': merged_labels, 'shards': per_shard}


def compute_candidates(*, plan, plan_path, closure, run_root, selected, contract):
    """Pure derivation of every selected candidate document plus its receipt fields.

    No writes happen here; `derive_stage` persists the result and `verify_stage`
    recomputes it to byte-compare the stored outputs.
    """
    branches_needed = set()
    for name in selected:
        spec = CANDIDATE_REGISTRY[name]
        if spec['kind'] == 'branch':
            branches_needed.add(spec['branch'])
        else:
            branches_needed.update(('V_official', 'V_external'))
    branch_data = {}
    for branch in sorted(branches_needed):
        branch_data[branch] = _read_branch_data(closure, plan, branch)
    shards_by_name = {branch: {item['shard']: item['sources']
                               for item in branch_data[branch]['shards']}
                      for branch in branch_data}
    source_binding = portfolio_source_binding_stable()
    results = {}
    for name in selected:
        spec = CANDIDATE_REGISTRY[name]
        if spec['kind'] == 'branch':
            branch = spec['branch']
            document = {key: branch_data[branch]['labels'][key]
                        for key in sorted(branch_data[branch]['labels'])}
            thresholds = {'threshold': spec['threshold']}
            shards = branch_data[branch]['shards']
            anchor_note = BRANCH_CONTRACT[branch]['anchor_note']
        else:
            document = {}
            for key in sorted(branch_data['V_official']['labels']):
                old = branch_data['V_official']['labels'][key]
                ext = branch_data['V_external']['labels'][key]
                if spec['op'] == 'or':
                    document[key] = int(bool(old) or bool(ext))
                else:
                    document[key] = int(bool(old) and bool(ext))
            thresholds = {'V_official': spec['threshold_old'], 'V_external': spec['threshold_ext']}
            shards = [{'shard': shard['name'], 'count': shard['count'],
                       'sources': {'V_official': shards_by_name['V_official'][shard['name']],
                                   'V_external': shards_by_name['V_external'][shard['name']]}}
                      for shard in plan['shards']]
            anchor_note = ('recomputed on the CPU from both branches\u2019 raw scores at their '
                           'own frozen thresholds; new combination defined on 2026-10-14 and '
                           'not one of the 2026-10-11 accepted candidates')
        receipt = {'schema_version': 1, 'scope': DERIVE_SCOPE, 'pass': True,
                   'candidate': name, 'kind': spec['kind'], 'created_at_utc': now_utc(),
                   'mode': plan['mode'], 'formula': spec['formula'], 'thresholds': thresholds,
                   'plan_sha256': closure['plan_sha'], 'run_root': str(Path(run_root).resolve()),
                   'run_manifest_sha256': closure['run_manifest_sha256'],
                   'bindings': closure['bindings'], 'package': closure['package'],
                   'portfolio_source_binding': source_binding,
                   'images': len(document), 'labels_positive': sum(document.values()),
                   'names_sha256': object_sha(sorted(document)),
                   'shards': shards, 'anchor_note': anchor_note,
                   'boundary': (BOUNDARY_FORMAL if plan['mode'] == 'formal'
                                else BOUNDARY_ENGINEERING),
                   'formal_test_inference_started': plan['mode'] == 'formal',
                   'note': ('new competition_portfolio_20261014 artifact assembled on the CPU '
                            'from the frozen branch outputs; it is NOT the original '
                            'single-model receipt and NOT an independent acceptance')}
        results[name] = {'document': document, 'receipt': receipt}
    return results


def derive_stage(*, plan_path, run_root, out_dir, merged_receipt=None, candidates=None,
                 contract=None):
    plan = read(plan_path)
    validate_plan(plan, formal_manifest_sha=TEST_MANIFEST_SHA
                  if plan.get('mode') == 'formal' else None)
    closure = verify_attempt_closures(plan_path=plan_path, plan=plan, run_root=run_root,
                                      contract=contract)
    selected = select_candidates(candidates)
    results = compute_candidates(plan=plan, plan_path=plan_path, closure=closure,
                                 run_root=run_root, selected=selected, contract=contract)
    reference = None
    if merged_receipt is not None:
        reference = check_merged_c1_reference(merged_receipt, plan=plan,
                                              plan_sha=closure['plan_sha'],
                                              bindings=closure['bindings'])
    documents = {name: item['document'] for name, item in results.items()}
    if reference is not None:
        documents['C1'] = reference['document']
    duplicates = duplicate_pairs(documents)

    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise InputError('Preserve the existing output directory: ' + str(out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_candidates = {}
    for name in selected:
        item = results[name]
        candidate_dir = out_dir / 'candidates' / name
        submission_path = candidate_dir / 'submission_20261014.json'
        write(submission_path, item['document'])
        receipt = dict(item['receipt'])
        receipt['artifacts'] = {'submission_20261014.json': sha(submission_path)}
        receipt_path = candidate_dir / 'receipt_20261014.json'
        write(receipt_path, receipt)
        spec = CANDIDATE_REGISTRY[name]
        manifest_candidates[name] = {
            'kind': spec['kind'], 'formula': spec['formula'],
            'thresholds': receipt['thresholds'], 'optional': spec['optional'],
            'priority': spec['priority'], 'images': receipt['images'],
            'labels_positive': receipt['labels_positive'],
            'submission': {'path': 'candidates/%s/submission_20261014.json' % name,
                           'sha256': receipt['artifacts']['submission_20261014.json']},
            'receipt': {'path': 'candidates/%s/receipt_20261014.json' % name,
                        'sha256': sha(receipt_path)}}
    missing = [name for name, spec in CANDIDATE_REGISTRY.items()
               if not spec['optional'] and name not in selected]
    if reference is None:
        missing.append('C1_reference')
    manifest = {'schema_version': 1, 'scope': MANIFEST_SCOPE, 'pass': True,
                'created_at_utc': now_utc(), 'mode': plan['mode'],
                'plan_sha256': closure['plan_sha'], 'run_root': str(Path(run_root).resolve()),
                'run_manifest_sha256': closure['run_manifest_sha256'],
                'bindings': closure['bindings'], 'package': closure['package'],
                'portfolio_source_binding': portfolio_source_binding_stable(),
                'registry': {name: _registry_view(spec)
                             for name, spec in CANDIDATE_REGISTRY.items()},
                'selected': selected, 'candidates': manifest_candidates,
                'c1_reference': ({key: reference[key] for key in reference if key != 'document'}
                                 if reference is not None else None),
                'duplicates': 'duplicates_20261014.json', 'duplicate_pairs': duplicates,
                'complete': not missing, 'missing': missing,
                'c1_threshold_repr': C1_THRESHOLD_REPR,
                'boundary': (BOUNDARY_FORMAL if plan['mode'] == 'formal'
                             else BOUNDARY_ENGINEERING),
                'formal_test_inference_started': plan['mode'] == 'formal'}
    write(out_dir / 'portfolio_manifest_20261014.json', manifest)
    write(out_dir / 'duplicates_20261014.json',
          {'schema_version': 1, 'scope': MANIFEST_SCOPE + '_duplicates',
           'created_at_utc': now_utc(), 'pairs': duplicates,
           'note': ('identical file-name->label mappings are deduplication candidates for '
                    'upload; spacing/order/SHA differences do not make a different prediction')})
    print(json.dumps({'derive': 'PASS', 'mode': plan['mode'], 'candidates':
                      {name: {'labels_positive': manifest_candidates[name]['labels_positive'],
                              'sha256': manifest_candidates[name]['submission']['sha256']}
                       for name in selected},
                      'c1_reference': reference is not None,
                      'duplicate_pairs': duplicates, 'complete': manifest['complete']},
                     ensure_ascii=False), flush=True)
    return manifest
