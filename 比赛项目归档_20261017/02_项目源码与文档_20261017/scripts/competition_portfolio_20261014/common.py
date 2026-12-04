"""Shared constants and helpers for the competition-day CPU candidate portfolio tool.

The portfolio tool derives the pre-registered candidate submissions (V_external,
V_official, V_OR, optional V_AND) from the frozen branch outputs already saved by the
mainline shard dispatcher and verifies them independently on the CPU. It never loads a
model, never touches the GPU and never modifies the mainline package
(`scripts/competition_execution_20261014/`, frozen at its published source object). C1 is
referenced as-is from the mainline merged outputs; it is never re-derived here.

Every candidate is whitelisted with a fixed formula and fixed frozen threshold(s); any
name outside the registry is refused. Branch-derived candidates prefer the branch's own
integer JSON written by the frozen entry and re-verify it against the raw scores
recomputed from the branch CSV; binary candidates are recomputed from both branch CSVs.
"""
import csv
from pathlib import Path

from scripts.competition_execution_20261014 import common as mainline
from scripts.competition_execution_20261014.common import (TEST_MANIFEST_SHA, InputError,
                                                           object_sha, read, sha,
                                                           verify_c1_package, write)
from scripts.competition_execution_20261014.executor import (BINDING_KEYS, default_contract,
                                                             load_verified_shard)
from scripts.competition_execution_20261014.plan_stage import validate_plan

SCOPE = 'competition_portfolio_20261014'
DERIVE_SCOPE = SCOPE + '_derive'
VERIFY_SCOPE = SCOPE + '_verify'
MANIFEST_SCOPE = SCOPE + '_manifest'

V_EXTERNAL_THRESHOLD = 0.009277916047722101
V_EXTERNAL_THRESHOLD_REPR = '0.009277916047722101'
V_OFFICIAL_THRESHOLD = 0.014730332884937525
V_OFFICIAL_THRESHOLD_REPR = '0.014730332884937525'
C1_THRESHOLD = 0.013605316169559956
C1_THRESHOLD_REPR = '0.013605316169559956'

CANDIDATE_REGISTRY = {
    'V_external': {
        'kind': 'branch', 'branch': 'V_external', 'priority': 2, 'optional': False,
        'threshold': V_EXTERNAL_THRESHOLD, 'threshold_repr': V_EXTERNAL_THRESHOLD_REPR,
        'formula': 'ext_visual_score >= 0.009277916047722101'},
    'V_official': {
        'kind': 'branch', 'branch': 'V_official', 'priority': 3, 'optional': False,
        'threshold': V_OFFICIAL_THRESHOLD, 'threshold_repr': V_OFFICIAL_THRESHOLD_REPR,
        'formula': 'old_visual_score >= 0.014730332884937525'},
    'V_OR': {
        'kind': 'binary', 'op': 'or', 'priority': 4, 'optional': False,
        'threshold_old': V_OFFICIAL_THRESHOLD, 'threshold_ext': V_EXTERNAL_THRESHOLD,
        'formula': '(old_visual_score >= 0.014730332884937525) or '
                   '(ext_visual_score >= 0.009277916047722101)'},
    'V_AND': {
        'kind': 'binary', 'op': 'and', 'priority': 7, 'optional': True,
        'threshold_old': V_OFFICIAL_THRESHOLD, 'threshold_ext': V_EXTERNAL_THRESHOLD,
        'formula': '(old_visual_score >= 0.014730332884937525) and '
                   '(ext_visual_score >= 0.009277916047722101)'},
}
REFERENCE_CANDIDATE = 'C1'

BRANCH_CONTRACT = {
    'V_official': {
        'csv': 'detailed_scores.csv', 'score_column': 'visual_score',
        'label_column': 'prediction', 'json': 'submission.json', 'receipt': 'run_receipt.json',
        'csv_columns': ['file_name', 'visual_score', 'yn_score', 'candidate_score', 'threshold',
                        'prediction'],
        'receipt_count_key': 'n_images', 'receipt_positive_key': 'positive_predictions',
        'receipt_threshold_key': 'threshold', 'receipt_threshold_is_string': True,
        'receipt_submission_sha_key': None,
        'anchor_note': ('the frozen V_official receipt records no submission SHA; the integer '
                        'JSON is verified by recomputation from the anchored score CSV and by '
                        'the positive-count cross-check')},
    'V_external': {
        'csv': 'predictions_20261009.csv', 'score_column': 'visual_score',
        'label_column': 'label', 'json': 'submission_20261009.json',
        'receipt': 'predict_receipt_20261009.json',
        'csv_columns': ['file_name', 'visual_score', 'yn_3seed_mean', 'candidate', 'score',
                        'threshold', 'label'],
        'receipt_count_key': 'images', 'receipt_positive_key': 'labels',
        'receipt_threshold_key': 'threshold', 'receipt_threshold_is_string': False,
        'receipt_submission_sha_key': 'submission_sha256',
        'anchor_note': ('the frozen V_external receipt records submission_sha256; the integer '
                        'JSON bytes are SHA-anchored through the branch receipt chain')},
}


def now_utc():
    return mainline.now_utc()


def check_finite_unit(value, what):
    return mainline.check_finite_unit(value, what)


def pid_alive(pid):
    return mainline.pid_alive(pid)


def mainline_source_sha256():
    """The source object of the mainline dispatcher as it is on disk right now."""
    return mainline.source_binding()['source_sha256']


def portfolio_source_binding():
    """Deterministic SHA map of this portfolio package's own Python sources."""
    return mainline.source_binding(Path(__file__).resolve().parent)


def portfolio_source_binding_stable():
    """The source map without its volatile build timestamp (receipt-comparable)."""
    binding = portfolio_source_binding()
    return {'root': binding['root'], 'files': binding['files'],
            'source_sha256': binding['source_sha256']}


def read_rows(path, expected_columns, what):
    try:
        with Path(path).open(encoding='utf8', newline='') as handle:
            rows = list(csv.DictReader(handle))
    except OSError as exc:
        raise InputError('Cannot read %s: %s' % (what, path)) from exc
    if not rows or list(rows[0]) != expected_columns:
        raise InputError('%s columns mismatch: %s' % (what, path))
    return rows


def check_int_label_json(document, names, what):
    """Strict integer JSON: exact membership, plain int 0/1 values, nothing else."""
    if not isinstance(document, dict):
        raise InputError(what + ' must be a JSON object')
    if set(document) != set(names):
        missing = sorted(set(names) - set(document))[:3]
        extra = sorted(set(document) - set(names))[:3]
        raise InputError('%s membership mismatch; missing=%s extra=%s' % (what, missing, extra))
    for name, value in document.items():
        if type(value) is not int or value not in (0, 1):
            raise InputError('%s values must be plain int 0/1: %s=%r' % (what, name, value))
    return document


def check_branch_shard(shard_dir, shard, branch):
    """Read one shard's branch outputs; every check re-derives from the raw bytes.

    Returns {'scores': {name: float}, 'labels': {name: int}, 'sources': {...sha map...}}.
    """
    contract_branch = BRANCH_CONTRACT[branch]
    threshold = CANDIDATE_REGISTRY[branch]['threshold']
    threshold_repr = CANDIDATE_REGISTRY[branch]['threshold_repr']
    names = list(shard['names'])
    branch_dir = Path(shard_dir) / 'c1' / ('branch_' + branch)
    csv_path = branch_dir / contract_branch['csv']
    json_path = branch_dir / contract_branch['json']
    receipt_path = branch_dir / contract_branch['receipt']
    rows = read_rows(csv_path, contract_branch['csv_columns'],
                     'Shard %s %s CSV' % (shard['name'], branch))
    row_names = [row['file_name'] for row in rows]
    if len(row_names) != len(set(row_names)):
        raise InputError('Shard %s %s CSV has duplicate rows' % (shard['name'], branch))
    if set(row_names) != set(names) or len(row_names) != len(names):
        raise InputError('Shard %s %s CSV membership differs from the plan shard'
                         % (shard['name'], branch))
    scores, labels = {}, {}
    for row in rows:
        name = row['file_name']
        score = check_finite_unit(row[contract_branch['score_column']],
                                  'Shard %s %s score %s' % (shard['name'], branch, name))
        if row['threshold'] != threshold_repr:
            raise InputError('Shard %s %s threshold column drifted: %s=%r'
                             % (shard['name'], branch, name, row['threshold']))
        recomputed = int(score >= threshold)
        if row[contract_branch['label_column']] not in ('0', '1'):
            raise InputError('Shard %s %s label column value: %s=%r'
                             % (shard['name'], branch, name, row[contract_branch['label_column']]))
        if int(row[contract_branch['label_column']]) != recomputed:
            raise InputError('Shard %s %s CSV label vs recomputed threshold: %s'
                             % (shard['name'], branch, name))
        scores[name] = score
        labels[name] = recomputed
    document = check_int_label_json(read(json_path), names,
                                    'Shard %s %s integer JSON' % (shard['name'], branch))
    for name in names:
        if document[name] != labels[name]:
            raise InputError('Shard %s %s integer JSON differs from the recomputed labels: %s'
                             % (shard['name'], branch, name))
    receipt = read(receipt_path)
    if receipt.get('pass') is not True or receipt.get('candidate') != branch:
        raise InputError('Shard %s %s receipt pass/candidate' % (shard['name'], branch))
    if receipt.get(contract_branch['receipt_count_key']) != shard['count']:
        raise InputError('Shard %s %s receipt count %r != %d'
                         % (shard['name'], branch,
                            receipt.get(contract_branch['receipt_count_key']), shard['count']))
    recorded = receipt.get(contract_branch['receipt_threshold_key'])
    if contract_branch['receipt_threshold_is_string']:
        if recorded != threshold_repr:
            raise InputError('Shard %s %s receipt threshold %r != %r'
                             % (shard['name'], branch, recorded, threshold_repr))
    elif float(recorded) != threshold:
        raise InputError('Shard %s %s receipt threshold %r != %r'
                         % (shard['name'], branch, recorded, threshold))
    if receipt.get(contract_branch['receipt_positive_key']) != sum(document.values()):
        raise InputError('Shard %s %s receipt positive count != integer JSON sum'
                         % (shard['name'], branch))
    sha_key = contract_branch['receipt_submission_sha_key']
    if sha_key is not None:
        if receipt.get(sha_key) != sha(json_path):
            raise InputError('Shard %s %s integer JSON bytes != receipt %s'
                             % (shard['name'], branch, sha_key))
    return {'scores': scores, 'labels': labels,
            'sources': {'csv': {'path': str(csv_path), 'sha256': sha(csv_path)},
                        'json': {'path': str(json_path), 'sha256': sha(json_path)},
                        'receipt': {'path': str(receipt_path), 'sha256': sha(receipt_path)}}}


def check_formal_closure(run_bindings, plan, bindings, run_manifest):
    """Formal attempts must close over the frozen test manifest and the R acceptance.

    Split out so the CPU battery can exercise it directly; `verify_attempt_closures`
    calls it for formal-mode plans only (engineering plans are not formal results).
    """
    if run_bindings.get('test_manifest_sha256') != TEST_MANIFEST_SHA or \
            plan['manifest']['sha256'] != TEST_MANIFEST_SHA:
        raise InputError('Formal attempt test manifest closure failed (bound %r, plan %r, '
                         'frozen %s)' % (run_bindings.get('test_manifest_sha256'),
                                         plan['manifest'].get('sha256'), TEST_MANIFEST_SHA))
    if run_manifest.get('formal_gate') != 'satisfied':
        raise InputError('Formal attempt has no satisfied acceptance gate (formal_gate=%r)'
                         % run_manifest.get('formal_gate'))
    if bindings.get('acceptance_receipt_sha256') is None:
        raise InputError('Formal attempt is not acceptance-bound; the portfolio tool refuses '
                         'formal derivation without the R acceptance binding')


def verify_attempt_closures(*, plan_path, plan, run_root, contract=None):
    """The mainline-equivalent closure for a CPU reader of an attempt root.

    Every shard must be a fully valid VERIFIED shard of the mainline dispatcher, all
    shards must carry one binding set equal to the run manifest, the incoming plan bytes
    must be the bound plan, the dispatcher source, environment and model package must
    re-derive, and a formal attempt must be acceptance-bound. Anything else is a
    different attempt and is refused.
    """
    contract = contract or default_contract()
    run_root = Path(run_root)
    if not run_root.is_dir():
        raise InputError('Run root does not exist: ' + str(run_root))
    lock_path = run_root / 'run.lock'
    if not lock_path.is_file():
        raise InputError('No run.lock; not a dispatcher attempt root: ' + str(run_root))
    lock = read(lock_path)
    if pid_alive(lock.get('pid')):
        raise InputError('Execution still active in %s (pid %s); the portfolio tool refuses '
                         'half-written data' % (run_root, lock.get('pid')))
    manifest_path = run_root / 'run_manifest_20261014.json'
    if not manifest_path.is_file():
        raise InputError('Attempt has no run manifest: ' + str(run_root))
    run_manifest = read(manifest_path)
    shard_dirs, receipt_bindings, packages = {}, {}, set()
    for shard in plan['shards']:
        shard_dir = run_root / 'chunks' / shard['name']
        try:
            _state, stored, _rederived = load_verified_shard(shard_dir, shard=shard,
                                                             contract=contract)
        except InputError as exc:
            raise InputError('Shard %s is not a fully valid VERIFIED shard (%s); the portfolio '
                             'tool needs all %d shards' % (shard['name'], exc,
                                                           plan['shard_count'])) from exc
        shard_dirs[shard['name']] = shard_dir
        receipt_bindings[shard['name']] = tuple(stored.get(key) for key in BINDING_KEYS)
        packages.add(stored.get('entry', {}).get('package'))
    unique_bindings = set(receipt_bindings.values())
    if len(unique_bindings) != 1:
        raise InputError('Shards carry %d distinct binding sets; mixed attempts are refused'
                         % len(unique_bindings))
    bindings = dict(zip(BINDING_KEYS, next(iter(unique_bindings))))
    run_bindings = run_manifest.get('bindings', {})
    for key in BINDING_KEYS:
        if run_bindings.get(key) != bindings.get(key):
            raise InputError('Run manifest %s differs from shard receipts' % key)
    plan_sha = sha(plan_path)
    if plan_sha != bindings['plan_sha256']:
        raise InputError('Incoming plan bytes (sha %s) differ from the attempt plan binding '
                         '(%s)' % (plan_sha, bindings['plan_sha256']))
    if run_bindings.get('mode') != plan['mode']:
        raise InputError('Run manifest mode %r differs from the plan mode %r'
                         % (run_bindings.get('mode'), plan['mode']))
    if plan['mode'] == 'formal':
        check_formal_closure(run_bindings, plan, bindings, run_manifest)
    current_source = mainline_source_sha256()
    if current_source != bindings['source_sha256']:
        raise InputError('Mainline dispatcher source changed since the attempt (current %s != '
                         'attempt %s); the portfolio tool refuses' % (current_source,
                                                                     bindings['source_sha256']))
    environment_path = run_root / 'environment_20261014.json'
    if not environment_path.is_file() or \
            sha(environment_path) != run_manifest.get('environment_receipt_sha256'):
        raise InputError('Attempt environment receipt bytes != run manifest record')
    if object_sha(read(environment_path).get('core')) != bindings['environment_sha256']:
        raise InputError('Attempt environment core re-derivation != bound environment_sha256')
    if len(packages) != 1 or None in packages:
        raise InputError('Shard receipts do not agree on one package path: %r'
                         % sorted(str(item) for item in packages))
    package = Path(next(iter(packages)))
    verify_c1_package(package, expect_logical=bindings['package_logical_sha256'],
                      expect_manifest_sha=bindings['combined_manifest_sha256'],
                      expect_threshold=contract['threshold'],
                      expect_branches=contract['branch_shas'])
    return {'bindings': bindings, 'run_manifest': run_manifest, 'plan_sha': plan_sha,
            'run_manifest_sha256': sha(manifest_path), 'shard_dirs': shard_dirs,
            'package': str(package)}


def select_candidates(candidates):
    """Explicit whitelist: None selects every registered candidate; unknown names refuse."""
    if candidates is None:
        return [name for name, spec in sorted(CANDIDATE_REGISTRY.items(),
                                              key=lambda item: item[1]['priority'])]
    selected = []
    for name in candidates:
        if name not in CANDIDATE_REGISTRY:
            raise InputError('Candidate %r is not in the fixed registry; the portfolio tool '
                             'never derives unregistered candidates' % name)
        if name not in selected:
            selected.append(name)
    if not selected:
        raise InputError('No candidates selected')
    return selected


def check_merged_c1_reference(merged_receipt_path, *, plan, plan_sha, bindings):
    """Verify the mainline merged C1 outputs as-is (reference, never re-derived)."""
    merged_receipt_path = Path(merged_receipt_path)
    if merged_receipt_path.is_dir():
        merged_receipt_path = merged_receipt_path / 'merged_run_receipt_20261014.json'
    if not merged_receipt_path.is_file():
        raise InputError('Merged C1 receipt not found: ' + str(merged_receipt_path))
    receipt = read(merged_receipt_path)
    if receipt.get('pass') is not True or receipt.get('candidate') != REFERENCE_CANDIDATE:
        raise InputError('Merged C1 receipt pass/candidate')
    if receipt.get('plan_sha256') != plan_sha:
        raise InputError('Merged C1 receipt plan bytes differ from the plan binding')
    for key in BINDING_KEYS:
        if receipt.get('bindings', {}).get(key) != bindings.get(key):
            raise InputError('Merged C1 receipt %s differs from the attempt bindings' % key)
    merged_dir = merged_receipt_path.parent
    submission_path = merged_dir / 'submission_20261014.json'
    predictions_path = merged_dir / 'predictions_20261014.csv'
    artifacts = receipt.get('artifacts', {})
    if artifacts.get('submission_20261014.json') != sha(submission_path) or \
            artifacts.get('predictions_20261014.csv') != sha(predictions_path):
        raise InputError('Merged C1 artifacts bytes != receipt record')
    names = [name for shard in plan['shards'] for name in shard['names']]
    document = check_int_label_json(read(submission_path), names, 'Merged C1 submission')
    rows = read_rows(predictions_path,
                     ['file_name', 'old_visual_score', 'ext_visual_score', 'c1_score',
                      'threshold', 'label'], 'Merged C1 predictions')
    row_names = [row['file_name'] for row in rows]
    if len(row_names) != len(set(row_names)) or set(row_names) != set(names):
        raise InputError('Merged C1 predictions membership differs from the plan')
    for row in rows:
        name = row['file_name']
        fused = check_finite_unit(row['c1_score'], 'Merged C1 score %s' % name)
        if row['threshold'] != C1_THRESHOLD_REPR:
            raise InputError('Merged C1 threshold repr drifted: %s' % name)
        if int(row['label']) != int(fused >= C1_THRESHOLD) or document[name] != int(row['label']):
            raise InputError('Merged C1 label vs recomputed threshold: %s' % name)
    return {'kind': 'reference', 'merged_dir': str(merged_dir.resolve()),
            'merged_receipt': {'path': str(merged_receipt_path.resolve()),
                               'sha256': sha(merged_receipt_path)},
            'artifacts': {'submission_20261014.json': sha(submission_path),
                          'predictions_20261014.csv': sha(predictions_path)},
            'labels_positive': sum(document.values()),
            'note': 'original mainline merged outputs referenced as-is; never re-derived here',
            'document': {name: document[name] for name in sorted(document)}}


def duplicate_pairs(documents):
    """Pairs of candidates whose file-name -> integer-label mapping is identical."""
    pairs = []
    names = sorted(documents)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            if documents[left] == documents[right]:
                pairs.append({'candidates': [left, right], 'rows': len(documents[left])})
    return pairs
