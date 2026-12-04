"""run / resume: single-executor shard dispatch of the frozen C1 entry.

One process, one run root, one atomic lock (owner, PID, start time recorded). Shards run
strictly serially; each call invokes the original frozen entry
`scripts.c1_combined_delivery_20261011.run_c1 run --package PKG --images LIST --out OUT`
in a subprocess with the same environment the accepted toolkit used. A shard becomes
VERIFIED only after the entry exits zero and every branch/C1 receipt, CSV and JSON
re-derives here. `resume` re-verifies and copies only fully valid VERIFIED shards from a
previous attempt root; corrupt, RUNNING or half-written shards are re-run in the new
attempt and the old scene is never modified.
"""
import csv
import getpass
import json
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path

from .common import (BRANCH_PACK_SHAS, BRANCH_PREDICTIONS, C1_ENTRY_MODULE, C1_FUSION,
                     C1_LOGICAL_SHA, C1_MANIFEST_SHA, C1_THRESHOLD, C1_THRESHOLD_REPR,
                     DEVICE_LOCK_DEFAULT, ExecutionFailure, FROZEN_RUNTIME_LOCK, InputError,
                     LockRefused, SUBMISSION_COLUMNS, TEST_MANIFEST_SHA, acquire_device_lock,
                     acquire_lock, check_equal, check_finite_unit, now_utc, object_sha, read,
                     release_device_lock, sha, source_binding, verify_c1_package, write)
from .plan_stage import validate_plan
from .verify_stage import (check_acceptance_bindings, check_acceptance_structure,
                           run_env_probe, verify_inputs)

SHARD_SCOPE = 'competition_execution_20261014_shard'
RUN_MANIFEST_SCOPE = 'competition_execution_20261014_run'
LOCK_SCOPE = 'competition_execution_20261014_lock'
DEVICE_LOCK_SCOPE = 'competition_execution_20261014_device_lock'


def default_contract(**overrides):
    contract = {'threshold': C1_THRESHOLD, 'threshold_repr': C1_THRESHOLD_REPR,
                'logical_sha': C1_LOGICAL_SHA, 'manifest_sha': C1_MANIFEST_SHA,
                'fusion': C1_FUSION, 'branch_shas': dict(BRANCH_PACK_SHAS),
                'runtime_lock': dict(FROZEN_RUNTIME_LOCK),
                'require_external_lock': True, 'require_members': None}
    contract.update(overrides)
    return contract


def frozen_package_expectations():
    """What the CLI always enforces for the real C1 package; the battery overrides it."""
    return {'expect_logical': C1_LOGICAL_SHA, 'expect_manifest_sha': C1_MANIFEST_SHA,
            'expect_threshold': C1_THRESHOLD, 'expect_branches': dict(BRANCH_PACK_SHAS)}


def _read_csv_rows(path):
    try:
        with Path(path).open(encoding='utf8', newline='') as handle:
            return list(csv.DictReader(handle))
    except OSError as exc:
        raise InputError('Cannot read CSV: ' + str(path)) from exc


def _check_runtime_lock(lock, contract, branch, problems):
    frozen = contract['runtime_lock']
    if not isinstance(lock, dict):
        problems.append('%s: runtime_lock missing' % branch)
        return None
    excerpt = {key: lock.get(key) for key in ['python', 'torch', 'transformers', 'cuda',
                                              'bf16_supported', 'matmul_tf32', 'cudnn_tf32',
                                              'attention', 'eval_mode']}
    if not str(lock.get('python', '')).startswith(frozen['python_prefix']):
        problems.append('%s: python %r' % (branch, lock.get('python')))
    for key in ['torch', 'transformers', 'cuda', 'attention']:
        if lock.get(key) != frozen[key]:
            problems.append('%s: %s %r != %r' % (branch, key, lock.get(key), frozen[key]))
    for key in ['matmul_tf32', 'cudnn_tf32']:
        if lock.get(key) is not False:
            problems.append('%s: %s must be False, got %r' % (branch, key, lock.get(key)))
    if lock.get('bf16_supported') is not True:
        problems.append('%s: bf16_supported %r' % (branch, lock.get('bf16_supported')))
    if lock.get('eval_mode') is not True:
        problems.append('%s: eval_mode %r' % (branch, lock.get('eval_mode')))
    return excerpt


def verify_shard_outputs(shard_dir, *, shard, contract, with_input_list=True):
    """Re-derive a shard's frozen outputs from bytes; any mismatch raises InputError.

    Returns the evidence receipt (artifact SHA map plus measured facts). This function is
    the only place a shard becomes trustworthy - run, resume and merge all call it on
    material that already exists on disk, not on freshly written values.
    """
    shard_dir = Path(shard_dir)
    names = list(shard['names'])
    expected = set(names)
    problems = []
    c1 = shard_dir / 'c1'
    receipt_c1 = read(c1 / 'run_receipt_20261011.json')
    if receipt_c1.get('pass') is not True or receipt_c1.get('candidate') != 'C1':
        problems.append('C1 receipt pass/candidate')
    if str(receipt_c1.get('threshold')) != contract['threshold_repr']:
        problems.append('C1 receipt threshold %r' % receipt_c1.get('threshold'))
    if receipt_c1.get('combined_pack_sha256') != contract['logical_sha']:
        problems.append('C1 receipt logical pack identity')
    if receipt_c1.get('combined_manifest_sha256') != contract['manifest_sha']:
        problems.append('C1 receipt combined manifest identity')
    if receipt_c1.get('images') != len(names):
        problems.append('C1 receipt image count %r != %d' % (receipt_c1.get('images'), len(names)))
    if receipt_c1.get('formula') != contract['fusion']:
        problems.append('C1 receipt fusion formula')
    if problems:
        raise InputError('Shard %s C1 receipt: %s' % (shard['name'], '; '.join(problems)))

    submission_path = c1 / 'submission_20261011.json'
    predictions_path = c1 / 'predictions_20261011.csv'
    if sha(submission_path) != receipt_c1.get('submission_sha256'):
        raise InputError('Shard %s submission bytes != receipt' % shard['name'])
    if sha(predictions_path) != receipt_c1.get('predictions_sha256'):
        raise InputError('Shard %s predictions bytes != receipt' % shard['name'])

    submission = read(submission_path)
    if not isinstance(submission, dict) or set(submission) != expected:
        raise InputError('Shard %s submission membership' % shard['name'])
    for name, value in submission.items():
        if type(value) is not int or value not in (0, 1):
            raise InputError('Shard %s submission label type/value: %s=%r'
                             % (shard['name'], name, value))

    rows = _read_csv_rows(predictions_path)
    if not rows or list(rows[0]) != SUBMISSION_COLUMNS:
        raise InputError('Shard %s predictions CSV columns: %r' % (shard['name'],
                                                                   list(rows[0]) if rows else None))
    row_names = [row['file_name'] for row in rows]
    if len(row_names) != len(names) or set(row_names) != expected:
        raise InputError('Shard %s predictions membership' % shard['name'])
    for row in rows:
        name = row['file_name']
        old = check_finite_unit(row['old_visual_score'], 'Shard %s old score %s' % (shard['name'], name))
        ext = check_finite_unit(row['ext_visual_score'], 'Shard %s ext score %s' % (shard['name'], name))
        fused = check_finite_unit(row['c1_score'], 'Shard %s c1 score %s' % (shard['name'], name))
        if row['threshold'] != contract['threshold_repr']:
            raise InputError('Shard %s row threshold repr drift: %s=%r'
                             % (shard['name'], name, row['threshold']))
        if fused != (old + ext) / 2.0:
            raise InputError('Shard %s fusion arithmetic: %s' % (shard['name'], name))
        if row['label'] not in ('0', '1'):
            raise InputError('Shard %s row label value: %s=%r' % (shard['name'], name, row['label']))
        if int(row['label']) != int(fused >= contract['threshold']):
            raise InputError('Shard %s label vs threshold: %s' % (shard['name'], name))
        if int(row['label']) != submission[name]:
            raise InputError('Shard %s CSV/JSON label mismatch: %s' % (shard['name'], name))

    branch_info = receipt_c1.get('branches', {})
    branch_excerpts = {}
    branch_problems = []
    for branch, (csv_name, score_column, receipt_name) in BRANCH_PREDICTIONS.items():
        info = branch_info.get(branch)
        if not isinstance(info, dict):
            branch_problems.append('%s: branches entry missing' % branch)
            continue
        if info.get('pack_sha256') != contract['branch_shas'][branch]:
            branch_problems.append('%s: pack identity drift' % branch)
        receipt_path = c1 / ('branch_' + branch) / receipt_name
        if not receipt_path.is_file() or sha(receipt_path) != info.get('receipt_sha256'):
            branch_problems.append('%s: branch receipt bytes != wrapper record' % branch)
        local_log = c1 / ('branch_' + branch + '_branch_run.log')
        if info.get('log_sha256'):
            if not local_log.is_file() or sha(local_log) != info.get('log_sha256'):
                branch_problems.append('%s: branch log bytes != wrapper record' % branch)
        branch_receipt = read(receipt_path)
        if branch_receipt.get('pass') is not True or branch_receipt.get('pack_sha256') != \
                contract['branch_shas'][branch]:
            branch_problems.append('%s: branch receipt identity' % branch)
        branch_rows = _read_csv_rows(c1 / ('branch_' + branch) / csv_name)
        branch_names = [row['file_name'] for row in branch_rows]
        if len(branch_names) != len(names) or set(branch_names) != expected:
            branch_problems.append('%s: branch CSV membership' % branch)
        column = 'old_visual_score' if branch == 'V_official' else 'ext_visual_score'
        by_name = {row['file_name']: row for row in branch_rows}
        for row in rows:
            check_finite_unit(by_name[row['file_name']][score_column],
                              '%s branch score %s' % (branch, row['file_name']))
            if float(by_name[row['file_name']][score_column]) != float(row[column]):
                branch_problems.append('%s: branch score != fused row column: %s'
                                       % (branch, row['file_name']))
                break
        lock = branch_receipt.get('runtime_lock')
        if lock is None:
            if branch == 'V_external' and contract['require_external_lock']:
                branch_problems.append('V_external: runtime_lock missing (frozen receipt requires it)')
            branch_excerpts[branch] = None
        else:
            excerpt = _check_runtime_lock(lock, contract, branch, branch_problems)
            branch_excerpts[branch] = excerpt
    if branch_problems:
        raise InputError('Shard %s branches: %s' % (shard['name'], '; '.join(branch_problems[:6])))

    artifacts = {'c1/predictions_20261011.csv': sha(predictions_path),
                 'c1/submission_20261011.json': sha(submission_path),
                 'c1/run_receipt_20261011.json': sha(c1 / 'run_receipt_20261011.json')}
    for branch, (csv_name, _column, receipt_name) in BRANCH_PREDICTIONS.items():
        artifacts['c1/branch_%s/%s' % (branch, csv_name)] = sha(c1 / ('branch_' + branch) / csv_name)
        artifacts['c1/branch_%s/%s' % (branch, receipt_name)] = sha(c1 / ('branch_' + branch) / receipt_name)
    log_path = shard_dir / 'c1_run.log'
    if log_path.is_file():
        artifacts['c1_run.log'] = sha(log_path)
    images_path = shard_dir / 'chunk_images_20261014.json'
    inputs = None
    if images_path.is_file():
        paths = read(images_path)
        if [Path(entry).name for entry in paths] != names:
            raise InputError('Shard %s chunk image list membership/order' % shard['name'])
        artifacts['chunk_images_20261014.json'] = sha(images_path)
        inputs = {'images_list_sha256': sha(images_path), 'count': len(paths)}
    elif with_input_list:
        raise InputError('Shard %s chunk image list missing' % shard['name'])
    if contract.get('require_members') is not None and \
            receipt_c1.get('images') != contract['require_members']:
        raise InputError('Shard %s expected %d members' % (shard['name'], contract['require_members']))
    return {'scope': SHARD_SCOPE, 'state': 'VERIFIED', 'shard': shard['name'],
            'index': shard['index'], 'count': len(names), 'names_sha256': object_sha(names),
            'candidate': 'C1', 'threshold_repr': contract['threshold_repr'],
            'artifacts': artifacts, 'inputs': inputs,
            'branch_runtime_lock': branch_excerpts,
            'c1_result': {'labels_positive': sum(submission.values()),
                          'timings': receipt_c1.get('timings'),
                          'peak_vram_mib': receipt_c1.get('peak_vram_mib')},
            'verified_at_utc': now_utc()}


BINDING_KEYS = ['plan_sha256', 'package_logical_sha256', 'combined_manifest_sha256',
                'source_sha256', 'environment_sha256', 'acceptance_receipt_sha256',
                'entry_module', 'python']


def load_verified_shard(shard_dir, *, shard, contract, expect_state='VERIFIED'):
    """Read + cross-check an existing shard: state, stored receipt, bytes re-derivation.

    Returns (state, stored_receipt, rederived_receipt). The stored receipt's artifact map
    must equal the freshly re-derived one, so a forged receipt cannot survive even when
    its own bytes and the state file agree with each other.
    """
    shard_dir = Path(shard_dir)
    state = read(shard_dir / 'chunk_state.json')
    if state.get('state') != expect_state:
        raise InputError('Shard %s state is %r, not %s' % (shard['name'], state.get('state'),
                                                          expect_state))
    stored_path = shard_dir / 'shard_receipt_20261014.json'
    stored = read(stored_path)
    if sha(stored_path) != state.get('receipt_sha256'):
        raise InputError('Shard %s stored receipt bytes != state record' % shard['name'])
    for key in BINDING_KEYS:
        if key in state and state.get(key) != stored.get(key):
            raise InputError('Shard %s state binding %s differs from its receipt; the state '
                             'file and the receipt must describe the same attempt'
                             % (shard['name'], key))
    rederived = verify_shard_outputs(shard_dir, shard=shard, contract=contract)
    if stored.get('artifacts') != rederived['artifacts']:
        raise InputError('Shard %s stored receipt artifacts != re-derived evidence' % shard['name'])
    if stored.get('count') != shard['count'] or stored.get('names_sha256') != shard['names_sha256']:
        raise InputError('Shard %s stored receipt membership' % shard['name'])
    return state, stored, rederived


def _assert_bindings_equal(actual, expected, what):
    mismatches = {key: {'want': expected.get(key), 'got': actual.get(key)}
                  for key in BINDING_KEYS if actual.get(key) != expected.get(key)}
    if mismatches:
        raise InputError('%s bindings differ from this attempt: %s'
                         % (what, json.dumps(mismatches, ensure_ascii=False)))


def _load_root_lock(run_root, *, stage):
    run_root = Path(run_root)
    lock_path = run_root / 'run.lock'
    if not lock_path.is_file():
        raise InputError('No run.lock in %s; not a dispatcher attempt root' % run_root)
    lock = read(lock_path)
    from .common import pid_alive
    if pid_alive(lock.get('pid')):
        raise LockRefused('Run root %s is owned by an active executor (pid %s, %s); %s refuses.'
                          % (run_root, lock.get('pid'), lock.get('owner'), stage))
    return lock


def _fresh_root(run_root, *, stage):
    run_root = Path(run_root)
    lock_path = run_root / 'run.lock'
    if lock_path.is_file():
        # Existing lock: the refusal message must distinguish an active executor from a
        # dead one (resume path), so route through the atomic lock helper.
        acquire_lock(lock_path, {})
    if run_root.exists() and any(run_root.iterdir()):
        raise InputError('Run root exists and is not empty; preserve it and choose a new '
                         'attempt root: ' + str(run_root))
    run_root.mkdir(parents=True, exist_ok=True)
    lock_document = {'schema_version': 1, 'scope': LOCK_SCOPE, 'owner': getpass.getuser(),
                     'pid': os.getpid(), 'host': platform.node(), 'stage': stage,
                     'started_at_utc': now_utc(), 'run_root': str(run_root.resolve())}
    acquire_lock(lock_path, lock_document)
    return run_root, lock_document


def _append_progress(run_root, event):
    path = Path(run_root) / 'progress_20261014.jsonl'
    with path.open('a', encoding='utf-8', newline='') as handle:
        handle.write(json.dumps({'at_utc': now_utc(), **event}, ensure_ascii=False) + '\n')


def _preflight(*, plan_path, plan, manifest_path, package, acceptance, python, run_root,
               gpu_mode, images_root, skip_images, module_root, entry_module,
               expect_package=None):
    """Shared checks before a shard can run; returns the attempt binding view."""
    expect_package = expect_package or frozen_package_expectations()
    if plan['mode'] == 'formal':
        if acceptance is None:
            raise InputError('Formal-mode inference requires the R review acceptance receipt '
                             '(--acceptance); nothing is run without it.')
        if entry_module != C1_ENTRY_MODULE:
            raise InputError('Formal mode refuses an entry-module override: ' + str(entry_module))
    elif entry_module != C1_ENTRY_MODULE and plan['mode'] != 'engineering':
        raise InputError('Entry override is only allowed for engineering plans')
    acceptance_result = None
    if acceptance is not None:
        check_acceptance_structure(read(acceptance))
    package = Path(package)
    verify_c1_package(package, **expect_package)
    source = source_binding(module_root)
    environment = run_env_probe(python, run_root / 'environment_20261014.json', gpu_mode=gpu_mode,
                                module_root=module_root)
    if plan['mode'] == 'formal':
        test_manifest_sha = sha(manifest_path)
        check_equal(test_manifest_sha, TEST_MANIFEST_SHA, 'Frozen test manifest SHA')
        check_equal(test_manifest_sha, plan['manifest']['sha256'], 'Manifest SHA vs plan')
    else:
        test_manifest_sha = plan['manifest'].get('sha256')
    actual = {'plan_sha256': sha(plan_path), 'test_manifest_sha256': test_manifest_sha,
              'combined_manifest_sha256': sha(package / 'combined_manifest_20261011.json'),
              'combined_pack_sha256': expect_package['expect_logical'],
              'source_sha256': source['source_sha256'],
              'environment_sha256': environment['environment_sha256']}
    if acceptance is not None:
        acceptance_result = check_acceptance_bindings(read(acceptance), actual)
        acceptance_result['receipt_sha256'] = sha(acceptance)
    inputs = verify_inputs(plan, manifest_path=manifest_path, images_root=images_root,
                          skip_images=skip_images)
    binding_view = _binding_view(plan_path=plan_path, plan=plan, package=package,
                                 source=source, environment=environment,
                                 acceptance=acceptance, entry_module=entry_module, python=python,
                                 expect_package=expect_package)
    return {'bindings': binding_view, 'acceptance_result': acceptance_result, 'inputs': inputs,
            'environment': environment, 'source': source}


def _binding_view(*, plan_path, plan, package, source, environment, acceptance, entry_module,
                  python, expect_package=None):
    expect_package = expect_package or frozen_package_expectations()
    return {'plan_sha256': sha(plan_path),
            'package_logical_sha256': expect_package['expect_logical'],
            'combined_manifest_sha256': sha(Path(package) / 'combined_manifest_20261011.json'),
            'source_sha256': source['source_sha256'],
            'environment_sha256': environment['environment_sha256'],
            'acceptance_receipt_sha256': sha(acceptance) if acceptance is not None else None,
            'entry_module': entry_module,
            'python': str(python),
            'mode': plan['mode'],
            'test_manifest_sha256': (plan['manifest'].get('sha256') if plan['mode'] == 'formal'
                                     else None)}


def _execute_one_shard(*, shard, run_root, package, python, entry_module, bindings, contract,
                       plan_sha256, extra_pythonpath=None):
    """extra_pythonpath is a battery-only seam so a synthetic entry in the repository is
    importable; the CLI never sets it and formal mode refuses it."""
    if extra_pythonpath is not None and bindings.get('mode') == 'formal':
        raise InputError('Formal mode refuses an extra PYTHONPATH for the entry subprocess')
    shard_dir = Path(run_root) / 'chunks' / shard['name']
    shard_dir.mkdir(parents=True, exist_ok=False)
    images_path = shard_dir / 'chunk_images_20261014.json'
    write(images_path, shard['paths'])
    state = {'schema_version': 1, 'scope': SHARD_SCOPE, 'state': 'RUNNING',
             'shard': shard['name'], 'index': shard['index'], 'count': shard['count'],
             'started_at_utc': now_utc(), 'pid': os.getpid(), 'owner': getpass.getuser(),
             'plan_sha256': plan_sha256, 'images_list_sha256': sha(images_path),
             'names_sha256': shard['names_sha256'], **bindings}
    write(shard_dir / 'chunk_state.json', state)
    _append_progress(run_root, {'event': 'shard_started', 'shard': shard['name'],
                                'count': shard['count']})
    env = os.environ.copy()
    env['PYTHONPATH'] = str(Path(package) / 'code')
    if extra_pythonpath is not None:
        env['PYTHONPATH'] = env['PYTHONPATH'] + os.pathsep + str(extra_pythonpath)
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
    c1_out = shard_dir / 'c1'
    command = [str(python), '-m', entry_module, 'run', '--package', str(package),
               '--images', str(images_path), '--out', str(c1_out)]
    log_path = shard_dir / 'c1_run.log'
    started = time.perf_counter()
    with log_path.open('x', encoding='utf-8', newline='') as log:
        completed = subprocess.run(command, cwd=str(shard_dir), env=env, stdout=log,
                                   stderr=subprocess.STDOUT)
    seconds = time.perf_counter() - started
    if completed.returncode != 0:
        write(shard_dir / 'chunk_failure_20261014.json',
              {'schema_version': 1, 'scope': SHARD_SCOPE, 'state': 'FAILED',
               'shard': shard['name'], 'exit_code': completed.returncode,
               'log': 'c1_run.log', 'log_sha256': sha(log_path), 'seconds': seconds,
               'failed_at_utc': now_utc(),
               'note': 'scene preserved; re-run this shard through resume in a new attempt root'})
        _append_progress(run_root, {'event': 'shard_failed', 'shard': shard['name'],
                                    'exit_code': completed.returncode})
        raise ExecutionFailure('Frozen entry exited %d on %s; scene and log preserved'
                               % (completed.returncode, shard['name']))
    try:
        receipt = verify_shard_outputs(shard_dir, shard=shard, contract=contract)
    except InputError as exc:
        write(shard_dir / 'chunk_failure_20261014.json',
              {'schema_version': 1, 'scope': SHARD_SCOPE, 'state': 'FAILED',
               'shard': shard['name'], 'exit_code': 0, 'seconds': seconds,
               'reason': 'frozen entry exited 0 but its artifacts failed this dispatcher\'s '
                         'independent verification: ' + str(exc),
               'log': 'c1_run.log', 'log_sha256': sha(log_path),
               'failed_at_utc': now_utc(),
               'note': 'scene preserved; re-run this shard through resume in a new attempt root'})
        _append_progress(run_root, {'event': 'shard_failed_verification', 'shard': shard['name'],
                                    'reason': str(exc)})
        raise ExecutionFailure('Shard %s outputs failed verification: %s' % (shard['name'], exc)) from exc
    receipt.update({key: bindings[key] for key in BINDING_KEYS if key in bindings})
    receipt['seconds'] = seconds
    receipt['entry'] = {'module': entry_module, 'command_head': command[:2],
                        'package': str(package), 'python': str(python),
                        'extra_pythonpath': extra_pythonpath}
    receipt['started_at_utc'] = state['started_at_utc']
    write(shard_dir / 'shard_receipt_20261014.json', receipt)
    state.update({'state': 'VERIFIED', 'finished_at_utc': now_utc(), 'seconds': seconds,
                  'receipt': 'shard_receipt_20261014.json',
                  'receipt_sha256': sha(shard_dir / 'shard_receipt_20261014.json')})
    write(shard_dir / 'chunk_state.json', state, replace=True)
    _append_progress(run_root, {'event': 'shard_verified', 'shard': shard['name'],
                                'seconds': round(seconds, 1),
                                'labels_positive': receipt['c1_result']['labels_positive']})
    return receipt


def run_stage(*, plan_path, manifest_path, package, run_root, python, acceptance=None,
              shards=None, entry_module=None, gpu_mode='full', images_root=None,
              skip_images=False, contract=None, module_root=None, expect_package=None,
              extra_pythonpath=None, device_lock_path=None):
    """Fresh attempt: take the device guard, lock the root, preflight, run the shards."""
    entry_module = entry_module or C1_ENTRY_MODULE
    contract = contract or default_contract()
    plan = read(plan_path)
    validate_plan(plan, formal_manifest_sha=TEST_MANIFEST_SHA if plan.get('mode') == 'formal' else None)
    # The formal gate is structural and cheap: refuse before any lock or run root is created.
    if plan['mode'] == 'formal':
        if acceptance is None:
            raise InputError('Formal-mode inference requires the R review acceptance receipt '
                             '(--acceptance); nothing is run without it.')
        check_acceptance_structure(read(acceptance))
        if entry_module != C1_ENTRY_MODULE:
            raise InputError('Formal mode refuses an entry-module override: ' + str(entry_module))
        if skip_images:
            raise InputError('Formal mode refuses --skip-images: every image byte must be '
                             're-hashed (5313/5313); the quick path is for engineering fixtures only')
    device_lock_path = Path(device_lock_path) if device_lock_path else Path(DEVICE_LOCK_DEFAULT)
    device_document = {'schema_version': 1, 'scope': DEVICE_LOCK_SCOPE, 'owner': getpass.getuser(),
                       'pid': os.getpid(), 'host': platform.node(), 'stage': 'run',
                       'started_at_utc': now_utc(), 'plan_sha256': sha(plan_path)}
    takeover = acquire_device_lock(device_lock_path, device_document)
    try:
        run_root, lock = _fresh_root(run_root, stage='run')
        print(json.dumps({'stage': 'run', 'run_root': str(run_root), 'pid': lock['pid'],
                          'mode': plan['mode'], 'shards': plan['shard_count'],
                          'device_lock': str(device_lock_path)}), flush=True)
        preflight = _preflight(plan_path=plan_path, plan=plan, manifest_path=manifest_path,
                               package=package, acceptance=acceptance, python=python,
                               run_root=run_root, gpu_mode=gpu_mode, images_root=images_root,
                               skip_images=skip_images, module_root=module_root,
                               entry_module=entry_module, expect_package=expect_package)
        bindings = preflight['bindings']
        run_manifest = {'schema_version': 1, 'scope': RUN_MANIFEST_SCOPE, 'stage': 'run',
                        'created_at_utc': now_utc(), 'owner': lock['owner'], 'pid': lock['pid'],
                        'run_root': str(Path(run_root).resolve()),
                        'bindings': bindings, 'lock_sha256': sha(run_root / 'run.lock'),
                        'environment_receipt_sha256': sha(run_root / 'environment_20261014.json'),
                        'source_binding': {'files': preflight['source']['files'],
                                           'source_sha256': preflight['source']['source_sha256']},
                        'acceptance_result': preflight['acceptance_result'],
                        'inputs': preflight['inputs'],
                        'device_lock': {'path': str(device_lock_path),
                                        'acquired_at_utc': device_document['started_at_utc'],
                                        'takeover': takeover},
                        'formal_gate': ('satisfied' if plan['mode'] == 'formal' else 'not_applicable'),
                        'formal_test_inference_started': plan['mode'] == 'formal'}
        write(run_root / 'run_manifest_20261014.json', run_manifest)
        _append_progress(run_root, {'event': 'device_lock_acquired', 'path': str(device_lock_path),
                                    'took_over_from_stale': bool(takeover)})
        selected = _select_shards(plan, shards)
        started = time.perf_counter()
        done_images = 0
        for shard in selected:
            receipt = _execute_one_shard(shard=shard, run_root=run_root, package=package,
                                         python=python, entry_module=entry_module, bindings=bindings,
                                         contract=contract, plan_sha256=bindings['plan_sha256'],
                                         extra_pythonpath=extra_pythonpath)
            done_images += shard['count']
            per_image = (time.perf_counter() - started) / max(done_images, 1)
            remaining = plan['expect_count'] - done_images
            print(json.dumps({'shard': shard['name'], 'state': 'VERIFIED',
                              'shard_seconds': round(receipt['seconds'], 1),
                              'images_done': done_images, 'images_total': plan['expect_count'],
                              'eta_seconds_remaining': round(per_image * remaining, 1)}), flush=True)
        print(json.dumps({'stage': 'run', 'result': 'ALL_VERIFIED',
                          'verified': len(selected), 'images': done_images}), flush=True)
        return run_manifest
    finally:
        release_device_lock(device_lock_path, os.getpid())


def _select_shards(plan, shards):
    if shards is None:
        return list(plan['shards'])
    wanted = [int(item) for item in shards]
    by_index = {shard['index']: shard for shard in plan['shards']}
    missing = [index for index in wanted if index not in by_index]
    if missing:
        raise InputError('Unknown shard indices: %r' % missing)
    return [by_index[index] for index in wanted]


def resume_stage(*, plan_path, manifest_path, package, from_root, run_root, python,
                 acceptance=None, shards=None, entry_module=None, gpu_mode='full',
                 images_root=None, skip_images=False, contract=None, module_root=None,
                 expect_package=None, extra_pythonpath=None, device_lock_path=None):
    """New attempt: reuse only fully valid VERIFIED shards, re-run everything else."""
    entry_module = entry_module or C1_ENTRY_MODULE
    contract = contract or default_contract()
    plan = read(plan_path)
    validate_plan(plan, formal_manifest_sha=TEST_MANIFEST_SHA if plan.get('mode') == 'formal' else None)
    if plan['mode'] == 'formal':
        if acceptance is None:
            raise InputError('Formal-mode inference requires the R review acceptance receipt '
                             '(--acceptance); resume refuses without it.')
        check_acceptance_structure(read(acceptance))
        if entry_module != C1_ENTRY_MODULE:
            raise InputError('Formal mode refuses an entry-module override: ' + str(entry_module))
        if skip_images:
            raise InputError('Formal mode refuses --skip-images: every image byte must be '
                             're-hashed (5313/5313); the quick path is for engineering fixtures only')
    device_lock_path = Path(device_lock_path) if device_lock_path else Path(DEVICE_LOCK_DEFAULT)
    device_document = {'schema_version': 1, 'scope': DEVICE_LOCK_SCOPE, 'owner': getpass.getuser(),
                       'pid': os.getpid(), 'host': platform.node(), 'stage': 'resume',
                       'started_at_utc': now_utc(), 'plan_sha256': sha(plan_path)}
    takeover = acquire_device_lock(device_lock_path, device_document)
    try:
        from_root = Path(from_root)
        if not from_root.is_dir():
            raise InputError('Previous attempt root does not exist: ' + str(from_root))
        old_lock = _load_root_lock(from_root, stage='resume')
        old_manifest_path = from_root / 'run_manifest_20261014.json'
        if not old_manifest_path.is_file():
            raise InputError('Previous attempt root has no run manifest: ' + str(from_root))
        old_manifest = read(old_manifest_path)
        run_root, lock = _fresh_root(run_root, stage='resume')
        print(json.dumps({'stage': 'resume', 'from_root': str(from_root), 'run_root': str(run_root),
                          'old_lock_pid': old_lock.get('pid'), 'new_pid': lock['pid'],
                          'device_lock': str(device_lock_path)}), flush=True)
        preflight = _preflight(plan_path=plan_path, plan=plan, manifest_path=manifest_path,
                               package=package, acceptance=acceptance, python=python,
                               run_root=run_root, gpu_mode=gpu_mode, images_root=images_root,
                               skip_images=skip_images, module_root=module_root,
                               entry_module=entry_module, expect_package=expect_package)
        bindings = preflight['bindings']
        old_bindings = dict(old_manifest.get('bindings', {}))
        if old_manifest.get('stage') not in ('run', 'resume'):
            raise InputError('Previous attempt manifest stage: %r' % old_manifest.get('stage'))
        _assert_bindings_equal({key: old_bindings.get(key) for key in BINDING_KEYS},
                               {key: bindings.get(key) for key in BINDING_KEYS},
                               'Previous attempt')
        if old_bindings.get('mode') != bindings['mode']:
            raise InputError('Previous attempt mode differs')
        selected = _select_shards(plan, shards)
        reuse, rerun = [], []
        for shard in selected:
            old_shard_dir = from_root / 'chunks' / shard['name']
            reason = None
            try:
                _state, stored, _rederived = load_verified_shard(old_shard_dir, shard=shard,
                                                                contract=contract)
                _assert_bindings_equal(stored, {key: bindings.get(key) for key in BINDING_KEYS},
                                       'Shard %s' % shard['name'])
            except InputError as exc:
                reason = 'not reusable: %s' % exc
            if reason is None:
                reuse.append(shard)
            else:
                rerun.append((shard, reason))
            _append_progress(run_root, {'event': 'resume_decision', 'shard': shard['name'],
                                        'reuse': reason is None, 'reason': reason})
        new_shard_dirs = {}
        for shard in reuse:
            old_shard_dir = from_root / 'chunks' / shard['name']
            target = run_root / 'chunks' / shard['name']
            shutil.copytree(old_shard_dir, target)
            state, _stored, _rederived = load_verified_shard(target, shard=shard, contract=contract)
            state.update({'reused_from': str(old_shard_dir),
                          'reused_receipt_sha256': state.get('receipt_sha256'),
                          'reverified_at_utc': now_utc()})
            write(target / 'chunk_state.json', state, replace=True)
            new_shard_dirs[shard['name']] = target
            _append_progress(run_root, {'event': 'shard_reused', 'shard': shard['name'],
                                        'source': str(old_shard_dir)})
        run_manifest = {'schema_version': 1, 'scope': RUN_MANIFEST_SCOPE, 'stage': 'resume',
                        'created_at_utc': now_utc(), 'owner': lock['owner'], 'pid': lock['pid'],
                        'run_root': str(Path(run_root).resolve()), 'bindings': bindings,
                        'lock_sha256': sha(run_root / 'run.lock'),
                        'environment_receipt_sha256': sha(run_root / 'environment_20261014.json'),
                        'source_binding': {'files': preflight['source']['files'],
                                           'source_sha256': preflight['source']['source_sha256']},
                        'acceptance_result': preflight['acceptance_result'],
                        'inputs': preflight['inputs'],
                        'device_lock': {'path': str(device_lock_path),
                                        'acquired_at_utc': device_document['started_at_utc'],
                                        'takeover': takeover},
                        'formal_gate': ('satisfied' if plan['mode'] == 'formal' else 'not_applicable'),
                        'formal_test_inference_started': plan['mode'] == 'formal',
                        'resumed_from': {'root': str(from_root.resolve()), 'lock': old_lock,
                                         'manifest_sha256': sha(old_manifest_path),
                                         'reused': [{'shard': shard['name'],
                                                     'source': str(from_root / 'chunks' / shard['name']),
                                                     'receipt_sha256': sha(new_shard_dirs[shard['name']] /
                                                                           'shard_receipt_20261014.json')}
                                                    for shard in reuse],
                                         'rerun': [{'shard': shard['name'], 'reason': reason}
                                                   for shard, reason in rerun]}}
        write(run_root / 'run_manifest_20261014.json', run_manifest)
        _append_progress(run_root, {'event': 'device_lock_acquired', 'path': str(device_lock_path),
                                    'took_over_from_stale': bool(takeover)})
        print(json.dumps({'stage': 'resume', 'reused': [shard['name'] for shard in reuse],
                          'rerun': [shard['name'] for shard, _ in rerun]}), flush=True)
        started = time.perf_counter()
        done_images = sum(shard['count'] for shard in reuse)
        for shard, _reason in rerun:
            receipt = _execute_one_shard(shard=shard, run_root=run_root, package=package,
                                         python=python, entry_module=entry_module, bindings=bindings,
                                         contract=contract, plan_sha256=bindings['plan_sha256'],
                                         extra_pythonpath=extra_pythonpath)
            done_images += shard['count']
            per_image = (time.perf_counter() - started) / max(done_images - sum(
                shard['count'] for shard in reuse), 1)
            remaining = plan['expect_count'] - done_images
            print(json.dumps({'shard': shard['name'], 'state': 'VERIFIED',
                              'shard_seconds': round(receipt['seconds'], 1),
                              'images_done': done_images, 'images_total': plan['expect_count'],
                              'eta_seconds_remaining': round(per_image * remaining, 1)}), flush=True)
        print(json.dumps({'stage': 'resume', 'result': 'ALL_VERIFIED', 'reused': len(reuse),
                          'rerun': len(rerun), 'images': done_images}), flush=True)
        return run_manifest
    finally:
        release_device_lock(device_lock_path, os.getpid())
