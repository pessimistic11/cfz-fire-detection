"""verify: bind inputs, model, source and environment; validate the R acceptance receipt.

The stage recomputes every identity from bytes (manifest, model members, source files,
target-interpreter environment probe) and - when an acceptance receipt is supplied -
requires the receipt to be perfectly bound to those recomputed values before any model
run can start. Formal-mode inference additionally requires the receipt to exist at all.
"""
import json
import subprocess
from pathlib import Path

from .common import (C1_LOGICAL_SHA, C1_MANIFEST_NAME, C1_THRESHOLD, InputError,
                     TEST_MANIFEST_SHA, check_equal, now_utc, read, resolve_module_root, sha,
                     source_binding, verify_c1_package, write)
from .plan_stage import validate_plan

ACCEPTANCE_REQUIRED_BINDINGS = ['plan_sha256', 'test_manifest_sha256', 'combined_manifest_sha256',
                                'combined_pack_sha256', 'source_sha256', 'environment_sha256']
ACCEPTANCE_DECISION = 'ACCEPT_FOR_OFFICIAL_INFERENCE'


def _hex64(value, what):
    if not isinstance(value, str) or len(value) != 64 or \
            any(character not in '0123456789abcdef' for character in value):
        raise InputError('%s is not a full lowercase SHA256: %r' % (what, value))
    return value


def check_acceptance_structure(receipt, what='Review acceptance'):
    """Cheap structural check: fields, decisions and flags - no recomputed bindings yet."""
    if not isinstance(receipt, dict):
        raise InputError(what + ' must be a JSON object')
    if receipt.get('pass') is not True:
        raise InputError(what + ' does not pass')
    check_equal(receipt.get('candidate'), 'C1', what + ' candidate')
    if float(receipt.get('threshold', float('nan'))) != C1_THRESHOLD:
        raise InputError(what + ' threshold mismatch')
    check_equal(receipt.get('anchor_images'), 31, what + ' anchor_images')
    check_equal(receipt.get('anchor_label_changes'), 0, what + ' anchor_label_changes')
    check_equal(receipt.get('review_decision'), ACCEPTANCE_DECISION, what + ' review_decision')
    for flag, expected in [('allow_formal_test_inference', True), ('allow_training', False),
                           ('allow_cloud_paid_execution', False), ('allow_platform_submission', False)]:
        if receipt.get(flag) is not expected:
            raise InputError('%s flag %s must be %r' % (what, flag, expected))
    bindings = receipt.get('bindings')
    if not isinstance(bindings, dict):
        raise InputError(what + ' bindings object is required')
    for key in ACCEPTANCE_REQUIRED_BINDINGS:
        _hex64(bindings.get(key), '%s bindings.%s' % (what, key))
    return {'structure_pass': True, 'bindings': {key: bindings[key]
                                                 for key in ACCEPTANCE_REQUIRED_BINDINGS}}


def check_acceptance_bindings(receipt, actual, what='Review acceptance'):
    """Compare every receipt binding against values recomputed in this attempt."""
    bindings = receipt['bindings']
    mismatches = []
    for key in ACCEPTANCE_REQUIRED_BINDINGS:
        expected = actual.get(key)
        if expected is None:
            continue
        if bindings[key] != expected:
            mismatches.append({'binding': key, 'receipt': bindings[key], 'actual': expected})
    if mismatches:
        raise InputError('%s bindings do not match this attempt: %s'
                         % (what, json.dumps(mismatches, ensure_ascii=False)))
    compared = {key: actual[key] for key in ACCEPTANCE_REQUIRED_BINDINGS if actual.get(key)}
    return {'binding_pass': True, 'compared': compared, 'uncompared': sorted(
        key for key in ACCEPTANCE_REQUIRED_BINDINGS if not actual.get(key))}


def collect_source(module_root=None):
    return source_binding(module_root or Path(__file__).resolve().parent)


def run_env_probe(python, out_path, *, gpu_mode='full', module_root=None):
    """Probe the target interpreter in a subprocess; the receipt is written to out_path."""
    repo_root = resolve_module_root() if module_root is None else Path(module_root)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        raise InputError('Preserve the existing environment receipt: ' + str(out_path))
    import os
    env = os.environ.copy()
    env['PYTHONPATH'] = str(repo_root) + (os.pathsep + env['PYTHONPATH']
                                          if env.get('PYTHONPATH') else '')
    command = [str(python), '-m', 'scripts.competition_execution_20261014.env_probe',
               '--out', str(out_path), '--gpu-mode', gpu_mode]
    completed = subprocess.run(command, cwd=str(repo_root), env=env, capture_output=True, text=True)
    if completed.returncode != 0 or not out_path.is_file():
        raise InputError('Environment probe failed (exit %d): %s'
                         % (completed.returncode, (completed.stderr or completed.stdout)[-2000:]))
    receipt = read(out_path)
    core = receipt.get('core', {})
    if core.get('interpreter') is None:
        raise InputError('Environment probe receipt is incomplete')
    return receipt


def verify_inputs(plan, *, manifest_path=None, images_root=None, verbose=True, skip_images=False):
    """Re-hash every member against the plan binding (and the manifest for formal mode)."""
    expected = {}
    for shard in plan['shards']:
        for name, digest in shard['members']:
            expected[name] = {'sha256': digest, 'bytes': None}
    if plan['mode'] == 'formal':
        if not manifest_path:
            raise InputError('Formal verification needs the frozen manifest path')
        manifest = read(manifest_path)
        check_equal(sha(manifest_path), plan['manifest']['sha256'], 'Manifest file SHA vs plan')
        check_equal(sha(manifest_path), TEST_MANIFEST_SHA, 'Frozen test manifest SHA')
        records = manifest.get('records', [])
        if sorted(record['file_name'] for record in records) != sorted(expected):
            raise InputError('Manifest membership differs from the plan')
        for record in records:
            expected[record['file_name']] = {'sha256': record['sha256'], 'bytes': record['bytes']}
    else:
        if manifest_path:
            raise InputError('Engineering plans do not take the official manifest')
    by_name = {}
    for shard in plan['shards']:
        for name, path in zip(shard['names'], shard['paths']):
            by_name[name] = path
    if images_root:
        root = Path(images_root)
        actual_names = sorted(item.name for item in root.iterdir() if item.is_file())
        if actual_names != sorted(expected):
            missing = sorted(set(expected) - set(actual_names))[:3]
            extra = sorted(set(actual_names) - set(expected))[:3]
            raise InputError('Images root membership: missing=%s extra=%s' % (missing, extra))
    verified = 0
    for name in sorted(expected):
        record = expected[name]
        path = Path(by_name[name])
        if not path.is_file():
            raise InputError('Missing image: ' + str(path))
        if record['bytes'] is not None and path.stat().st_size != record['bytes']:
            raise InputError('Image size changed: ' + name)
        if skip_images:
            verified += 1
            continue
        if sha(path) != record['sha256']:
            raise InputError('Image bytes changed: ' + name)
        verified += 1
        if verbose and verified % 1000 == 0:
            print(json.dumps({'input_images_verified': verified, 'total': len(expected)}), flush=True)
    return {'pass': True, 'images_verified': verified, 'members': len(expected),
            'bytes_checked': not skip_images}


def stage_bindings(plan_path, plan, *, manifest_path, package):
    """The values a formal attempt is bound to; recomputed from bytes on every call.

    The package identity itself is verified separately by the caller (verify_c1_package)
    so the 1.5 GB member hash is not repeated here."""
    package = Path(package)
    if plan['mode'] == 'formal' and manifest_path is not None:
        test_manifest_sha = sha(manifest_path)
    else:
        test_manifest_sha = plan['manifest'].get('sha256')
    return {'plan_sha256': sha(plan_path),
            'test_manifest_sha256': test_manifest_sha,
            'combined_manifest_sha256': sha(package / C1_MANIFEST_NAME),
            'combined_pack_sha256': C1_LOGICAL_SHA}


def verify_stage(*, plan_path, manifest_path, package, out_dir, python, acceptance=None,
                 gpu_mode='full', images_root=None, skip_images=False, module_root=None):
    """Full pre-flight: plan, acceptance structure, package, source, environment, inputs."""
    out_dir = Path(out_dir)
    plan = read(plan_path)
    validate_plan(plan, formal_manifest_sha=TEST_MANIFEST_SHA if plan.get('mode') == 'formal' else None)
    if plan['mode'] == 'formal' and skip_images:
        raise InputError('Formal mode refuses --skip-images: every image byte must be '
                         're-hashed (5313/5313); the quick path is for engineering fixtures only')
    print(json.dumps({'stage': 'verify', 'plan': str(plan_path), 'mode': plan['mode'],
                      'shards': plan['shard_count'], 'images': plan['expect_count']}), flush=True)
    acceptance_result = None
    if acceptance is not None:
        check_acceptance_structure(read(acceptance))
    elif plan['mode'] == 'formal':
        print(json.dumps({'stage': 'verify', 'note': 'no acceptance receipt supplied; '
                          'formal inference remains blocked (structure gate only)'}), flush=True)
    package_info = verify_c1_package(Path(package))
    source = collect_source(module_root)
    environment = run_env_probe(python, out_dir / 'environment_20261014.json', gpu_mode=gpu_mode,
                                module_root=module_root)
    bindings = stage_bindings(plan_path, plan, manifest_path=manifest_path, package=package)
    actual = dict(bindings)
    actual['source_sha256'] = source['source_sha256']
    actual['environment_sha256'] = environment['environment_sha256']
    if acceptance is not None:
        acceptance_result = check_acceptance_bindings(read(acceptance), actual)
        acceptance_result['receipt_sha256'] = sha(acceptance)
    inputs = verify_inputs(plan, manifest_path=manifest_path, images_root=images_root,
                           skip_images=skip_images)
    write(out_dir / 'source_binding_20261014.json', source)
    receipt = {'schema_version': 1, 'scope': 'competition_execution_20261014_verify', 'pass': True,
               'created_at_utc': now_utc(), 'plan': str(Path(plan_path).resolve()),
               'mode': plan['mode'], 'shards': plan['shard_count'], 'images': plan['expect_count'],
               'bindings': actual, 'package': package_info, 'inputs': inputs,
               'environment': {'environment_sha256': environment['environment_sha256'],
                               'python': environment['core']['python_version_short'],
                               'torch': environment['core']['packages']['torch'],
                               'cuda_available': environment['core']['cuda_available'],
                               'gpu_mode': environment['extra'].get('gpu_mode')},
               'acceptance': acceptance_result,
               'formal_gate': ('satisfied' if plan['mode'] == 'formal' and acceptance is not None
                               else ('required_not_supplied' if plan['mode'] == 'formal'
                                     else 'not_applicable')),
               'formal_test_inference_started': False}
    write(out_dir / 'verify_receipt_20261014.json', receipt)
    print(json.dumps({'verify': 'PASS', 'source_sha256': source['source_sha256'],
                      'environment_sha256': environment['environment_sha256'],
                      'images_verified': inputs['images_verified'],
                      'formal_gate': receipt['formal_gate']}, ensure_ascii=False), flush=True)
    return receipt
