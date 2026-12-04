"""Shared helpers and frozen constants for the competition-day shard dispatcher.

The constants in this module are copied from already-verified sources (the C1 combined
manifest, the frozen test manifest and the S3a delivery registration); the pack identity
is re-derived from the manifest bytes at every stage, not trusted from here alone.
"""
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

SCOPE = 'competition_execution_20261014'

EXIT_OK = 0
EXIT_INPUT = 2
EXIT_EXECUTION = 3
EXIT_LOCK = 4

C1_THRESHOLD = 0.013605316169559956
C1_THRESHOLD_REPR = '0.013605316169559956'
C1_FUSION = 'c1_score = (float(p_old) + float(p_ext)) / 2.0'
C1_LOGICAL_SHA = 'efd77395c583bd6a7c1182ae4c5a404186405768960adb16d54a429ff7aa2eb9'
C1_MANIFEST_NAME = 'combined_manifest_20261011.json'
C1_MANIFEST_SHA = 'fc069fa73162cfc9bb85d63a2dbed92f05c51136f1b20acd4a48ddff8d1d9ddf'
C1_PACKAGE_DEFAULT = ('F:/AI/fire_project/dist/c1_combined_delivery_20261011/'
                      'package_attempt3/c1_combined_20261011')
C1_ENTRY_MODULE = 'scripts.c1_combined_delivery_20261011.run_c1'

BRANCH_PACK_SHAS = {
    'V_official': '8d635cd4400ade37c3637e660cf74d1e9f29391e0413c93b2ce56c78bd8f354a',
    'V_external': '967e3296921a7f1cc2aac5eebc05011150b557edf5b3999a4c4fee86220f7207',
}
BRANCH_PREDICTIONS = {
    'V_official': ('detailed_scores.csv', 'visual_score', 'run_receipt.json'),
    'V_external': ('predictions_20261009.csv', 'visual_score', 'predict_receipt_20261009.json'),
}
FROZEN_RUNTIME_LOCK = {
    'python_prefix': '3.11.', 'torch': '2.11.0+cu128', 'transformers': '4.57.6',
    'cuda': '12.8', 'attention': 'eager', 'matmul_tf32': False, 'cudnn_tf32': False,
    'bf16_supported': True, 'eval_mode': True,
}

TEST_MANIFEST_NAME = 'test_manifest_20261014.json'
TEST_MANIFEST_SHA = '733ca129ac78a682fb3d32b1a284a96859e4990e03f449709c71e5ca1f5198b7'
TEST_MANIFEST_COUNT = 5313
FORMAL_PER_SHARD = 512
FORMAL_SHARD_COUNT = 11
ANCHOR_COUNT = 31
ANCHOR_SPLIT = (16, 15)

SUBMISSION_COLUMNS = ['file_name', 'old_visual_score', 'ext_visual_score', 'c1_score',
                      'threshold', 'label']


class InputError(ValueError):
    """Inputs, identities or formats do not match the frozen contract."""


class ExecutionFailure(RuntimeError):
    """The frozen entry or the shard state machine failed; the scene is preserved."""


class LockRefused(RuntimeError):
    """Another executor owns the run root, or a stale lock needs the resume path."""


def now_utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def object_sha(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise InputError('Duplicate JSON key: ' + str(key))
        result[key] = value
    return result


def _reject_constant(value):
    raise InputError('Non-finite JSON constant: ' + str(value))


def read(path):
    """Strict JSON read: duplicate keys and NaN/Infinity are refused, never merged."""
    try:
        text = Path(path).read_text(encoding='utf-8-sig')
    except OSError as exc:
        raise InputError('Cannot read: ' + str(path)) from exc
    try:
        return json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
    except InputError:
        raise
    except (ValueError, TypeError) as exc:
        raise InputError('Invalid JSON in ' + str(path) + ': ' + str(exc)) from exc


def write(path, value, *, replace=False):
    """One-shot artifacts on LF; atomic replacement is only for owned state files."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    if not replace:
        with path.open('x', encoding='utf-8', newline='') as handle:
            handle.write(payload)
        return
    temp = path.with_name(path.name + '.next')
    with temp.open('x', encoding='utf-8', newline='') as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    # Windows: an AV scanner or indexer can hold a freshly written file for a moment;
    # a bounded retry turns that transient into a short wait instead of a failed shard.
    for attempt in range(10):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.2)


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='') as handle:
        handle.write(text)


def check_equal(actual, expected, what):
    if actual != expected:
        raise InputError('%s mismatch: %r != %r' % (what, actual, expected))
    return actual


def check_finite_unit(value, what):
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise InputError('%s is not a float: %r' % (what, value)) from exc
    if not (number == number and 0.0 <= number <= 1.0):  # also rejects NaN via x != x
        raise InputError('%s out of range [0,1] or non-finite: %r' % (what, value))
    return number


def resolve_module_root():
    """Repository root of this new package (three levels up: scripts/<pkg>/common.py)."""
    return Path(__file__).resolve().parents[2]


def source_binding(root=None):
    """Deterministic SHA map of every Python source file of this new package only."""
    root = Path(root) if root else Path(__file__).resolve().parent
    root = Path(root).resolve()
    files = {}
    for path in sorted(root.rglob('*')):
        if not path.is_file() or path.suffix != '.py' or '__pycache__' in path.parts:
            continue
        files[path.relative_to(root).as_posix()] = sha(path)
    if not files:
        raise InputError('Source binding is empty: ' + str(root))
    return {'root': str(root), 'files': files, 'source_sha256': object_sha(files),
            'built_at_utc': now_utc()}


def verify_c1_package(package, *, expect_logical=C1_LOGICAL_SHA, expect_manifest_sha=C1_MANIFEST_SHA,
                      expect_threshold=C1_THRESHOLD, expect_branches=None, expect_members=None):
    """Re-derive the combined pack identity from the manifest bytes (no pack code imported)."""
    package = Path(package)
    manifest_path = package / C1_MANIFEST_NAME
    if not manifest_path.is_file():
        raise InputError('Missing combined manifest: ' + str(manifest_path))
    check_equal(sha(manifest_path), expect_manifest_sha, 'C1 combined manifest SHA')
    manifest = read(manifest_path)
    if manifest.get('schema_version') != 1 or not isinstance(manifest.get('members'), dict):
        raise InputError('Combined manifest schema')
    members = manifest['members']
    if expect_members is not None:
        check_equal(len(members), expect_members, 'C1 member count')
    for relative, item in members.items():
        rel = Path(relative)
        if rel.is_absolute() or '..' in rel.parts:
            raise InputError('Unsafe model member path: ' + relative)
        member = package / relative
        if not member.is_file() or member.stat().st_size != item['bytes'] or sha(member) != item['sha256']:
            raise InputError('Model member mismatch: ' + relative)
    logical = object_sha({'members': members, 'config': manifest['config']})
    check_equal(logical, expect_logical, 'C1 logical pack SHA')
    check_equal(manifest['pack_sha256'], expect_logical, 'C1 manifest pack identity')
    config = manifest['config']
    if float(config['threshold']) != expect_threshold or float(config.get('threshold_repr', 'nan')) != expect_threshold:
        raise InputError('C1 threshold drift in manifest config')
    check_equal(config['formula'], C1_FUSION, 'C1 fusion formula')
    branches = (expect_branches or BRANCH_PACK_SHAS)
    for name, expected in branches.items():
        packaged = config['branches'][name]['pack_sha256']
        check_equal(packaged, expected, 'Branch pack identity %s' % name)
    return {'pass': True, 'candidate': 'C1', 'members': len(members), 'logical_sha256': logical,
            'manifest_sha256': sha(manifest_path), 'threshold': expect_threshold,
            'package': str(package)}


def pid_alive(pid):
    """Conservative liveness check; unknown errors count as alive (a lock is never stolen)."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            error = ctypes.get_last_error()
            return error == 5  # ACCESS_DENIED -> the process exists but is protected
        try:
            code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def acquire_lock(lock_path, document):
    """Atomic O_EXCL lock; an existing lock is never deleted or overwritten here."""
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False)
    try:
        handle = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        existing = None
        try:
            existing = read(lock_path)
        except InputError:
            existing = None
        owner = (existing or {}).get('pid')
        if pid_alive(owner):
            raise LockRefused('Run root is owned by an active executor (pid %s, %s); '
                              'a second executor is refused.' % (owner, (existing or {}).get('owner')))
        raise LockRefused('Run root holds a lock from an interrupted attempt (pid %s, %s); '
                          'do not delete it - continue with the resume stage into a new attempt root.'
                          % (owner, (existing or {}).get('owner')))
    try:
        os.write(handle, payload.encode('utf-8'))
        os.fsync(handle)
    finally:
        os.close(handle)
    return {'path': str(lock_path), 'pid': document.get('pid'), 'owner': document.get('owner')}


DEVICE_LOCK_DEFAULT = ('F:/AI/fire_project/runs/competition_day_20261014/B_inference/'
                       'executor_device_20261014.lock')


def acquire_device_lock(lock_path, document):
    """Cross-attempt single-executor guard for the machine's GPU execution family.

    Unlike a run-root lock, this lock is a mutex around the whole execution: it is held for
    the duration of one `run`/`resume` invocation and released by its own owner on exit. A
    lock whose PID is still alive is never stolen. A lock from a dead PID is preserved as a
    `*.stale_*.json` sibling before the new executor takes over, so no holder record is lost.
    """
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False)
    takeover = None
    try:
        handle = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        existing = None
        try:
            existing = read(lock_path)
        except InputError:
            existing = None
        owner = (existing or {}).get('pid')
        if owner is None or pid_alive(owner):
            raise LockRefused(
                'Device executor lock %s is held by an active executor (pid %s, %s); a second '
                'same-device executor is refused. Do not delete the lock; wait for the owner or '
                'report to the dispatcher owner.' % (lock_path, owner, (existing or {}).get('owner')))
        stamp = now_utc().replace(':', '').replace('-', '')
        preserved = lock_path.with_name('%s.stale_%s_pid%s.json' % (lock_path.name, stamp, owner))
        os.replace(lock_path, preserved)
        takeover = {'took_over_from': {'pid': owner, 'owner': (existing or {}).get('owner'),
                                       'preserved_as': str(preserved)}}
        try:
            handle = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError as exc:
            raise LockRefused('Device executor lock %s was taken during stale takeover; '
                              'a second same-device executor is refused.' % lock_path) from exc
    try:
        os.write(handle, payload.encode('utf-8'))
        os.fsync(handle)
    finally:
        os.close(handle)
    return takeover


def release_device_lock(lock_path, pid):
    """Remove only this process's own device lock; a foreign or unreadable lock is kept."""
    lock_path = Path(lock_path)
    if not lock_path.is_file():
        return False
    try:
        existing = read(lock_path)
    except InputError:
        return False
    if existing.get('pid') != pid:
        return False
    lock_path.unlink()
    return True
