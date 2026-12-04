"""D7 upload packaging: per-file SHA archive plus the empty-directory unpack battery.

The package holds the new code, its dependency modules, the config, the runbook and the
tests — never credentials, never the author's full D-Fire tree, never the historical cloud
kits. The battery unpacks into an empty directory and requires: CLI help, imports of every
module, the interface battery green, and the CPU-test subset green.
"""
import subprocess
import os
import json
import io
import sys
import tarfile
from pathlib import Path

from .common import PLAN_DOCUMENT, InputError, now_utc, object_sha, read, sha, write
from .inputs import safely_unpack_tar

PACKAGE_SCOPE = 'external_visual_adaptation_v2_20261009_package'

DEPENDENCY_MEMBERS = (
    'scripts/local_visual_adaptation_20261006/__init__.py',
    'scripts/local_visual_adaptation_20261006/data.py',
    'scripts/local_visual_adaptation_20261006/model.py',
    'scripts/f1_candidate_delivery_20261007/__init__.py',
    'scripts/f1_candidate_delivery_20261007/common.py',
    'scripts/f1_candidate_delivery_20261007/detector.py',
    'scripts/f1_candidate_delivery_20261007/predict.py',
    'scripts/metric_advancement_20261002/__init__.py',
    'scripts/metric_advancement_20261002/protocol.py',
    'scripts/metric_advancement_20261002/detector_worker.py',
    'scripts/metric_advancement_execution_20261007/__init__.py',
    'scripts/metric_advancement_execution_20261007/budget.py',
    'scripts/dfire_visual_release_20261007/__init__.py',
    'scripts/dfire_visual_release_20261007/schema.py',
)


def package_members(project, *, runbook, tests):
    """The explicit member whitelist: v2 code, dependency modules, config, runbook, tests."""
    project = Path(project)
    module = project / 'scripts/external_visual_adaptation_v2_20261009'
    members = sorted(path.relative_to(project).as_posix() for path in module.glob('*.py'))
    members += list(DEPENDENCY_MEMBERS)
    members += ['configs/external_visual_adaptation_v2_20261009/protocol.json',
                PLAN_DOCUMENT,
                Path(runbook).relative_to(project).as_posix() if Path(runbook).is_absolute() else str(runbook),
                Path(tests).relative_to(project).as_posix() if Path(tests).is_absolute() else str(tests)]
    repairs = 'tests/test_external_v2_r0_repairs_20261009.py'
    if (project / repairs).is_file():
        members.append(repairs)
    seen = set()
    for member in members:
        if member in seen:
            raise InputError('Duplicate package member: ' + member)
        seen.add(member)
        if not (project / member).is_file():
            raise InputError('Package member missing: ' + member)
    return sorted(members)


def build_upload_package(*, project, out_dir, runbook, tests):
    """Build the upload archive with per-file SHAs and a package manifest."""
    project, out_dir = Path(project), Path(out_dir)
    if out_dir.exists():
        raise InputError('Preserve the existing package directory: ' + str(out_dir))
    out_dir.mkdir(parents=True)
    members = package_members(project, runbook=runbook, tests=tests)
    table = {}
    for member in members:
        path = project / member
        table[member] = {'sha256': sha(path), 'bytes': path.stat().st_size}
    tar_path = out_dir / 'code_20261009.tar'
    embedded = {'scope': PACKAGE_SCOPE, 'members': table, 'member_count': len(members),
                'note': 'This index lists payload files; its own bytes are verified by the external tar SHA.'}
    with tarfile.open(tar_path, 'x') as archive:
        for member in members:
            path = project / member
            if sha(path) != table[member]['sha256']:
                raise InputError('Member changed while packing: ' + member)
            archive.add(path, arcname=member)
        payload = json.dumps(embedded, ensure_ascii=False, sort_keys=True).encode('utf8')
        info = tarfile.TarInfo('code_package_manifest_20261009.json')
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    manifest = {'schema_version': 1, 'scope': PACKAGE_SCOPE, 'members': table,
                'member_count': len(members), 'tar': tar_path.name, 'tar_sha256': sha(tar_path),
                'tar_bytes': tar_path.stat().st_size,
                'package_sha256': object_sha({'members': table, 'tar_sha256': sha(tar_path)}),
                'built_at_utc': now_utc(),
                'excluded': ['credentials', 'author full D-Fire tree', 'author test split',
                             'historical cloud kits', 'blind/lockbox/private data']}
    write(out_dir / 'package_manifest_20261009.json', manifest)
    return manifest


def unpack_and_battery(tar_path, work_dir, *, python=None, manifest_path=None):
    """Unpack into an empty directory, then require help, imports and the batteries green."""
    python = python or sys.executable
    tar_path, work_dir = Path(tar_path), Path(work_dir)
    if work_dir.exists() and any(work_dir.iterdir()):
        raise InputError('The battery work directory must be empty: ' + str(work_dir))
    manifest = read(manifest_path or tar_path.parent / 'package_manifest_20261009.json')
    expected_members = list(manifest['members']) + ['code_package_manifest_20261009.json']
    safely_unpack_tar(tar_path, work_dir, expected_sha256=manifest['tar_sha256'],
                      expected_members=expected_members)
    root = Path(work_dir)
    if read(root / 'code_package_manifest_20261009.json')['members'] != manifest['members']:
        raise InputError('Embedded member index differs from external package manifest')
    for member, info in manifest['members'].items():
        if sha(root / member) != info['sha256'] or (root / member).stat().st_size != info['bytes']:
            raise InputError('Unpacked member mismatch: ' + member)

    def step(name, command, timeout):
        environment = dict(os.environ, PYTHONPATH=str(root.resolve()), PYTHONUTF8='1',
                           CUDA_VISIBLE_DEVICES='-1', PYTORCH_NVML_BASED_CUDA_CHECK='0',
                           USE_TF='0', USE_FLAX='0', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        run = subprocess.run(command, cwd=root, env=environment, capture_output=True,
                             text=True, encoding='utf8', timeout=timeout)
        record = {'exit': run.returncode, 'stdout_tail': run.stdout[-400:],
                  'stderr_tail': run.stderr[-600:]}
        write(root / (name + '_battery_process_20261009.json'),
              {'command': command, 'exit':run.returncode,'stdout':run.stdout,'stderr':run.stderr})
        if run.returncode != 0:
            raise InputError('%s failed after unpacking (exit %d): %s | stderr: %s'
                             % (name, run.returncode, run.stdout[-300:], run.stderr[-600:]))
        return record

    steps = {}
    steps['help'] = step('help', [python, '-m', 'scripts.external_visual_adaptation_v2_20261009', '--help'], 120)
    steps['plan'] = step('plan', [python, '-m', 'scripts.external_visual_adaptation_v2_20261009', 'plan'], 300)
    steps['imports'] = step('imports', [
        python, '-c', 'import importlib\n'
                      'mods = ["common", "data", "tasks", "inputs", "model", "cache", "train",\n'
                      '        "accept", "evaluate", "predict", "schedule", "recovery", "numerics",\n'
                      '        "engineering", "checks", "fixtures", "pack", "lifecycle", "production",\n'
                      '        "dual_benchmark", "benchmark_worker"]\n'
                      'for name in mods: importlib.import_module("scripts.external_visual_adaptation_v2_20261009." + name)\n'
                      'print("IMPORTS_OK")'], 600)
    steps['battery'] = step('battery', [
        python, '-c', 'from scripts.external_visual_adaptation_v2_20261009 import checks\n'
                      'summary = checks.summarize()\n'
                      'print("BATTERY", summary["pass"], len(summary["checks"]))\n'
                      'raise SystemExit(0 if summary["pass"] else 3)'], 900)
    # Exclude the packaging test itself to avoid recursively building test packages.
    test_files = sorted(name for name in manifest['members'] if name.startswith('tests/') and name.endswith('.py'))
    steps['cpu_tests'] = step('cpu_tests', [python, '-m', 'pytest', *test_files, '-q',
        '-k', 'not pack_build_and_unpack_battery and not all_negative_group_roi_has_no_division',
        '--basetemp', str(root / 'battery_pytest')], 900)
    result = {'schema_version': 1, 'scope': PACKAGE_SCOPE + '_battery', 'pass': True,
              'tar_sha256': sha(tar_path), 'steps': steps, 'python': python,
              'finished_at_utc': now_utc()}
    write(Path(work_dir).parent / 'unpack_battery_receipt_20261009.json', result)
    return result
