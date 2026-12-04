"""CPU recovery battery for the competition-day shard dispatcher (synthetic data only).

Every test uses synthetic JPEGs, a synthetic multi-member package and a fake subprocess
entry with the frozen CLI shape; no official test image is read and no GPU/model work is
done (environment probes run in `driver-only` mode, which creates no CUDA context). The
one real-data test is the CLI plan over the frozen manifest, which reads names/SHAs only
(no pixels) to confirm the formal 512x10+193 layout; one CLI verify additionally re-hashes
the real package members. Results are written as `cpu_receipt_20261014.json` in the work
directory.

    python -m scripts.competition_execution_20261014.tests.battery_20261014 \
        --work-dir DIR --python PY [--only SUBSTRING]
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.competition_execution_20261014.common import (C1_FUSION, C1_THRESHOLD,
    C1_THRESHOLD_REPR, ExecutionFailure, InputError, LockRefused, now_utc, object_sha, read,
    sha, source_binding, verify_c1_package, write, TEST_MANIFEST_SHA)
from scripts.competition_execution_20261014.executor import (default_contract,
    load_verified_shard, resume_stage, run_stage)
from scripts.competition_execution_20261014.executor import _execute_one_shard as execute_one_shard
from scripts.competition_execution_20261014.merge_stage import merge_stage
from scripts.competition_execution_20261014.plan_stage import build_plan, validate_plan
from scripts.competition_execution_20261014.verify_stage import (check_acceptance_bindings,
    check_acceptance_structure, verify_inputs)

FAKE_ENTRY = 'scripts.competition_execution_20261014.tests.fake_c1_entry_20261014'
PROJECT_ROOT = Path(__file__).resolve().parents[3]
REAL_MANIFEST = Path('F:/AI/fire_project/runs/official_test_release_20261014/attempt1_20261014/'
                     'test_manifest_20261014.json')
REAL_IMAGES_ROOT = Path('F:/AI/火灾/数据集/算法1  测试集及结果提交说明/火情测试集图像')
REAL_PACKAGE = Path('F:/AI/fire_project/dist/c1_combined_delivery_20261011/package_attempt3/'
                    'c1_combined_20261011')
FAKE_BRANCH_SHAS = {'V_official': 'a' * 64, 'V_external': 'b' * 64}
REFUSE_MODES = ['nan', 'range', 'badlabel', 'extra', 'nomember', 'dupmember', 'bool_label',
                'float_label', 'dupkey', 'partial', 'wrongthreshold', 'wrongpack', 'tf32_bad',
                'lock_missing', 'boundary_bad']

DEVICE_DRIVER = '''"""Battery helper process: run one shard under the cross-attempt device lock."""
import json
import sys
from pathlib import Path

sys.path.insert(0, r"%(project_root)s")
from scripts.competition_execution_20261014.executor import default_contract, run_stage

config = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
contract = default_contract(logical_sha=config["expect_logical"],
                            manifest_sha=config["expect_manifest_sha"],
                            branch_shas=config["branch_shas"])
run_stage(plan_path=config["plan"], manifest_path=None, package=config["package"],
          run_root=config["run_root"], python=config["python"],
          entry_module=config["entry_module"], gpu_mode="driver-only", shards=[0],
          contract=contract,
          expect_package={"expect_logical": config["expect_logical"],
                          "expect_manifest_sha": config["expect_manifest_sha"],
                          "expect_threshold": config["expect_threshold"],
                          "expect_branches": config["branch_shas"]},
          skip_images=True, extra_pythonpath=config["project_root"],
          device_lock_path=config["device_lock"])
'''


def write_jpeg(path, index):
    from PIL import Image
    Image.new('RGB', (64, 48), (index % 251, (index * 7) % 251, (index * 13) % 251)) \
        .save(path, format='JPEG', quality=90)


def make_images(root, count, prefix):
    root.mkdir(parents=True, exist_ok=True)
    paths = []
    for index in range(count):
        path = root / ('%s_%03d.jpg' % (prefix, index))
        write_jpeg(path, index)
        paths.append(path)
    return paths


def make_members_spec(paths, out_path):
    document = {'count': len(paths), 'names': [path.name for path in paths],
                'sha256': {path.name: sha(path) for path in paths}}
    write(out_path, document)
    return document


def make_images_array(paths, out_path):
    write(out_path, [str(path.resolve()) for path in paths])


def make_fake_package(package, threshold_repr):
    payload = package / 'payload' / 'fake_member.bin'
    payload.parent.mkdir(parents=True, exist_ok=True)
    payload.write_bytes(b'fake-pack-member\n')
    members = {'payload/fake_member.bin': {'bytes': payload.stat().st_size, 'sha256': sha(payload)}}
    config = {'candidate': 'C1', 'threshold': float(threshold_repr),
              'threshold_repr': threshold_repr, 'formula': C1_FUSION,
              'branches': {name: {'pack_sha256': digest}
                           for name, digest in FAKE_BRANCH_SHAS.items()}}
    manifest = {'schema_version': 1, 'scope': 'c1_combined_delivery_20261011_pack',
                'members': members, 'config': config,
                'pack_sha256': object_sha({'members': members, 'config': config})}
    write(package / 'combined_manifest_20261011.json', manifest)
    return {'expect_logical': manifest['pack_sha256'],
            'expect_manifest_sha': sha(package / 'combined_manifest_20261011.json'),
            'expect_threshold': float(threshold_repr),
            'expect_branches': dict(FAKE_BRANCH_SHAS)}


class FakeC1Environment:
    """FAKE_C1_* variables for the fake entry; the real entry never reads these names."""

    KEYS = ['FAKE_C1_ENABLE', 'FAKE_C1_MODE', 'FAKE_C1_LOGICAL_SHA', 'FAKE_C1_MANIFEST_SHA',
            'FAKE_C1_V_OFFICIAL_SHA', 'FAKE_C1_V_EXTERNAL_SHA', 'FAKE_C1_THRESHOLD_REPR',
            'FAKE_C1_SLEEP', 'FAKE_C1_COUNTER']

    def __init__(self, expect_package, counter_path):
        self.values = {'FAKE_C1_ENABLE': '1', 'FAKE_C1_MODE': 'ok',
                       'FAKE_C1_LOGICAL_SHA': expect_package['expect_logical'],
                       'FAKE_C1_MANIFEST_SHA': expect_package['expect_manifest_sha'],
                       'FAKE_C1_V_OFFICIAL_SHA': FAKE_BRANCH_SHAS['V_official'],
                       'FAKE_C1_V_EXTERNAL_SHA': FAKE_BRANCH_SHAS['V_external'],
                       'FAKE_C1_THRESHOLD_REPR': C1_THRESHOLD_REPR,
                       'FAKE_C1_SLEEP': '0', 'FAKE_C1_COUNTER': str(counter_path)}
        self.saved = {}

    def __enter__(self):
        for key, value in self.values.items():
            self.saved[key] = os.environ.get(key)
            os.environ[key] = value
        return self

    def __exit__(self, *exc):
        for key, value in self.saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def mode(self, value):
        os.environ['FAKE_C1_MODE'] = value


class Battery:
    def __init__(self, work_dir, python, only=None):
        self.work = Path(work_dir)
        self.python = str(python)
        self.only = only
        self.results = []
        self.counter = self.work / 'fake_entry_invocations.txt'
        self.expect_package = None
        self.contract = None

    # ---------- harness ----------
    def _record(self, name, passed, detail, seconds):
        self.results.append({'name': name, 'pass': bool(passed), 'detail': str(detail),
                             'seconds': round(seconds, 3)})
        print(json.dumps({'test': name, 'pass': bool(passed), 'detail': str(detail)[:300],
                          'seconds': round(seconds, 3)}), flush=True)

    def run_test(self, name, body):
        if self.only and self.only not in name:
            return False
        started = time.perf_counter()
        try:
            detail = body()
            self._record(name, True, detail if detail is not None else 'ok',
                         time.perf_counter() - started)
        except Exception as exc:  # noqa: BLE001 - the battery reports every failure
            self._record(name, False, '%s: %s' % (type(exc).__name__, exc),
                         time.perf_counter() - started)
        return True

    def expect(self, name, exc_types, body, contains=None):
        def wrapper():
            try:
                body()
            except exc_types as exc:
                if contains and contains not in str(exc):
                    raise AssertionError('refused, but message lacks %r: %s' % (contains, exc))
                return 'refused as expected: %s' % str(exc)[:200]
            raise AssertionError('accepted, but a refusal was expected')
        self.run_test(name, wrapper)

    def cli(self, args, exit_code, stderr_contains=None, timeout=900):
        args = list(args)
        if args and args[0] in ('run', 'resume') and '--device-lock' not in args:
            args += ['--device-lock', str(self.work / 'device_executor_cli.lock')]

        def wrapper():
            completed = subprocess.run([self.python, '-m', 'scripts.competition_execution_20261014',
                                        *args], cwd=str(PROJECT_ROOT), capture_output=True,
                                       text=True, timeout=timeout)
            if completed.returncode != exit_code:
                raise AssertionError('exit %d != %d; stderr=%s'
                                     % (completed.returncode, exit_code, completed.stderr[-600:]))
            if stderr_contains and stderr_contains not in (completed.stderr + completed.stdout):
                raise AssertionError('output lacks %r: %s' % (stderr_contains,
                                                              completed.stderr[-600:]))
            return 'cli exit %d ok' % exit_code
        return wrapper

    def run_kwargs(self, package, run_root):
        return dict(package=package, run_root=run_root, python=self.python,
                    entry_module=FAKE_ENTRY, gpu_mode='driver-only',
                    contract=self.contract, expect_package=self.expect_package,
                    skip_images=True, extra_pythonpath=str(PROJECT_ROOT),
                    device_lock_path=self.work / 'device_executor.lock')

    def make_lock_dead(self, root):
        """Simulate that the executor process has exited, as it has in real life by the
        time resume/merge are called on a finished attempt root."""
        lock = read(Path(root) / 'run.lock')
        lock['pid'] = 999999
        write(Path(root) / 'run.lock', lock, replace=True)

    def _group_any(self, *keywords):
        return self.only is None or any(self.only in keyword or keyword in self.only
                                        for keyword in keywords)

    # ---------- main ----------
    def main(self):
        self.work.mkdir(parents=True, exist_ok=False)
        started = time.perf_counter()
        images8_dir = self.work / 'images8'
        images21_dir = self.work / 'images21'
        paths8 = make_images(images8_dir, 8, 'img')
        paths21 = make_images(images21_dir, 21, 'mix')
        spec8 = self.work / 'members8.json'
        spec21 = self.work / 'members21.json'
        array8 = self.work / 'images8_absolute.json'
        array21 = self.work / 'images21_absolute.json'
        make_members_spec(paths8, spec8)
        make_members_spec(paths21, spec21)
        make_images_array(paths8, array8)
        make_images_array(paths21, array21)
        package = self.work / 'fake_package'
        self.expect_package = make_fake_package(package, C1_THRESHOLD_REPR)
        self.contract = default_contract(logical_sha=self.expect_package['expect_logical'],
                                         manifest_sha=self.expect_package['expect_manifest_sha'],
                                         branch_shas=dict(FAKE_BRANCH_SHAS))
        plan8 = self.work / 'plan8.json'
        plan21 = self.work / 'plan21.json'
        build_plan(mode='engineering', images_path=array8, members_path=spec8, split=[3, 3, 2],
                   out_path=plan8, package=str(package))
        build_plan(mode='engineering', images_path=array21, members_path=spec21,
                   split=[2] * 10 + [1], out_path=plan21, package=str(package))
        fake_bindings = {'plan_sha256': sha(plan8),
                         'package_logical_sha256': self.contract['logical_sha'],
                         'combined_manifest_sha256': self.contract['manifest_sha'],
                         'source_sha256': 'd' * 64, 'environment_sha256': 'e' * 64,
                         'acceptance_receipt_sha256': None, 'entry_module': FAKE_ENTRY,
                         'python': self.python, 'mode': 'engineering',
                         'test_manifest_sha256': None}
        with FakeC1Environment(self.expect_package, self.counter) as fake_env:
            self.fake_env = fake_env
            if self._group_any('plan_'):
                self._plan_tests(plan8, spec8, array8)
            if self._group_any('input'):
                self._input_tests(plan8, images8_dir)
            if self._group_any('package'):
                self._package_tests(package)
            if self._group_any('acceptance'):
                self._acceptance_tests(plan8)
            if self._group_any('lock', 'pid_'):
                self._lock_tests(plan8, package)
            if self._group_any('run_', 'crash'):
                self._run_tests(plan8, package)
            self._mode_matrix(fake_bindings, plan8, package)
            self._resume_tests(plan8, package)
            self._merge_tests(plan21, package)
            if self._group_any('cli'):
                self._cli_tests()
        summary = {'scope': 'competition_execution_20261014_cpu_battery',
                   'created_at_utc': now_utc(), 'work_dir': str(self.work),
                   'python': self.python,
                   'source_sha256': source_binding()['source_sha256'],
                   'real_manifest_sha256': TEST_MANIFEST_SHA, 'real_package': str(REAL_PACKAGE),
                   'tests_total': len(self.results),
                   'tests_passed': sum(item['pass'] for item in self.results),
                   'tests_failed': sum(not item['pass'] for item in self.results),
                   'pass': all(item['pass'] for item in self.results),
                   'seconds': round(time.perf_counter() - started, 1),
                   'boundary': ('synthetic images and a fake subprocess entry only; no GPU model '
                                'work, no official test image read, no formal inference'),
                   'tests': self.results}
        write(self.work / 'cpu_receipt_20261014.json', summary)
        print(json.dumps({'battery': 'PASS' if summary['pass'] else 'FAIL',
                          'passed': summary['tests_passed'], 'failed': summary['tests_failed'],
                          'seconds': summary['seconds']}), flush=True)
        return 0 if summary['pass'] else 1

    # ---------- groups ----------
    def _plan_tests(self, plan8, spec8, array8):
        def shape():
            plan = read(plan8)
            validate_plan(plan)
            counts = [shard['count'] for shard in plan['shards']]
            assert counts == [3, 3, 2], counts
            return 'engineering split %s validated' % counts

        def formal_shape():
            out = self.work / 'plan_formal.json'
            build_plan(mode='formal', manifest_path=REAL_MANIFEST, images_root=REAL_IMAGES_ROOT,
                       out_path=out)
            plan = read(out)
            counts = [shard['count'] for shard in plan['shards']]
            assert plan['shard_count'] == 11 and counts == [512] * 10 + [193], counts
            first = Path(plan['shards'][0]['paths'][0])
            assert first.is_file(), first
            return 'official plan 512x10+193, first path exists'

        def dup_refused():
            array = read(array8) + [read(array8)[0]]
            write(self.work / 'array_dup.json', array)
            build_plan(mode='engineering', images_path=self.work / 'array_dup.json',
                       members_path=spec8, split=[3, 3, 2],
                       out_path=self.work / 'plan_dup.json')

        def count_refused():
            build_plan(mode='engineering', images_path=array8, members_path=spec8,
                       split=[3, 3, 2], out_path=self.work / 'plan_count.json',
                       expect_count=5313)

        def split_refused():
            build_plan(mode='engineering', images_path=array8, members_path=spec8,
                       split=[3, 3, 3], out_path=self.work / 'plan_split.json')

        def bad_manifest_refused():
            build_plan(mode='formal', manifest_path=REAL_MANIFEST, images_root=REAL_IMAGES_ROOT,
                       out_path=self.work / 'plan_bad_sha.json', expect_manifest_sha='0' * 64)

        self.run_test('plan_engineering_shape', shape)
        self.run_test('plan_formal_512x10_plus_193', formal_shape)
        self.expect('plan_duplicate_name_refused', (InputError,), dup_refused, 'duplicate')
        self.expect('plan_wrong_count_refused', (InputError,), count_refused, 'count')
        self.expect('plan_bad_split_refused', (InputError,), split_refused, 'sum')
        self.expect('plan_manifest_sha_refused', (InputError,), bad_manifest_refused, 'manifest SHA')

    def _input_tests(self, plan8, images8_dir):
        plan = read(plan8)
        victim_name = Path(plan['shards'][0]['paths'][0]).name

        def missing():
            broken = self.work / 'images_missing'
            shutil.copytree(images8_dir, broken)
            (broken / victim_name).unlink()
            patched = json.loads(json.dumps(plan))
            patched['shards'][0]['paths'][0] = str((broken / victim_name).resolve())
            verify_inputs(patched)

        def extra():
            extra_dir = self.work / 'images_extra'
            shutil.copytree(images8_dir, extra_dir)
            write_jpeg(extra_dir / 'zzz_extra.jpg', 999)
            verify_inputs(plan, images_root=extra_dir)

        def bytes_changed():
            broken = self.work / 'images_changed'
            shutil.copytree(images8_dir, broken)
            victim = broken / victim_name
            victim.write_bytes(victim.read_bytes() + b'tamper')
            patched = json.loads(json.dumps(plan))
            patched['shards'][0]['paths'][0] = str(victim.resolve())
            verify_inputs(patched)

        self.expect('inputs_missing_refused', (InputError,), missing, 'Missing image')
        self.expect('inputs_extra_refused', (InputError,), extra, 'membership')
        self.expect('inputs_bytes_changed_refused', (InputError,), bytes_changed, 'changed')

    def _package_tests(self, package):
        def member_tamper():
            broken = self.work / 'fake_package_tampered'
            shutil.copytree(package, broken)
            (broken / 'payload' / 'fake_member.bin').write_bytes(b'changed-member\n')
            verify_c1_package(broken, **self.expect_package)

        def identity_wrong():
            verify_c1_package(package, expect_logical='0' * 64,
                              expect_manifest_sha=self.expect_package['expect_manifest_sha'],
                              expect_branches=self.expect_package['expect_branches'])

        self.expect('package_member_tamper_refused', (InputError,), member_tamper, 'member mismatch')
        self.expect('package_identity_refused', (InputError,), identity_wrong, 'logical')

    def _acceptance_tests(self, plan8):
        def valid_acceptance():
            return {'pass': True, 'candidate': 'C1', 'threshold': C1_THRESHOLD,
                    'anchor_images': 31, 'anchor_label_changes': 0,
                    'review_decision': 'ACCEPT_FOR_OFFICIAL_INFERENCE',
                    'allow_formal_test_inference': True, 'allow_training': False,
                    'allow_cloud_paid_execution': False, 'allow_platform_submission': False,
                    'bindings': {key: 'f' * 64 for key in
                                 ['plan_sha256', 'test_manifest_sha256',
                                  'combined_manifest_sha256', 'combined_pack_sha256',
                                  'source_sha256', 'environment_sha256']}}

        def structure_ok():
            assert check_acceptance_structure(valid_acceptance())['structure_pass']
            return 'structure accepted'

        def missing_flag():
            document = valid_acceptance()
            document.pop('allow_formal_test_inference')
            check_acceptance_structure(document)

        def wrong_decision():
            document = valid_acceptance()
            document['review_decision'] = 'PENDING'
            check_acceptance_structure(document)

        def missing_binding():
            document = valid_acceptance()
            document['bindings'].pop('source_sha256')
            check_acceptance_structure(document)

        def wrong_binding():
            check_acceptance_bindings(valid_acceptance(), {'plan_sha256': 'e' * 64})

        def source_mismatch():
            document = valid_acceptance()
            actual = {'plan_sha256': 'f' * 64, 'combined_manifest_sha256': 'f' * 64,
                      'combined_pack_sha256': 'f' * 64, 'source_sha256': 'a' * 64}
            check_acceptance_bindings(document, actual)

        def environment_mismatch():
            document = valid_acceptance()
            actual = {'plan_sha256': 'f' * 64, 'combined_manifest_sha256': 'f' * 64,
                      'combined_pack_sha256': 'f' * 64, 'source_sha256': 'f' * 64,
                      'environment_sha256': 'b' * 64}
            check_acceptance_bindings(document, actual)

        self.run_test('acceptance_structure_ok', structure_ok)
        self.expect('acceptance_missing_flag_refused', (InputError,), missing_flag, 'flag')
        self.expect('acceptance_wrong_decision_refused', (InputError,), wrong_decision, 'decision')
        self.expect('acceptance_missing_binding_refused', (InputError,), missing_binding, 'SHA256')
        self.expect('acceptance_wrong_binding_refused', (InputError,), wrong_binding, 'do not match')
        self.expect('acceptance_source_misbinding_named', (InputError,), source_mismatch,
                    'source_sha256')
        self.expect('acceptance_environment_misbinding_named', (InputError,), environment_mismatch,
                    'environment_sha256')

    def _lock_tests(self, plan8, package):
        run_root = self.work / 'lockrun'

        def first_run():
            run_stage(plan_path=plan8, manifest_path=None,
                      **self.run_kwargs(package, run_root))
            return 'attempt locked and completed'

        def second_executor():
            run_stage(plan_path=plan8, manifest_path=None, **self.run_kwargs(package, run_root))

        self.run_test('lock_first_run_ok', first_run)
        self.expect('lock_active_owner_refused', (LockRefused,), second_executor, 'active executor')

        def stale_lock():
            root = self.work / 'stalerun'
            root.mkdir()
            write(root / 'run.lock', {'pid': 999999, 'owner': 'dead', 'stage': 'run'})
            run_stage(plan_path=plan8, manifest_path=None, **self.run_kwargs(package, root))

        self.expect('lock_stale_refused_directs_to_resume', (LockRefused,), stale_lock, 'resume')

        def foreign_active():
            root = self.work / 'foreignrun'
            root.mkdir()
            sleeper = subprocess.Popen([self.python, '-c', 'import time; time.sleep(60)'])
            try:
                write(root / 'run.lock', {'pid': sleeper.pid, 'owner': 'sleeper', 'stage': 'run'})
                run_stage(plan_path=plan8, manifest_path=None, **self.run_kwargs(package, root))
            finally:
                sleeper.terminate()
                sleeper.wait(timeout=15)

        self.expect('lock_foreign_active_pid_refused', (LockRefused,), foreign_active,
                    'active executor')

        def pid_checks():
            from scripts.competition_execution_20261014.common import pid_alive
            sleeper = subprocess.Popen([self.python, '-c', 'import time; time.sleep(60)'])
            try:
                assert pid_alive(sleeper.pid) is True, 'live pid must be alive'
            finally:
                sleeper.terminate()
                sleeper.wait(timeout=15)
            time.sleep(0.5)
            assert pid_alive(sleeper.pid) is False, 'terminated pid must be dead'
            assert pid_alive(os.getpid()) is True
            assert pid_alive(999999) is False
            return 'pid liveness checks ok'

        self.run_test('pid_liveness_unit', pid_checks)

        def device_lock_cross_root():
            lock_path = self.work / 'device_lock_two_process.lock'
            root_a = self.work / 'device_run_a'
            root_b = self.work / 'device_run_b'
            driver = self.work / 'device_lock_driver_20261014.py'
            driver.write_text(DEVICE_DRIVER % {'project_root': str(PROJECT_ROOT)},
                              encoding='utf-8', newline='')
            config = self.work / 'device_lock_driver_config.json'
            write(config, {'plan': str(plan8), 'run_root': str(root_a), 'package': str(package),
                           'python': self.python, 'entry_module': FAKE_ENTRY,
                           'expect_logical': self.expect_package['expect_logical'],
                           'expect_manifest_sha': self.expect_package['expect_manifest_sha'],
                           'expect_threshold': self.expect_package['expect_threshold'],
                           'branch_shas': dict(FAKE_BRANCH_SHAS),
                           'project_root': str(PROJECT_ROOT), 'device_lock': str(lock_path)})
            env = os.environ.copy()
            env['FAKE_C1_SLEEP'] = '12'
            first = subprocess.Popen([self.python, str(driver), str(config)], cwd=str(PROJECT_ROOT),
                                     env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     text=True)
            try:
                deadline = time.time() + 90
                while time.time() < deadline and not lock_path.is_file():
                    if first.poll() is not None:
                        out, err = first.communicate()
                        raise AssertionError('first executor exited early (rc=%s): %s %s'
                                             % (first.returncode, out[-400:], err[-400:]))
                    time.sleep(0.2)
                assert lock_path.is_file(), 'device lock never appeared while the first ran'
                try:
                    run_stage(plan_path=plan8, manifest_path=None,
                              **{**self.run_kwargs(package, root_b),
                                 'device_lock_path': lock_path})
                    raise AssertionError('second executor on a different root was not refused')
                except LockRefused as exc:
                    assert 'Device' in str(exc), str(exc)
                assert not root_b.exists(), 'refused second executor must not create its root'
                out, err = first.communicate(timeout=180)
                assert first.returncode == 0, (out[-400:], err[-400:])
            finally:
                if first.poll() is None:
                    first.kill()
                    first.wait(timeout=15)
            assert not lock_path.is_file(), 'the finished executor must release its device lock'
            return 'second root refused while the first held the device lock; lock released on exit'

        self.run_test('device_lock_cross_root_second_refused', device_lock_cross_root)

    def _run_tests(self, plan8, package):
        def crash_check():
            run_root = self.work / 'crashrun'
            self.fake_env.mode('crash_before_out')
            try:
                run_stage(plan_path=plan8, manifest_path=None, **self.run_kwargs(package, run_root))
                raise AssertionError('expected ExecutionFailure')
            except ExecutionFailure as exc:
                assert 'exited 3' in str(exc), str(exc)
            finally:
                self.fake_env.mode('ok')
            shard_dir = run_root / 'chunks' / 'shard_00'
            state = read(shard_dir / 'chunk_state.json')
            assert state['state'] == 'RUNNING', state['state']
            failure = read(shard_dir / 'chunk_failure_20261014.json')
            assert failure['exit_code'] == 3
            assert not (shard_dir / 'shard_receipt_20261014.json').exists()
            return 'scene preserved: RUNNING + chunk_failure, no receipt'

        def good_run():
            run_root = self.work / 'run8'
            run_stage(plan_path=plan8, manifest_path=None, **self.run_kwargs(package, run_root))
            plan = read(plan8)
            for shard in plan['shards']:
                state, stored, _ = load_verified_shard(run_root / 'chunks' / shard['name'],
                                                       shard=shard, contract=self.contract)
                assert state['state'] == 'VERIFIED'
                assert stored['count'] == shard['count']
                assert stored['entry_module'] == FAKE_ENTRY
            manifest = read(run_root / 'run_manifest_20261014.json')
            assert manifest['formal_gate'] == 'not_applicable'
            progress = (run_root / 'progress_20261014.jsonl').read_text(encoding='utf-8')
            assert progress.count('shard_verified') == 3, progress
            return '3 shards VERIFIED with receipts and progress'

        self.run_test('run_entry_crash_scene_preserved', crash_check)
        self.run_test('run_all_three_shards_verified', good_run)

    def _mode_matrix(self, bindings, plan8, package):
        if not self._group_any('mode_', 'threshold', 'boundary'):
            return
        shard = read(plan8)['shards'][0]
        for mode in REFUSE_MODES:
            def check(mode=mode):
                root = self.work / ('mode_' + mode)
                self.fake_env.mode(mode)
                try:
                    execute_one_shard(shard=shard, run_root=root, package=package,
                                      python=self.python, entry_module=FAKE_ENTRY,
                                      bindings=bindings, contract=self.contract,
                                      plan_sha256=bindings['plan_sha256'],
                                      extra_pythonpath=str(PROJECT_ROOT))
                    raise AssertionError('expected ExecutionFailure')
                except ExecutionFailure as exc:
                    shard_dir = root / 'chunks' / shard['name']
                    failure = read(shard_dir / 'chunk_failure_20261014.json')
                    assert failure.get('state') == 'FAILED', failure
                    return 'refused: %s' % str(exc)[:180]
                finally:
                    self.fake_env.mode('ok')
            self.run_test('mode_%s_refused' % mode, check)

        def boundary_ok():
            root = self.work / 'mode_boundary_ok'
            self.fake_env.mode('boundary')
            try:
                execute_one_shard(shard=shard, run_root=root, package=package, python=self.python,
                                  entry_module=FAKE_ENTRY, bindings=bindings,
                                  contract=self.contract, plan_sha256=bindings['plan_sha256'],
                                  extra_pythonpath=str(PROJECT_ROOT))
            finally:
                self.fake_env.mode('ok')
            rows = list(csv.DictReader((root / 'chunks' / shard['name'] / 'c1' /
                                        'predictions_20261011.csv').open(encoding='utf8')))
            assert float(rows[0]['c1_score']) == self.contract['threshold'], rows[0]
            assert rows[0]['label'] == '1', 'score exactly at threshold must be positive'
            assert rows[1]['label'] == '0', 'score below threshold must be negative'
            return 'threshold boundary: == -> 1, just-below -> 0'

        self.run_test('threshold_boundary_semantics', boundary_ok)

    def _resume_tests(self, plan8, package):
        if not self._group_any('resume'):
            return
        run8 = self.work / 'run8'
        if not (run8 / 'chunks' / 'shard_00' / 'chunk_state.json').is_file():
            print(json.dumps({'group': 'resume', 'skipped': 'run8 not built; run the run_ group or the full battery first'}))
            return

        def resume_reuse_and_rerun():
            self.make_lock_dead(run8)
            tamper = run8 / 'chunks' / 'shard_01' / 'c1' / 'predictions_20261011.csv'
            original = tamper.read_bytes()
            tamper.write_bytes(original + b'tampered\n')
            before = len(self.counter.read_text(encoding='utf-8').splitlines())
            target = self.work / 'run8b'
            resume_stage(plan_path=plan8, manifest_path=None, from_root=run8,
                         **self.run_kwargs(package, target))
            invocations = self.counter.read_text(encoding='utf-8').splitlines()[before:]
            assert len(invocations) == 1, 'exactly one shard must be re-run: %r' % invocations
            assert 'shard_01' in invocations[0], invocations
            states = {name: read(target / 'chunks' / name / 'chunk_state.json')
                      for name in ['shard_00', 'shard_01', 'shard_02']}
            assert states['shard_00'].get('reused_from'), 'shard_00 must be reused'
            assert states['shard_02'].get('reused_from'), 'shard_02 must be reused'
            assert not states['shard_01'].get('reused_from'), 'shard_01 must be re-run'
            assert states['shard_01']['state'] == 'VERIFIED'
            assert tamper.read_bytes() == original + b'tampered\n', 'old scene must be untouched'
            return 'reused 2, re-ran the corrupted shard, old scene preserved'

        self.run_test('resume_reuse_valid_rerun_corrupt', resume_reuse_and_rerun)

        def resume_half_complete():
            source = self.work / 'run8c'
            source.mkdir()
            shutil.copy2(run8 / 'run.lock', source / 'run.lock')
            shutil.copy2(run8 / 'run_manifest_20261014.json', source / 'run_manifest_20261014.json')
            (source / 'chunks').mkdir()
            shutil.copytree(run8 / 'chunks' / 'shard_00', source / 'chunks' / 'shard_00')
            half = source / 'chunks' / 'shard_01'
            half.mkdir()
            write(half / 'chunk_state.json', {'state': 'RUNNING', 'shard': 'shard_01'})
            (half / 'c1').mkdir()
            target = self.work / 'run8d'
            resume_stage(plan_path=plan8, manifest_path=None, from_root=source,
                         **self.run_kwargs(package, target))
            manifest = read(target / 'run_manifest_20261014.json')
            reused = [item['shard'] for item in manifest['resumed_from']['reused']]
            rerun = sorted(item['shard'] for item in manifest['resumed_from']['rerun'])
            assert reused == ['shard_00'], reused
            assert rerun == ['shard_01', 'shard_02'], rerun
            return 'reused shard_00; re-ran RUNNING shard_01 and missing shard_02'

        self.run_test('resume_half_complete_and_missing_rerun', resume_half_complete)

        def resume_drift():
            time.sleep(1.1)  # the plan timestamp has second resolution; force a new digest
            plan8b = self.work / 'plan8_drift.json'
            build_plan(mode='engineering', images_path=self.work / 'images8_absolute.json',
                       members_path=self.work / 'members8.json', split=[3, 3, 2],
                       out_path=plan8b, package=str(self.work / 'fake_package'))
            assert sha(plan8b) != sha(plan8)
            resume_stage(plan_path=plan8b, manifest_path=None, from_root=run8,
                         **self.run_kwargs(package, self.work / 'run8e'))

        self.expect('resume_binding_drift_refused', (InputError,), resume_drift, 'differ')

        def resume_no_lock():
            bare = self.work / 'bare_root'
            bare.mkdir()
            resume_stage(plan_path=plan8, manifest_path=None, from_root=bare,
                         **self.run_kwargs(package, self.work / 'run8f'))

        self.expect('resume_root_without_lock_refused', (InputError,), resume_no_lock, 'run.lock')

    def _merge_tests(self, plan21, package):
        if not self._group_any('merge', 'eleven'):
            return

        def build_21():
            run_stage(plan_path=plan21, manifest_path=None,
                      **self.run_kwargs(package, self.work / 'run21'))
            self.make_lock_dead(self.work / 'run21')
            return '11 shards VERIFIED'

        self.run_test('merge_prepare_eleven_shards_verified', build_21)

        def merge_ok():
            out = self.work / 'merge1'
            receipt = merge_stage(plan_path=plan21, run_root=self.work / 'run21', out_dir=out,
                                  contract=self.contract)
            document = read(out / 'submission_20261014.json')
            assert len(document) == 21 and set(document.values()) <= {0, 1}
            rows = list(csv.DictReader((out / 'predictions_20261014.csv').open(encoding='utf8')))
            assert [row['file_name'] for row in rows] == sorted(row['file_name'] for row in rows)
            assert receipt['labels_positive'] == sum(document.values())
            assert receipt['pass'] is True, 'merged receipt success flag convention'
            assert receipt['formal_test_inference_started'] is False, \
                'engineering merges must not claim formal inference started'
            assert 'NOT the original' in receipt['note']
            return 'merged 21 rows, %d positive' % receipt['labels_positive']

        self.run_test('merge_all_shards_ok', merge_ok)

        def merge_equivalence():
            out = self.work / 'merge2'
            baseline = self.work / 'merge1' / 'predictions_20261014.csv'
            merge_stage(plan_path=plan21, run_root=self.work / 'run21', out_dir=out,
                        contract=self.contract, baseline=baseline, reference=baseline)
            equivalence = read(out / 'equivalence_20261014.json')
            assert equivalence['pass'] is True and equivalence['baseline']['exact'] is True
            assert equivalence['reference']['exact'] is True
            return 'baseline exact-equality gate passed'

        self.run_test('merge_baseline_equivalence_exact', merge_equivalence)

        def merge_baseline_mismatch():
            baseline = self.work / 'baseline_tampered.csv'
            rows = list(csv.DictReader((self.work / 'merge1' / 'predictions_20261014.csv')
                                       .open(encoding='utf8')))
            rows[0]['label'] = '1' if rows[0]['label'] == '0' else '0'
            with baseline.open('x', encoding='utf-8', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
                writer.writeheader()
                writer.writerows(rows)
            try:
                merge_stage(plan_path=plan21, run_root=self.work / 'run21',
                            out_dir=self.work / 'merge3', contract=self.contract, baseline=baseline)
                raise AssertionError('expected InputError')
            except InputError as exc:
                assert 'equivalence failed' in str(exc), str(exc)
            equivalence = read(self.work / 'merge3' / 'equivalence_20261014.json')
            assert equivalence['pass'] is False and equivalence['baseline']['label_changes'] >= 1
            return 'mismatch refused and preserved in the equivalence receipt'

        self.run_test('merge_baseline_mismatch_refused', merge_baseline_mismatch)

        def missing_shard():
            broken = self.work / 'run21_missing'
            shutil.copytree(self.work / 'run21', broken)
            shutil.move(str(broken / 'chunks' / 'shard_07'), str(broken / 'shard_07_moved'))
            merge_stage(plan_path=plan21, run_root=broken, out_dir=self.work / 'merge4',
                        contract=self.contract)

        self.expect('merge_missing_shard_refused', (InputError,), missing_shard, 'shard_07')

        def half_written():
            broken = self.work / 'run21_half'
            shutil.copytree(self.work / 'run21', broken)
            state_path = broken / 'chunks' / 'shard_03' / 'chunk_state.json'
            state = read(state_path)
            state['state'] = 'RUNNING'
            write(state_path, state, replace=True)
            merge_stage(plan_path=plan21, run_root=broken, out_dir=self.work / 'merge5',
                        contract=self.contract)

        self.expect('merge_half_written_shard_refused', (InputError,), half_written, 'RUNNING')

        def mixed_bindings():
            broken = self.work / 'run21_mixed'
            shutil.copytree(self.work / 'run21', broken)
            shard_dir = broken / 'chunks' / 'shard_05'
            receipt_path = shard_dir / 'shard_receipt_20261014.json'
            receipt = read(receipt_path)
            receipt['source_sha256'] = 'c' * 64
            write(receipt_path, receipt, replace=True)
            state_path = shard_dir / 'chunk_state.json'
            state = read(state_path)
            state['receipt_sha256'] = sha(receipt_path)
            state['source_sha256'] = 'c' * 64  # state and receipt agree; they disagree with the rest
            write(state_path, state, replace=True)
            merge_stage(plan_path=plan21, run_root=broken, out_dir=self.work / 'merge6',
                        contract=self.contract)

        self.expect('merge_mixed_bindings_refused', (InputError,), mixed_bindings, 'binding sets')

        def plan_bytes_changed():
            mutated = self.work / 'plan21_mutated.json'
            plan_doc = read(plan21)
            plan_doc['created_at_utc'] = '1999-01-01T00:00:00Z'  # metadata only; members unchanged
            write(mutated, plan_doc)
            merge_stage(plan_path=mutated, run_root=self.work / 'run21',
                        out_dir=self.work / 'merge8', contract=self.contract)

        self.expect('merge_plan_bytes_changed_refused', (InputError,), plan_bytes_changed, 'plan')

        def state_binding_drift():
            broken = self.work / 'run21_statedrift'
            shutil.copytree(self.work / 'run21', broken)
            state_path = broken / 'chunks' / 'shard_04' / 'chunk_state.json'
            state = read(state_path)
            state['source_sha256'] = 'f' * 64  # the state claims a source the receipt does not
            write(state_path, state, replace=True)
            merge_stage(plan_path=plan21, run_root=broken, out_dir=self.work / 'merge9',
                        contract=self.contract)

        self.expect('merge_state_binding_drift_refused', (InputError,), state_binding_drift, 'state')

        def corrupt_bytes():
            broken = self.work / 'run21_corrupt'
            shutil.copytree(self.work / 'run21', broken)
            victim = broken / 'chunks' / 'shard_02' / 'c1' / 'predictions_20261011.csv'
            victim.write_bytes(victim.read_bytes() + b'0.5,0.5,0.5,0.5,0.5,1\n')
            merge_stage(plan_path=plan21, run_root=broken, out_dir=self.work / 'merge7',
                        contract=self.contract)

        self.expect('merge_corrupt_bytes_refused', (InputError,), corrupt_bytes, 'bytes')

    def _cli_tests(self):
        self.run_test('cli_plan_formal_real_manifest', self.cli(
            ['plan', '--mode', 'formal', '--manifest', str(REAL_MANIFEST), '--images-root',
             str(REAL_IMAGES_ROOT), '--out', str(self.work / 'cli_plan_formal.json')], 0))
        self.run_test('cli_formal_run_requires_acceptance', self.cli(
            ['run', '--plan', str(self.work / 'cli_plan_formal.json'), '--manifest',
             str(REAL_MANIFEST), '--run-root', str(self.work / 'cli_root_noacc'), '--python',
             self.python], 2, stderr_contains='acceptance'))
        assert not (self.work / 'cli_root_noacc').exists(), 'refusal must not create any root'
        fake_acceptance = self.work / 'fake_acceptance.json'
        write(fake_acceptance, {'schema_version': 1, 'pass': True, 'candidate': 'C1',
              'threshold': C1_THRESHOLD, 'anchor_images': 31, 'anchor_label_changes': 0,
              'review_decision': 'ACCEPT_FOR_OFFICIAL_INFERENCE',
              'allow_formal_test_inference': True, 'allow_training': False,
              'allow_cloud_paid_execution': False, 'allow_platform_submission': False,
              'bindings': {key: 'f' * 64 for key in
                           ['plan_sha256', 'test_manifest_sha256', 'combined_manifest_sha256',
                            'combined_pack_sha256', 'source_sha256', 'environment_sha256']}})
        self.run_test('cli_run_fake_acceptance_refused', self.cli(
            ['run', '--plan', str(self.work / 'cli_plan_formal.json'), '--manifest',
             str(REAL_MANIFEST), '--package', str(REAL_PACKAGE), '--run-root',
             str(self.work / 'cli_root_fakeacc'), '--python', self.python, '--gpu-mode',
             'driver-only', '--acceptance', str(fake_acceptance)], 2,
            stderr_contains='do not match'))
        locked_root = self.work / 'cli_locked_root'
        locked_root.mkdir()
        write(locked_root / 'run.lock', {'pid': 999999, 'owner': 'dead', 'stage': 'run'})
        self.run_test('cli_exit4_on_stale_lock', self.cli(
            ['run', '--plan', str(self.work / 'plan8.json'), '--package',
             str(self.work / 'fake_package'), '--run-root', str(locked_root), '--python',
             self.python], 4, stderr_contains='resume'))
        self.run_test('cli_verify_synthetic_plan_real_package', self.cli(
            ['verify', '--plan', str(self.work / 'plan8.json'), '--package', str(REAL_PACKAGE),
             '--out-dir', str(self.work / 'cli_verify'), '--python', self.python,
             '--gpu-mode', 'driver-only'], 0))

        def verify_receipt_check():
            receipt = read(self.work / 'cli_verify' / 'verify_receipt_20261014.json')
            assert receipt['images'] == 8 and receipt['formal_gate'] == 'not_applicable'
            binding = read(self.work / 'cli_verify' / 'source_binding_20261014.json')
            assert binding['source_sha256'] == source_binding()['source_sha256']
            return 'verify receipt + source binding confirmed'

        self.run_test('cli_verify_receipt_contents', verify_receipt_check)

        active_device_lock = self.work / 'device_cli_active.lock'
        write(active_device_lock, {'schema_version': 1,
              'scope': 'competition_execution_20261014_device_lock', 'owner': 'battery',
              'pid': os.getpid(), 'stage': 'run'})
        self.run_test('cli_exit4_on_active_device_lock', self.cli(
            ['run', '--plan', str(self.work / 'plan8.json'), '--package',
             str(self.work / 'fake_package'), '--run-root', str(self.work / 'cli_root_devlock'),
             '--python', self.python, '--device-lock', str(active_device_lock)], 4,
            stderr_contains='Device'))
        assert not (self.work / 'cli_root_devlock').exists(), \
            'device-lock refusal must not create a run root'

        self.run_test('cli_formal_verify_skip_images_refused', self.cli(
            ['verify', '--plan', str(self.work / 'cli_plan_formal.json'), '--manifest',
             str(REAL_MANIFEST), '--out-dir', str(self.work / 'cli_verify_skip'), '--python',
             self.python, '--gpu-mode', 'driver-only', '--skip-images'], 2,
            stderr_contains='skip-images'))

        def formal_run_skip():
            root = self.work / 'formal_skip_root'
            try:
                run_stage(plan_path=self.work / 'cli_plan_formal.json', manifest_path=REAL_MANIFEST,
                          package=REAL_PACKAGE, run_root=root, python=self.python,
                          acceptance=fake_acceptance, skip_images=True,
                          device_lock_path=self.work / 'device_executor.lock')
                raise AssertionError('expected InputError')
            except InputError as exc:
                assert 'skip-images' in str(exc), str(exc)
            assert not root.exists(), 'refusal must not create a root'
            return 'formal run refuses --skip-images before any root or lock'

        self.run_test('formal_run_skip_images_refused', formal_run_skip)

        def formal_merge_gate():
            try:
                merge_stage(plan_path=self.work / 'cli_plan_formal.json', run_root=self.work,
                            out_dir=self.work / 'merge_formal_gate', contract=self.contract)
                raise AssertionError('expected InputError')
            except InputError as exc:
                assert 'verify-images' in str(exc), str(exc)
            return 'formal merge refuses without --verify-images'

        self.run_test('formal_merge_requires_verify_images', formal_merge_gate)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='competition_execution_20261014.tests.battery')
    parser.add_argument('--work-dir', required=True)
    parser.add_argument('--python', required=True)
    parser.add_argument('--only')
    args = parser.parse_args(argv)
    return Battery(args.work_dir, args.python, only=args.only).main()


if __name__ == '__main__':
    sys.exit(main())
