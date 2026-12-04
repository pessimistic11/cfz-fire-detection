"""CPU battery for the competition-day portfolio tool (synthetic data + B attempt4 read-only).

Three groups, all on the CPU with no model and no GPU (environment probes run in
`driver-only` mode, which creates no CUDA context):

  unit_*   the portfolio layer's own verifiers on crafted fixtures: threshold-repr drift,
           label recomputation, membership/duplicates, strict integer JSON, receipt count
           and positive-count cross-checks, the V_external submission SHA anchor, and the
           formal-mode closure function.
  synth_*  end-to-end derive/verify on synthetic engineering runs of the mainline
           dispatcher with the portfolio fake entry (which writes the full branch artifact
           set); every rejection path (missing shard, RUNNING state, binding/plan drift,
           existing output directory, unregistered candidate, tampered branch JSONs, drifted
           receipts) is exercised on a preserved copy, never on the original scene.
  real_*   validation on B's attempt4 31-image run root + merged C1 outputs (read-only),
           cross-checked against the independent whole-batch baseline CSV by exact
           recomputation. The 31-image material is engineering evidence and is never
           reported as an official result.

    python -m scripts.competition_portfolio_20261014.tests.battery_20261014 \
        --work-dir DIR --python PY [--real-out DIR] [--only SUBSTRING]

Results are written as `cpu_receipt_20261014.json` in the work directory.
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
    C1_THRESHOLD_REPR, InputError, now_utc, object_sha, read, sha, write)
from scripts.competition_execution_20261014.executor import (default_contract,
    load_verified_shard, run_stage)
from scripts.competition_execution_20261014.merge_stage import merge_stage
from scripts.competition_execution_20261014.plan_stage import build_plan
from scripts.competition_portfolio_20261014.common import (BRANCH_CONTRACT,
    CANDIDATE_REGISTRY, C1_THRESHOLD as PORTFOLIO_C1_THRESHOLD,
    V_EXTERNAL_THRESHOLD, V_OFFICIAL_THRESHOLD, check_branch_shard, check_formal_closure,
    check_int_label_json, duplicate_pairs, mainline_source_sha256,
    portfolio_source_binding_stable)
from scripts.competition_portfolio_20261014.derive_stage import derive_stage
from scripts.competition_portfolio_20261014.verify_stage import verify_stage

FAKE_PORTFOLIO_ENTRY = ('scripts.competition_portfolio_20261014.tests.'
                        'fake_portfolio_entry_20261014')
PROJECT_ROOT = Path(__file__).resolve().parents[3]
FAKE_BRANCH_SHAS = {'V_official': 'a' * 64, 'V_external': 'b' * 64}

REAL_PLAN31 = Path('F:/AI/fire_project/runs/competition_day_20261014/A_engineering/'
                   'chunk_plan_31_20261014.json')
REAL_RUN31 = Path('F:/AI/fire_project/runs/competition_day_20261014/B_inference/'
                  'attempt4_20261014/run31')
REAL_MERGED31 = Path('F:/AI/fire_project/runs/competition_day_20261014/B_inference/'
                     'attempt4_20261014/merged31')
REAL_BASELINE = Path('F:/AI/fire_project/runs/competition_local_anchor_20261014/'
                     'attempt1_20261014/replay/predictions_20261011.csv')
REAL_BASELINE_SHA = 'd1761189cfc6810b03775f35be71557e3d486e57ec871622fa9fc6cc7d187bca'

PORTFOLIO_ENV_KEYS = ['FAKE_PORTFOLIO_V_OFFICIAL_THRESHOLD_REPR',
                      'FAKE_PORTFOLIO_V_EXTERNAL_THRESHOLD_REPR',
                      'FAKE_PORTFOLIO_V_OFFICIAL_LABEL_FLIP',
                      'FAKE_PORTFOLIO_V_OFFICIAL_COUNT_DELTA',
                      'FAKE_PORTFOLIO_V_EXTERNAL_LABELS_DELTA',
                      'FAKE_PORTFOLIO_V_EXTERNAL_SUBMISSION_SHA',
                      'FAKE_PORTFOLIO_V_OFFICIAL_JSON', 'FAKE_PORTFOLIO_V_EXTERNAL_JSON']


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


class FakeEntryEnvironment:
    """FAKE_C1_* plus portfolio knobs; the real entry never reads these names."""

    C1_KEYS = ['FAKE_C1_ENABLE', 'FAKE_C1_MODE', 'FAKE_C1_LOGICAL_SHA', 'FAKE_C1_MANIFEST_SHA',
               'FAKE_C1_V_OFFICIAL_SHA', 'FAKE_C1_V_EXTERNAL_SHA', 'FAKE_C1_THRESHOLD_REPR',
               'FAKE_C1_SLEEP', 'FAKE_C1_COUNTER']

    def __init__(self, expect_package, counter_path, portfolio=None):
        self.values = {'FAKE_C1_ENABLE': '1', 'FAKE_C1_MODE': 'ok',
                       'FAKE_C1_LOGICAL_SHA': expect_package['expect_logical'],
                       'FAKE_C1_MANIFEST_SHA': expect_package['expect_manifest_sha'],
                       'FAKE_C1_V_OFFICIAL_SHA': FAKE_BRANCH_SHAS['V_official'],
                       'FAKE_C1_V_EXTERNAL_SHA': FAKE_BRANCH_SHAS['V_external'],
                       'FAKE_C1_THRESHOLD_REPR': C1_THRESHOLD_REPR,
                       'FAKE_C1_SLEEP': '0', 'FAKE_C1_COUNTER': str(counter_path)}
        self.portfolio = dict(portfolio or {})
        self.saved = {}

    def __enter__(self):
        for key in self.C1_KEYS + PORTFOLIO_ENV_KEYS:
            self.saved[key] = os.environ.get(key)
        for key, value in self.values.items():
            os.environ[key] = value
        for key in PORTFOLIO_ENV_KEYS:
            os.environ.pop(key, None)
        for key, value in self.portfolio.items():
            if key not in PORTFOLIO_ENV_KEYS:
                raise AssertionError('unknown portfolio knob: ' + key)
            os.environ[key] = value
        return self

    def __exit__(self, *exc):
        for key, value in self.saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class Battery:
    def __init__(self, work_dir, python, real_out=None, only=None):
        self.work = Path(work_dir)
        if self.work.exists() and any(self.work.iterdir()):
            raise InputError('Battery work dir exists and is not empty; preserve it and choose '
                             'a new attempt directory: ' + str(self.work))
        self.work.mkdir(parents=True, exist_ok=True)
        self.python = str(python)
        self.real_out = Path(real_out) if real_out else None
        self.only = only
        self.results = []
        self.counter = self.work / 'fake_entry_invocations.txt'
        self.fake_package = self.work / 'fake_package'
        self.expect_package = make_fake_package(self.fake_package, C1_THRESHOLD_REPR)
        self.contract = default_contract(logical_sha=self.expect_package['expect_logical'],
                                         manifest_sha=self.expect_package['expect_manifest_sha'],
                                         branch_shas=dict(FAKE_BRANCH_SHAS))

    # ---------- harness ----------
    def _record(self, name, passed, detail, seconds):
        self.results.append({'name': name, 'pass': bool(passed), 'detail': str(detail),
                             'seconds': round(seconds, 3)})
        print(json.dumps({'test': name, 'pass': bool(passed), 'detail': str(detail)[:300],
                          'seconds': round(seconds, 3)}), flush=True)

    def selected(self, prefix):
        return self.only is None or prefix in self.only

    def run_test(self, name, body):
        if self.only and self.only not in name:
            return
        started = time.perf_counter()
        try:
            detail = body()
            self._record(name, True, detail if detail is not None else 'ok',
                         time.perf_counter() - started)
        except Exception as exc:  # noqa: BLE001 - the battery reports every failure
            self._record(name, False, '%s: %s' % (type(exc).__name__, exc),
                         time.perf_counter() - started)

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

    # ---------- synthetic runs ----------
    def make_synth_run(self, tag, *, portfolio_env=None, split=(3, 3, 2)):
        base = self.work / ('synth_' + tag)
        images = make_images(base / 'images', sum(split), tag)
        members = base / 'members.json'
        make_members_spec(images, members)
        images_array = base / 'images.json'
        make_images_array(images, images_array)
        plan_path = base / 'plan_20261014.json'
        build_plan(mode='engineering', images_path=images_array, members_path=members,
                   split=list(split), out_path=plan_path)
        run_root = base / 'run'
        with FakeEntryEnvironment(self.expect_package, self.counter, portfolio=portfolio_env):
            run_stage(plan_path=plan_path, manifest_path=None, package=self.fake_package,
                      run_root=run_root, python=self.python, entry_module=FAKE_PORTFOLIO_ENTRY,
                      gpu_mode='driver-only', skip_images=True, contract=self.contract,
                      expect_package=self.expect_package, extra_pythonpath=str(PROJECT_ROOT),
                      device_lock_path=self.work / ('device_%s.lock' % tag))
        # The mainline battery's established simulation: by the time merge/derive are
        # called on a finished attempt root, the executor process has exited.
        lock = read(run_root / 'run.lock')
        lock['pid'] = 999999
        write(run_root / 'run.lock', lock, replace=True)
        merged = base / 'merged'
        merge_stage(plan_path=plan_path, run_root=run_root, out_dir=merged,
                    contract=self.contract)
        return {'base': base, 'plan': plan_path, 'run': run_root, 'merged': merged}

    def read_candidate(self, out_dir, name):
        return read(Path(out_dir) / 'candidates' / name / 'submission_20261014.json')

    def expected_documents(self, run):
        """Independent expectations recomputed from the verified branch CSVs."""
        plan = read(run['plan'])
        names = [name for shard in plan['shards'] for name in shard['names']]
        scores = {'V_official': {}, 'V_external': {}}
        for shard in plan['shards']:
            for branch in scores:
                contract_branch = BRANCH_CONTRACT[branch]
                path = (Path(run['run']) / 'chunks' / shard['name'] / 'c1'
                        / ('branch_' + branch) / contract_branch['csv'])
                with path.open(encoding='utf8', newline='') as handle:
                    for row in csv.DictReader(handle):
                        scores[branch][row['file_name']] = float(row['visual_score'])
        documents = {
            'V_official': {name: int(scores['V_official'][name] >= V_OFFICIAL_THRESHOLD)
                           for name in names},
            'V_external': {name: int(scores['V_external'][name] >= V_EXTERNAL_THRESHOLD)
                           for name in names},
            'V_OR': {name: int(scores['V_official'][name] >= V_OFFICIAL_THRESHOLD
                               or scores['V_external'][name] >= V_EXTERNAL_THRESHOLD)
                     for name in names},
            'V_AND': {name: int(scores['V_official'][name] >= V_OFFICIAL_THRESHOLD
                                and scores['V_external'][name] >= V_EXTERNAL_THRESHOLD)
                      for name in names},
        }
        with (Path(run['merged']) / 'predictions_20261014.csv').open(encoding='utf8',
                                                                     newline='') as handle:
            documents['C1'] = {row['file_name']:
                               int(float(row['c1_score']) >= PORTFOLIO_C1_THRESHOLD)
                               for row in csv.DictReader(handle)}
        return documents

    def verify_metadata_tamper(self, run, tag, mutate, contains):
        """Copy a derive output, tamper one manifest metadata field, verify must refuse."""
        base = self.work / ('copy_verify_meta_' + tag)
        if base.exists():
            shutil.rmtree(base)
        shutil.copytree(run['base'] / 'derive', base)
        manifest_path = base / 'portfolio_manifest_20261014.json'
        manifest = read(manifest_path)
        mutate(manifest)
        write(manifest_path, manifest, replace=True)
        try:
            verify_stage(portfolio_dir=base, plan_path=run['plan'], run_root=run['run'],
                         merged_receipt=run['merged'], contract=self.contract)
        except InputError as exc:
            assert contains in str(exc), 'message lacks %r: %s' % (contains, exc)
            return 'refused as expected: %s' % str(exc)[:200]
        raise AssertionError('accepted, but a refusal was expected')

    # ---------- unit fixtures ----------
    def write_branch_fixture(self, base, branch, names, scores, *, threshold_repr=None,
                             csv_label_flip=False, json_flip=False, json_extra=False,
                             json_bool=False, csv_nan=False, csv_dup=False, csv_missing=False,
                             count_delta=0, positive_delta=0, submission_sha=None,
                             skip_json=False, receipt_pass=True):
        contract_branch = BRANCH_CONTRACT[branch]
        spec = CANDIDATE_REGISTRY[branch]
        threshold = spec['threshold']
        threshold_repr = threshold_repr or spec['threshold_repr']
        branch_dir = Path(base) / 'c1' / ('branch_' + branch)
        branch_dir.mkdir(parents=True, exist_ok=True)
        labels = {name: int(scores[name] >= threshold) for name in names}
        csv_labels = dict(labels)
        if csv_label_flip:
            csv_labels[names[0]] = 1 - csv_labels[names[0]]
        rows = []
        for name in names:
            score = float('nan') if (csv_nan and name == names[0]) else scores[name]
            row = {'file_name': name, 'visual_score': repr(score), 'threshold': threshold_repr}
            if branch == 'V_official':
                row.update({'yn_score': '', 'candidate_score': repr(score),
                            'prediction': csv_labels[name]})
            else:
                row.update({'yn_3seed_mean': '', 'candidate': 'V_external',
                            'score': repr(score), 'label': csv_labels[name]})
            rows.append(row)
        if csv_dup:
            rows.append(dict(rows[0]))
        if csv_missing:
            rows = rows[1:]
        with (branch_dir / contract_branch['csv']).open('x', encoding='utf-8',
                                                        newline='') as handle:
            writer = csv.DictWriter(handle, lineterminator='\n',
                                    fieldnames=contract_branch['csv_columns'])
            writer.writeheader()
            writer.writerows(rows)
        document = dict(labels)
        if json_flip:
            document[names[0]] = 1 - document[names[0]]
        if json_extra:
            document['zzz_extra.jpg'] = 0
        json_path = branch_dir / contract_branch['json']
        if not skip_json:
            if json_bool:
                Path(json_path).write_text(json.dumps({name: bool(value) for name, value
                                                       in document.items()}, indent=1,
                                                      sort_keys=True) + '\n',
                                           encoding='utf-8', newline='')
            else:
                write(json_path, document)
        receipt = {'schema_version': 1, 'pass': receipt_pass, 'candidate': branch,
                   contract_branch['receipt_count_key']: len(names) + count_delta,
                   contract_branch['receipt_positive_key']: sum(labels.values()) + positive_delta,
                   contract_branch['receipt_threshold_key']: (threshold_repr
                                                              if contract_branch[
                                                                  'receipt_threshold_is_string']
                                                              else float(threshold_repr))}
        sha_key = contract_branch['receipt_submission_sha_key']
        if sha_key is not None:
            if submission_sha == 'zero' or not json_path.is_file():
                receipt[sha_key] = '0' * 64
            else:
                receipt[sha_key] = sha(json_path)
        write(branch_dir / contract_branch['receipt'], receipt)
        return {'name': 'shard_00', 'count': len(names), 'names': list(names)}

    def unit_branch_fixture(self, tag, branch, **mutations):
        base = self.work / ('unit_' + tag)
        names = ['a_%s.jpg' % tag, 'b_%s.jpg' % tag, 'c_%s.jpg' % tag]
        scores = {'a_%s.jpg' % tag: 0.9, 'b_%s.jpg' % tag: 0.0001, 'c_%s.jpg' % tag: 0.5}
        shard = self.write_branch_fixture(base, branch, names, scores, **mutations)
        return base, shard

    def unit_fixture_check(self, tag, branch, contains, **mutations):
        base, shard = self.unit_branch_fixture(tag, branch, **mutations)
        try:
            check_branch_shard(base, shard, branch)
        except InputError as exc:
            assert contains in str(exc), 'message lacks %r: %s' % (contains, exc)
            return 'refused as expected: %s' % str(exc)[:200]
        raise AssertionError('accepted, but a refusal was expected')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', required=True)
    parser.add_argument('--python', required=True)
    parser.add_argument('--real-out', help='canonical CLI derive output dir for attempt4')
    parser.add_argument('--only')
    args = parser.parse_args(argv)
    battery = Battery(args.work_dir, args.python, real_out=args.real_out, only=args.only)
    b = battery

    # ---------- unit: branch shard checks ----------
    def unit_valid(branch):
        base, shard = b.unit_branch_fixture('valid_' + branch, branch)
        got = check_branch_shard(base, shard, branch)
        assert sorted(got['labels']) == sorted(shard['names']), 'membership'
        assert got['sources']['csv']['sha256'] == sha(base / 'c1' / ('branch_' + branch)
                                                      / BRANCH_CONTRACT[branch]['csv'])
        return 'valid %s fixture accepted; %d labels' % (branch, len(got['labels']))

    b.run_test('unit_valid_v_official', lambda: unit_valid('V_official'))
    b.run_test('unit_valid_v_external', lambda: unit_valid('V_external'))
    b.run_test('unit_threshold_repr_drift_refused',
               lambda: b.unit_fixture_check('thr', 'V_official', 'threshold column drifted',
                                            threshold_repr='0.0147'))
    b.run_test('unit_csv_label_flip_refused',
               lambda: b.unit_fixture_check('lbl', 'V_official', 'label vs recomputed',
                                            csv_label_flip=True))
    b.run_test('unit_json_flip_refused',
               lambda: b.unit_fixture_check('jflip', 'V_official', 'integer JSON differs',
                                            json_flip=True))
    b.run_test('unit_json_extra_refused',
               lambda: b.unit_fixture_check('jextra', 'V_external', 'membership mismatch',
                                            json_extra=True))
    b.run_test('unit_json_bool_refused',
               lambda: b.unit_fixture_check('jbool', 'V_official', 'plain int 0/1',
                                            json_bool=True))
    b.run_test('unit_csv_nan_refused',
               lambda: b.unit_fixture_check('nan', 'V_external', 'non-finite', csv_nan=True))
    b.run_test('unit_csv_dup_refused',
               lambda: b.unit_fixture_check('dup', 'V_external', 'duplicate rows', csv_dup=True))
    b.run_test('unit_csv_missing_refused',
               lambda: b.unit_fixture_check('miss', 'V_official', 'membership differs',
                                            csv_missing=True))
    b.run_test('unit_receipt_count_drift_refused',
               lambda: b.unit_fixture_check('cnt', 'V_official', 'receipt count',
                                            count_delta=1))
    b.run_test('unit_receipt_positive_drift_refused',
               lambda: b.unit_fixture_check('pos', 'V_external', 'positive count',
                                            positive_delta=1))
    b.run_test('unit_submission_sha_drift_refused',
               lambda: b.unit_fixture_check('sha', 'V_external', 'submission_sha256',
                                            submission_sha='zero'))
    b.run_test('unit_receipt_pass_false_refused',
               lambda: b.unit_fixture_check('pass', 'V_official', 'pass/candidate',
                                            receipt_pass=False))
    b.run_test('unit_missing_json_refused',
               lambda: b.unit_fixture_check('nojson', 'V_external', 'Cannot read',
                                            skip_json=True))

    # ---------- unit: strict integer JSON and duplicates ----------
    b.expect('unit_int_json_float_refused', (InputError,),
             lambda: check_int_label_json({'a.jpg': 1.0}, ['a.jpg'], 'unit'))
    b.expect('unit_int_json_missing_refused', (InputError,),
             lambda: check_int_label_json({'a.jpg': 0}, ['a.jpg', 'b.jpg'], 'unit'))

    def unit_duplicates():
        pair = duplicate_pairs({'A': {'x': 0, 'y': 1}, 'B': {'x': 0, 'y': 1},
                                'C': {'x': 1, 'y': 1}})
        assert pair == [{'candidates': ['A', 'B'], 'rows': 2}], repr(pair)
        assert duplicate_pairs({'A': {'x': 0}, 'B': {'x': 1}}) == []
        return 'identical pair found; different pair not flagged'

    b.run_test('unit_duplicates', unit_duplicates)

    def unit_formal_closure():
        plan = {'manifest': {'sha256': '733ca129ac78a682fb3d32b1a284a96859e4990e03f449709c71e5ca1f5198b7'}}
        good = {'test_manifest_sha256': plan['manifest']['sha256']}
        bindings = {'acceptance_receipt_sha256': 'c' * 64}
        check_formal_closure(good, plan, bindings, {'formal_gate': 'satisfied'})
        for run_bindings, plan_doc, binding_doc, manifest_doc, want in (
                (good, plan, {'acceptance_receipt_sha256': None},
                 {'formal_gate': 'satisfied'}, 'acceptance-bound'),
                (good, plan, bindings, {'formal_gate': 'not_applicable'}, 'acceptance gate'),
                ({'test_manifest_sha256': 'f' * 64}, plan, bindings,
                 {'formal_gate': 'satisfied'}, 'test manifest closure')):
            try:
                check_formal_closure(run_bindings, plan_doc, binding_doc, manifest_doc)
            except InputError as exc:
                assert want in str(exc), str(exc)
            else:
                raise AssertionError('formal closure accepted %r' % want)
        return 'formal closure: pass on acceptance-bound, refusals for the three gaps'

    b.run_test('unit_formal_closure', unit_formal_closure)

    # ---------- synthetic end-to-end ----------
    synth = {}

    def synth_happy():
        run = synth['happy'] = b.make_synth_run('happy')
        out_dir = run['base'] / 'derive'
        manifest = derive_stage(plan_path=run['plan'], run_root=run['run'], out_dir=out_dir,
                                merged_receipt=run['merged'], contract=b.contract)
        assert manifest['complete'] is True, 'expected complete manifest'
        assert manifest['mode'] == 'engineering', manifest['mode']
        assert manifest['formal_test_inference_started'] is False
        expected = b.expected_documents(run)
        for name in ('V_official', 'V_external', 'V_OR', 'V_AND'):
            assert b.read_candidate(out_dir, name) == expected[name], name
        assert manifest['duplicate_pairs'] == duplicate_pairs(
            {name: expected[name] for name in expected}), 'duplicates'
        receipt = verify_stage(portfolio_dir=out_dir, plan_path=run['plan'],
                               run_root=run['run'], merged_receipt=run['merged'],
                               contract=b.contract)
        assert receipt['pass'] is True and receipt['complete'] is True
        assert receipt['candidates']['V_OR']['matches_recomputation'] is True
        assert receipt['c1_reference']['reverified'] is True
        return ('derive+verify pass; candidates match independent recomputation; '
                'OR=%d AND=%d of %d images'
                % (sum(expected['V_OR'].values()), sum(expected['V_AND'].values()),
                   len(expected['V_OR'])))

    b.run_test('synth_happy_derive_verify', synth_happy)

    def synth_no_reference():
        run = synth['happy']
        out_dir = run['base'] / 'derive_noref'
        manifest = derive_stage(plan_path=run['plan'], run_root=run['run'], out_dir=out_dir,
                                contract=b.contract)
        assert manifest['complete'] is False, 'expected incomplete manifest'
        assert manifest['missing'] == ['C1_reference'], manifest['missing']
        receipt = verify_stage(portfolio_dir=out_dir, plan_path=run['plan'],
                               run_root=run['run'], contract=b.contract)
        assert receipt['pass'] is True and receipt['complete'] is False
        assert receipt['c1_reference'] is None
        return 'derive without merged C1: complete=False (C1_reference missing); verify pass'

    b.run_test('synth_derive_without_c1_reference', synth_no_reference)

    def synth_copy(tag):
        run = synth['happy']
        base = b.work / ('copy_' + tag)
        if base.exists():
            shutil.rmtree(base)
        shutil.copytree(run['run'], base / 'run')
        shutil.copytree(run['merged'], base / 'merged')
        shutil.copy2(run['plan'], base / 'plan_20261014.json')
        return base

    def synth_missing_shard():
        base = synth_copy('missing_shard')
        shutil.rmtree(base / 'run' / 'chunks' / 'shard_01')

        def body():
            derive_stage(plan_path=base / 'plan_20261014.json', run_root=base / 'run',
                         out_dir=base / 'out', merged_receipt=base / 'merged',
                         contract=b.contract)
        b.expect('synth_missing_shard_refused', (InputError,), body, contains='shard_01')
        return 'refused'

    if b.selected('synth'):
        synth_missing_shard()

    def synth_running_state():
        base = synth_copy('running')
        state_path = base / 'run' / 'chunks' / 'shard_00' / 'chunk_state.json'
        state = read(state_path)
        state['state'] = 'RUNNING'
        write(state_path, state, replace=True)

        def body():
            derive_stage(plan_path=base / 'plan_20261014.json', run_root=base / 'run',
                         out_dir=base / 'out', merged_receipt=base / 'merged',
                         contract=b.contract)
        b.expect('synth_running_state_refused', (InputError,), body, contains='RUNNING')
        return 'refused'

    if b.selected('synth'):
        synth_running_state()

    def synth_binding_drift():
        base = synth_copy('binding')
        manifest_path = base / 'run' / 'run_manifest_20261014.json'
        manifest = read(manifest_path)
        manifest['bindings']['plan_sha256'] = '0' * 64
        write(manifest_path, manifest, replace=True)

        def body():
            derive_stage(plan_path=base / 'plan_20261014.json', run_root=base / 'run',
                         out_dir=base / 'out', merged_receipt=base / 'merged',
                         contract=b.contract)
        b.expect('synth_binding_drift_refused', (InputError,), body, contains='plan_sha256')
        return 'refused'

    if b.selected('synth'):
        synth_binding_drift()

    def synth_plan_drift():
        base = synth_copy('plan_drift')
        plan_path = base / 'plan_20261014.json'
        plan = read(plan_path)
        plan['created_at_utc'] = '2099-01-01T00:00:00Z'
        write(plan_path, plan, replace=True)

        def body():
            derive_stage(plan_path=plan_path, run_root=base / 'run', out_dir=base / 'out',
                         merged_receipt=base / 'merged', contract=b.contract)
        b.expect('synth_plan_bytes_drift_refused', (InputError,), body,
                 contains='Incoming plan bytes')
        return 'refused'

    if b.selected('synth'):
        synth_plan_drift()

    def synth_out_exists():
        run = synth['happy']
        out_dir = run['base'] / 'derive'
        assert out_dir.is_dir()

        def body():
            derive_stage(plan_path=run['plan'], run_root=run['run'], out_dir=out_dir,
                         merged_receipt=run['merged'], contract=b.contract)
        b.expect('synth_existing_out_dir_refused', (InputError,), body,
                 contains='Preserve the existing output directory')
        return 'refused'

    if b.selected('synth'):
        synth_out_exists()

    def synth_unknown_candidate():
        run = synth['happy']

        def body():
            derive_stage(plan_path=run['plan'], run_root=run['run'],
                         out_dir=run['base'] / 'derive_unknown', candidates=['V_nope'],
                         contract=b.contract)
        b.expect('synth_unknown_candidate_refused', (InputError,), body,
                 contains='not in the fixed registry')
        return 'refused'

    if b.selected('synth'):
        synth_unknown_candidate()

    def synth_official_json_tamper():
        base = synth_copy('official_json')
        json_path = (base / 'run' / 'chunks' / 'shard_00' / 'c1' / 'branch_V_official'
                     / 'submission.json')
        document = read(json_path)
        victim = sorted(document)[0]
        document[victim] = 1 - document[victim]
        write(json_path, document, replace=True)
        plan = read(base / 'plan_20261014.json')
        shard = plan['shards'][0]
        # The mainline shard trust path does NOT anchor the branch integer JSON: prove the
        # gap exists, then prove the portfolio derive closes it.
        load_verified_shard(base / 'run' / 'chunks' / shard['name'], shard=shard,
                            contract=b.contract)

        def body():
            derive_stage(plan_path=base / 'plan_20261014.json', run_root=base / 'run',
                         out_dir=base / 'out', merged_receipt=base / 'merged',
                         contract=b.contract)
        b.expect('synth_official_json_tamper_refused', (InputError,), body,
                 contains='integer JSON differs')
        return 'mainline shard check passed on tampered branch JSON; portfolio derive refused'

    if b.selected('synth'):
        synth_official_json_tamper()

    def synth_external_json_tamper():
        base = synth_copy('external_json')
        json_path = (base / 'run' / 'chunks' / 'shard_00' / 'c1' / 'branch_V_external'
                     / 'submission_20261009.json')
        document = read(json_path)
        # Same labels, different bytes: the semantic checks pass and only the receipt's
        # submission_sha256 anchor can catch this.
        Path(json_path).write_text(json.dumps(document, indent=2, sort_keys=True) + '\n',
                                   encoding='utf-8', newline='')

        def body():
            derive_stage(plan_path=base / 'plan_20261014.json', run_root=base / 'run',
                         out_dir=base / 'out', merged_receipt=base / 'merged',
                         contract=b.contract)
        b.expect('synth_external_json_tamper_refused', (InputError,), body,
                 contains='submission_sha256')
        return 'refused'

    if b.selected('synth'):
        synth_external_json_tamper()

    def synth_branch_csv_tamper():
        base = synth_copy('branch_csv')
        csv_path = (base / 'run' / 'chunks' / 'shard_00' / 'c1' / 'branch_V_official'
                    / 'detailed_scores.csv')
        lines = csv_path.read_text(encoding='utf-8').splitlines()
        fields = lines[1].split(',')
        fields[-1] = '1' if fields[-1] == '0' else '0'
        lines[1] = ','.join(fields)
        csv_path.write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='')
        plan = read(base / 'plan_20261014.json')
        shard = plan['shards'][0]

        def inner():
            load_verified_shard(base / 'run' / 'chunks' / shard['name'], shard=shard,
                                contract=b.contract)
        b.expect('synth_branch_csv_tamper_refused_by_mainline', (InputError,), inner,
                 contains='artifacts')
        return 'branch CSV is anchored by the mainline shard artifacts map; refused there'

    if b.selected('synth'):
        synth_branch_csv_tamper()

    def synth_merged_tamper():
        base = synth_copy('merged_tamper')
        submission_path = base / 'merged' / 'submission_20261014.json'
        document = read(submission_path)
        victim = sorted(document)[0]
        document[victim] = 1 - document[victim]
        write(submission_path, document, replace=True)

        def body():
            derive_stage(plan_path=base / 'plan_20261014.json', run_root=base / 'run',
                         out_dir=base / 'out', merged_receipt=base / 'merged',
                         contract=b.contract)
        b.expect('synth_merged_c1_tamper_refused', (InputError,), body,
                 contains='artifacts bytes != receipt record')
        return 'refused'

    if b.selected('synth'):
        synth_merged_tamper()

    def synth_verify_output_tamper():
        run = synth['happy']
        base = b.work / ('copy_verify_output')
        if base.exists():
            shutil.rmtree(base)
        shutil.copytree(run['base'] / 'derive', base)
        submission_path = base / 'candidates' / 'V_OR' / 'submission_20261014.json'
        document = read(submission_path)
        victim = sorted(document)[0]
        document[victim] = 1 - document[victim]
        write(submission_path, document, replace=True)

        def body():
            verify_stage(portfolio_dir=base, plan_path=run['plan'], run_root=run['run'],
                         merged_receipt=run['merged'], contract=b.contract)
        b.expect('synth_verify_output_tamper_refused', (InputError,), body,
                 contains='differ from the recomputation')
        return 'refused'

    if b.selected('synth'):
        synth_verify_output_tamper()

    def synth_verify_receipt_tamper():
        run = synth['happy']
        base = b.work / ('copy_verify_receipt')
        if base.exists():
            shutil.rmtree(base)
        shutil.copytree(run['base'] / 'derive', base)
        receipt_path = base / 'candidates' / 'V_AND' / 'receipt_20261014.json'
        receipt = read(receipt_path)
        receipt['labels_positive'] += 1
        write(receipt_path, receipt, replace=True)

        def body():
            verify_stage(portfolio_dir=base, plan_path=run['plan'], run_root=run['run'],
                         merged_receipt=run['merged'], contract=b.contract)
        b.expect('synth_verify_receipt_tamper_refused', (InputError,), body,
                 contains='receipt bytes != manifest record')
        return 'refused'

    if b.selected('synth'):
        synth_verify_receipt_tamper()

    def synth_verify_manifest_metadata():
        run = synth['happy']
        cases = [
            ('candidate_threshold_formula',
             lambda m: m['candidates']['V_AND'].update({'formula': 'always >= 0.5',
                                                        'thresholds': {'V_official': 0.5,
                                                                       'V_external': 0.5}}),
             'Manifest candidate V_AND.formula differs from the frozen metadata'),
            ('registry_formula',
             lambda m: m['registry']['V_OR'].update({'formula': 'always_positive'}),
             'Manifest registry.V_OR.formula differs from the frozen metadata'),
            ('portfolio_source_identity',
             lambda m: m['portfolio_source_binding'].update({'source_sha256': '0' * 64}),
             'Manifest portfolio_source_binding.source_sha256 differs from the frozen metadata'),
            ('unselected_extra_candidate',
             lambda m: m['candidates'].update({'UNREGISTERED': {'kind': 'branch'}}),
             'Manifest candidate records differ from selected candidates'),
            ('duplicate_selected_candidate',
             lambda m: m['selected'].append('V_external'),
             'Manifest selected contains duplicate candidates'),
            ('formal_scope_claim',
             lambda m: m.update({'formal_test_inference_started': True,
                                 'boundary': 'formal submission approval'}),
             'Manifest formal flag differs from the frozen metadata'),
            ('formal_flag_string',
             lambda m: m.update({'formal_test_inference_started': 'true'}),
             'Manifest formal flag type mismatch'),
            ('boundary_text',
             lambda m: m.update({'boundary': 'formal submission approval'}),
             'Manifest boundary differs from the frozen metadata'),
            ('complete_string',
             lambda m: m.update({'complete': 'true'}),
             'Completeness flag differs from the recomputation'),
            ('duplicates_pointer',
             lambda m: m.update({'duplicates': 'nowhere.json'}),
             'Manifest duplicates path differs from the frozen metadata'),
            ('package_path',
             lambda m: m.update({'package': 'F:/elsewhere/fake_package'}),
             'Manifest package differs from the frozen metadata'),
            ('run_root_path',
             lambda m: m.update({'run_root': 'F:/elsewhere/run'}),
             'Manifest run_root differs from the frozen metadata'),
            ('c1_threshold',
             lambda m: m.update({'c1_threshold_repr': '0.5'}),
             'Manifest C1 threshold differs from the frozen metadata'),
        ]
        for tag, mutate, contains in cases:
            b.run_test('synth_verify_manifest_' + tag + '_refused',
                       lambda tag=tag, mutate=mutate, contains=contains:
                       b.verify_metadata_tamper(run, tag, mutate, contains))

    if b.selected('synth'):
        synth_verify_manifest_metadata()

    # ---------- synthetic runs with portfolio-knob faults ----------
    def synth_fault(tag, knob, expect_name, contains):
        run = b.make_synth_run(tag, portfolio_env=knob)

        def body():
            derive_stage(plan_path=run['plan'], run_root=run['run'],
                         out_dir=run['base'] / 'derive', merged_receipt=run['merged'],
                         contract=b.contract)
        b.expect(expect_name, (InputError,), body, contains=contains)
        return 'refused'

    if b.selected('synth'):
        synth_fault('thr_drift', {'FAKE_PORTFOLIO_V_OFFICIAL_THRESHOLD_REPR': '0.0147'},
                'synth_branch_threshold_drift_refused', 'threshold column drifted')
    if b.selected('synth'):
        synth_fault('count_drift', {'FAKE_PORTFOLIO_V_OFFICIAL_COUNT_DELTA': '1'},
                'synth_receipt_count_drift_refused', 'receipt count')
    if b.selected('synth'):
        synth_fault('labels_drift', {'FAKE_PORTFOLIO_V_EXTERNAL_LABELS_DELTA': '1'},
                'synth_external_labels_drift_refused', 'positive count')
    if b.selected('synth'):
        synth_fault('sha_drift', {'FAKE_PORTFOLIO_V_EXTERNAL_SUBMISSION_SHA': 'zero'},
                'synth_external_submission_sha_drift_refused', 'submission_sha256')
    if b.selected('synth'):
        synth_fault('no_official_json', {'FAKE_PORTFOLIO_V_OFFICIAL_JSON': 'skip'},
                'synth_missing_official_json_refused', 'Cannot read')

    # ---------- real: B attempt4 31-image run (read-only) ----------
    def real_available():
        return (REAL_PLAN31.is_file() and REAL_RUN31.is_dir() and REAL_MERGED31.is_dir()
                and REAL_BASELINE.is_file())

    def real_cli_derive():
        assert b.real_out is not None, '--real-out not provided'
        assert not (b.real_out.exists() and any(b.real_out.iterdir())), \
            'real output dir exists and is not empty; preserve it and choose a new attempt'
        completed = subprocess.run(
            [b.python, '-m', 'scripts.competition_portfolio_20261014', 'derive',
             '--plan', str(REAL_PLAN31), '--run-root', str(REAL_RUN31),
             '--out-dir', str(b.real_out), '--merged-receipt', str(REAL_MERGED31)],
            cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=1800)
        assert completed.returncode == 0, 'exit %d\n%s' % (completed.returncode,
                                                           completed.stderr[-800:])
        manifest = read(b.real_out / 'portfolio_manifest_20261014.json')
        assert manifest['complete'] is True and manifest['mode'] == 'engineering'
        assert manifest['formal_test_inference_started'] is False
        assert sorted(manifest['candidates']) == ['V_AND', 'V_OR', 'V_external', 'V_official']
        assert manifest['c1_reference'] is not None
        return ('CLI derive pass; %d candidates + C1 reference; boundary=engineering'
                % len(manifest['candidates']))

    def real_cli_verify():
        completed = subprocess.run(
            [b.python, '-m', 'scripts.competition_portfolio_20261014', 'verify',
             '--portfolio-dir', str(b.real_out), '--plan', str(REAL_PLAN31),
             '--run-root', str(REAL_RUN31), '--merged-receipt', str(REAL_MERGED31)],
            cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=1800)
        assert completed.returncode == 0, 'exit %d\n%s' % (completed.returncode,
                                                           completed.stderr[-800:])
        receipt = read(b.real_out / 'verify_receipt_20261014.json')
        assert receipt['pass'] is True and receipt['mode'] == 'engineering'
        return 'CLI verify pass on the canonical derive output'

    def real_baseline_crosscheck():
        assert sha(REAL_BASELINE) == REAL_BASELINE_SHA, 'baseline CSV SHA drift'
        with REAL_BASELINE.open(encoding='utf8', newline='') as handle:
            rows = {row['file_name']: row for row in csv.DictReader(handle)}
        assert len(rows) == 31, 'baseline row count %d' % len(rows)
        expected = {'V_official': {}, 'V_external': {}, 'V_OR': {}, 'V_AND': {}}
        for name, row in rows.items():
            old = float(row['old_visual_score'])
            ext = float(row['ext_visual_score'])
            expected['V_official'][name] = int(old >= V_OFFICIAL_THRESHOLD)
            expected['V_external'][name] = int(ext >= V_EXTERNAL_THRESHOLD)
            expected['V_OR'][name] = int(old >= V_OFFICIAL_THRESHOLD
                                         or ext >= V_EXTERNAL_THRESHOLD)
            expected['V_AND'][name] = int(old >= V_OFFICIAL_THRESHOLD
                                          and ext >= V_EXTERNAL_THRESHOLD)
        for name in expected:
            stored = b.read_candidate(b.real_out, name)
            assert stored == expected[name], 'candidate %s != baseline recomputation' % name
        manifest = read(b.real_out / 'portfolio_manifest_20261014.json')
        c1 = manifest['c1_reference']
        assert c1['labels_positive'] == sum(
            int(float(row['c1_score']) >= PORTFOLIO_C1_THRESHOLD) for row in rows.values()), \
            'C1 reference labels'
        return ('all 4 candidate mappings == exact recomputation from the independent '
                'whole-batch baseline CSV (sha %s)' % REAL_BASELINE_SHA[:12])

    def real_verify_manifest_metadata():
        base = b.work / 'copy_real_meta'
        if base.exists():
            shutil.rmtree(base)
        shutil.copytree(b.real_out, base)
        manifest_path = base / 'portfolio_manifest_20261014.json'
        manifest = read(manifest_path)
        manifest['candidates']['V_external'].update(
            {'formula': 'ext_visual_score >= 0.5', 'thresholds': {'threshold': 0.5}})
        write(manifest_path, manifest, replace=True)
        completed = subprocess.run(
            [b.python, '-m', 'scripts.competition_portfolio_20261014', 'verify',
             '--portfolio-dir', str(base), '--plan', str(REAL_PLAN31),
             '--run-root', str(REAL_RUN31), '--merged-receipt', str(REAL_MERGED31)],
            cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=1800)
        assert completed.returncode == 2, 'exit %d != 2\n%s' % (completed.returncode,
                                                                completed.stderr[-800:])
        assert 'frozen metadata' in completed.stderr, completed.stderr[-800:]
        return 'tampered 31-image manifest metadata refused with exit 2'

    def real_verify_tamper():
        base = b.work / 'copy_real_verify'
        if base.exists():
            shutil.rmtree(base)
        shutil.copytree(b.real_out, base)
        submission_path = base / 'candidates' / 'V_external' / 'submission_20261014.json'
        document = read(submission_path)
        victim = sorted(document)[0]
        document[victim] = 1 - document[victim]
        write(submission_path, document, replace=True)
        completed = subprocess.run(
            [b.python, '-m', 'scripts.competition_portfolio_20261014', 'verify',
             '--portfolio-dir', str(base), '--plan', str(REAL_PLAN31),
             '--run-root', str(REAL_RUN31), '--merged-receipt', str(REAL_MERGED31)],
            cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=1800)
        assert completed.returncode == 2, 'exit %d != 2\n%s' % (completed.returncode,
                                                                completed.stderr[-800:])
        assert 'differ from the recomputation' in completed.stderr, completed.stderr[-800:]
        return 'tampered copy refused with exit 2; original evidence untouched'

    if real_available() and b.selected('real'):
        b.run_test('real_cli_derive', real_cli_derive)
        b.run_test('real_cli_verify', real_cli_verify)
        b.run_test('real_baseline_crosscheck', real_baseline_crosscheck)
        b.run_test('real_verify_tamper_refused', real_verify_tamper)
        b.run_test('real_verify_manifest_metadata_refused', real_verify_manifest_metadata)
    elif b.selected('real'):
        b._record('real_group', False, 'attempt4 material not found; real group skipped', 0.0)

    passed = sum(1 for item in b.results if item['pass'])
    failed = [item for item in b.results if not item['pass']]
    receipt = {'schema_version': 1, 'scope': 'competition_portfolio_20261014_battery',
               'created_at_utc': now_utc(), 'python': b.python,
               'work_dir': str(b.work.resolve()),
               'real_out': str(b.real_out.resolve()) if b.real_out else None,
               'portfolio_source_binding': portfolio_source_binding_stable(),
               'mainline_source_sha256': mainline_source_sha256(),
               'results': b.results, 'passed': passed, 'total': len(b.results),
               'failed': [item['name'] for item in failed],
               'boundary': ('synthetic + engineering-anchor CPU evidence only; the 31-image '
                            'group is NOT an official test result and NOT a submission '
                            'approval')}
    receipt_path = b.work / 'cpu_receipt_20261014.json'
    write(receipt_path, receipt)
    print(json.dumps({'battery': 'PASS' if not failed else 'FAIL', 'passed': passed,
                      'total': len(b.results), 'failed': [item['name'] for item in failed],
                      'receipt': str(receipt_path), 'receipt_sha256': sha(receipt_path)}))
    return 0 if not failed else 1


if __name__ == '__main__':
    sys.exit(main())
