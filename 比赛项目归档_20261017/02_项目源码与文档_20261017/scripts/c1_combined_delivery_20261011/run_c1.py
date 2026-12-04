"""C1 wrapper: run both frozen branch packs, fuse probabilities, emit the strict JSON.

The wrapper never loads a model itself. Each branch runs its own packaged inference entry
(`predict`) in its own subprocess with the pack's own code root, so the branch arithmetic,
views, precision and pack identity are exactly the frozen ones. The wrapper then reads the
two branch prediction files, applies `(p_old + p_ext) / 2` in double precision, applies the
single C1 threshold and writes the strict integer submission plus detailed scores.

Usage (paths inside a built package):
  python -m scripts.c1_combined_delivery_20261011.run_c1 branch --package R --branch V_official \
      --images IMAGES.json --out OUT [--images-root DIR] [--python PY]
  python -m scripts.c1_combined_delivery_20261011.run_c1 run --package R --images IMAGES.json \
      --out OUT [--images-root DIR] [--python PY] [--offline]
  python -m scripts.c1_combined_delivery_20261011.run_c1 check --package R --c1 OUT --anchor OLD_OUT \
      --anchor-ext EXT_OUT [--single OUT ...] [--reload OUT]
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

if __package__ in (None, ''):  # direct script execution: make `scripts` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = 'scripts.c1_combined_delivery_20261011'

from .common import (BRANCHES, CONTRACT, C1_THRESHOLD, C1_THRESHOLD_REPR, InputError, SCOPE,
                     SCOPE_PREDICT, fuse, fusion_exactness, label_of, object_sha, read, sha,
                     validate_submission, verify_manifest, write)


def load_images(list_path, images_root):
    items = read(list_path)
    if not isinstance(items, list) or not items:
        raise InputError('Image list must be a non-empty JSON list')
    paths = []
    for item in items:
        path = Path(item)
        if not path.is_absolute():
            if not images_root:
                raise InputError('Relative image entry needs --images-root: ' + item)
            path = Path(images_root) / item
        if not path.is_file():
            raise InputError('Missing image: ' + str(path))
        paths.append(path)
    names = [path.name for path in paths]
    if len(set(names)) != len(names):
        raise InputError('Image list has duplicate names')
    return paths, names


class VramSampler(threading.Thread):
    """Peak device memory observed while a branch subprocess runs (0.5 s polling)."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak_mib = 0
        self._stop_event = threading.Event()
        self.available = True

    def run(self):
        while not self._stop_event.is_set():
            try:
                out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used',
                                      '--format=csv,noheader,nounits'],
                                     capture_output=True, text=True, timeout=5)
                values = [int(line.strip()) for line in out.stdout.splitlines() if line.strip()]
                self.peak_mib = max(self.peak_mib, max(values))
            except Exception:
                self.available = False
                return
            self._stop_event.wait(0.5)

    def stop(self):
        self._stop_event.set()
        self.join(timeout=5)


def run_branch(package_root, branch_name, images_path, out_dir, python_exe, offline=False):
    """Run one branch pack's own frozen `predict` entry in a subprocess."""
    package_root = Path(package_root)
    spec = BRANCHES[branch_name]
    pack_dir = package_root / spec['pack']
    code_root = pack_dir / 'code'
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise InputError('Preserve the existing attempt: ' + str(out_dir))
    # The pack's own predict refuses an existing out dir, so the branch CLI creates it;
    # the run log lives next to it under the wrapper's own name.
    log_path = out_dir.parent / (out_dir.name + '_branch_run.log')
    if log_path.exists():
        raise InputError('Preserve the existing branch log: ' + str(log_path))
    env = os.environ.copy()
    inherited = env.get('PYTHONPATH', '')
    env['PYTHONPATH'] = str(code_root) + (os.pathsep + inherited if inherited else '')
    env['HF_HUB_OFFLINE'] = '1'
    env['TRANSFORMERS_OFFLINE'] = '1'
    if offline:
        env['C1_OFFLINE_SOCKET_BLOCK'] = '1'
    cmd = [python_exe, '-m', spec['entry_module'], 'predict', '--pack', str(pack_dir),
           '--images', str(images_path), '--out', str(out_dir)]
    log = log_path.open('x', encoding='utf8')
    sampler = VramSampler()
    sampler.start()
    started = time.perf_counter()
    try:
        completed = subprocess.run(cmd, cwd=str(out_dir.parent), env=env, stdout=log,
                                   stderr=subprocess.STDOUT)
    finally:
        log.close()
        seconds = time.perf_counter() - started
        sampler.stop()
    if completed.returncode != 0:
        raise InputError('Branch %s exited %d; see %s' % (branch_name, completed.returncode,
                                                          log_path))
    receipt_name = 'run_receipt.json' if branch_name == 'V_official' else 'predict_receipt_20261009.json'
    receipt = read(out_dir / receipt_name)
    recorded = receipt.get('pack_sha256')
    if recorded != spec['pack_sha256']:
        raise InputError('Branch %s pack identity drift: %s' % (branch_name, recorded))
    return {
        'branch': branch_name, 'out_dir': str(out_dir), 'seconds': seconds,
        'peak_vram_mib': sampler.peak_mib if sampler.available else None,
        'pack_sha256': recorded, 'manifest_sha256': receipt.get('pack_manifest_sha256'),
        'receipt': str(out_dir / receipt_name), 'receipt_sha256': sha(out_dir / receipt_name),
        'log': str(log_path), 'log_sha256': sha(log_path),
        'offline': offline, 'command': cmd,
    }


def read_branch_scores(package_root, branch_name, out_dir):
    spec = BRANCHES[branch_name]
    path = Path(out_dir) / spec['predictions_file']
    scores = {}
    with path.open(encoding='utf8', newline='') as handle:
        for row in csv.DictReader(handle):
            scores[row['file_name']] = float(row[spec['score_column']])
    return scores


def run_c1(package_root, images_path, out_dir, python_exe, offline=False, images_root=None):
    package_root = Path(package_root)
    manifest = verify_manifest(package_root)
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise InputError('Preserve the existing attempt: ' + str(out_dir))
    out_dir.mkdir(parents=True)
    paths, names = load_images(images_path, images_root)
    started = time.perf_counter()
    branches = {}
    for branch_name in ('V_official', 'V_external'):
        branches[branch_name] = run_branch(package_root, branch_name, images_path,
                                           out_dir / ('branch_' + branch_name), python_exe,
                                           offline=offline)
    fusion_started = time.perf_counter()
    old_scores = read_branch_scores(package_root, 'V_official', out_dir / 'branch_V_official')
    ext_scores = read_branch_scores(package_root, 'V_external', out_dir / 'branch_V_external')
    if set(old_scores) != set(names) or set(ext_scores) != set(names):
        raise InputError('Branch prediction membership mismatch')
    rows, document = [], {}
    worst_exactness = 0.0
    for name in names:
        p_old, p_ext = old_scores[name], ext_scores[name]
        c1_score = fuse(p_old, p_ext)
        label = label_of(c1_score)
        document[name] = label
        worst_exactness = max(worst_exactness, float(fusion_exactness(p_old, p_ext, c1_score)))
        rows.append({'file_name': name, 'old_visual_score': repr(p_old),
                     'ext_visual_score': repr(p_ext), 'c1_score': repr(c1_score),
                     'threshold': C1_THRESHOLD_REPR, 'label': label})
    validate_submission(document, names)
    fusion_seconds = time.perf_counter() - fusion_started
    write(out_dir / 'submission_20261011.json', document)
    with (out_dir / 'predictions_20261011.csv').open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['file_name', 'old_visual_score',
                                                    'ext_visual_score', 'c1_score', 'threshold',
                                                    'label'], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    total_seconds = time.perf_counter() - started
    receipt = {
        'schema_version': 1, 'scope': SCOPE_PREDICT, 'pass': True, 'candidate': 'C1',
        'formula': CONTRACT['fusion'], 'threshold': C1_THRESHOLD_REPR,
        'images': len(names), 'labels': sum(document.values()),
        'combined_pack_sha256': manifest['pack_sha256'],
        'combined_manifest_sha256': sha(package_root / 'combined_manifest_20261011.json'),
        'branches': {name: {key: value for key, value in info.items() if key != 'command'}
                     for name, info in branches.items()},
        'timings': {'branches_seconds': {name: info['seconds'] for name, info in branches.items()},
                    'fusion_seconds': fusion_seconds, 'total_seconds': total_seconds},
        'peak_vram_mib': {name: info['peak_vram_mib'] for name, info in branches.items()},
        'fusion_exactness_max_abs_error': worst_exactness,
        'submission_sha256': sha(out_dir / 'submission_20261011.json'),
        'predictions_sha256': sha(out_dir / 'predictions_20261011.csv'),
        'python': sys.version.split()[0], 'executable': python_exe,
        'offline': offline,
        'notes': {'branch_thresholds_applied': False, 'shared_prefix_optimization': False,
                  'fusion_level': 'probability', 'branch_runs_are_their_own_entry_points': True,
                  'offline_mechanism': ('HF offline env + python socket block (container forbids '
                                        'unshare)') if offline else None},
    }
    write(out_dir / 'run_receipt_20261011.json', receipt)
    print(json.dumps({'C1': len(names), 'positive': sum(document.values()),
                      'threshold': C1_THRESHOLD_REPR, 'total_seconds': total_seconds}))
    return receipt


def check(package_root, c1_out, anchors, singles, reload_out):
    """Anchor equality, fusion arithmetic, labels, single-vs-list and reload equality."""
    c1_out = Path(c1_out)
    c1_rows = {}
    with (c1_out / 'predictions_20261011.csv').open(encoding='utf8', newline='') as handle:
        for row in csv.DictReader(handle):
            c1_rows[row['file_name']] = row
    result = {'scope': SCOPE + '_check', 'pass': True, 'checks': {}}

    def record(name, ok, detail=None):
        result['checks'][name] = {'pass': bool(ok), 'detail': detail}
        if not ok:
            result['pass'] = False

    for branch_name, anchor_dir in anchors.items():
        anchor = read_branch_scores(package_root, branch_name, anchor_dir)
        column = 'old_visual_score' if branch_name == 'V_official' else 'ext_visual_score'
        mismatches = []
        for name, row in c1_rows.items():
            if name not in anchor:
                mismatches.append((name, 'missing'))
            elif float(row[column]) != anchor[name]:
                mismatches.append((name, float(row[column]), anchor[name]))
        record('anchor_' + branch_name, not mismatches, mismatches[:5] or 'all equal')

    bad_fusion, bad_label, worst = [], [], 0.0
    for name, row in c1_rows.items():
        p_old, p_ext = float(row['old_visual_score']), float(row['ext_visual_score'])
        recomputed = fuse(p_old, p_ext)
        if recomputed != float(row['c1_score']):
            bad_fusion.append(name)
        if int(row['label']) != label_of(float(row['c1_score'])):
            bad_label.append(name)
        worst = max(worst, float(fusion_exactness(p_old, p_ext, float(row['c1_score']))))
    record('fusion_arithmetic_exact', not bad_fusion, bad_fusion[:5] or 'all exact')
    record('labels_match_threshold', not bad_label, bad_label[:5] or 'all match')
    result['fusion_exactness_max_abs_error'] = worst
    record('fusion_exactness_within_half_ulp', worst <= 2.0 ** -53, worst)

    submission = read(c1_out / 'submission_20261011.json')
    names = sorted(c1_rows)
    try:
        validate_submission(submission, names)
        record('strict_json_submission', True, len(names))
    except InputError as exc:
        record('strict_json_submission', False, str(exc))

    for single_dir in singles:
        single_rows = {}
        with (Path(single_dir) / 'predictions_20261011.csv').open(encoding='utf8', newline='') as handle:
            for row in csv.DictReader(handle):
                single_rows[row['file_name']] = row
        diffs = []
        for name, row in single_rows.items():
            if name not in c1_rows:
                diffs.append((name, 'not in list'))
            elif (float(row['c1_score']) != float(c1_rows[name]['c1_score'])
                  or int(row['label']) != int(c1_rows[name]['label'])
                  or float(row['old_visual_score']) != float(c1_rows[name]['old_visual_score'])
                  or float(row['ext_visual_score']) != float(c1_rows[name]['ext_visual_score'])):
                diffs.append(name)
        record('single_vs_list_' + Path(single_dir).name, not diffs, diffs[:5] or 'equal')

    if reload_out:
        reload_rows = {}
        with (Path(reload_out) / 'predictions_20261011.csv').open(encoding='utf8', newline='') as handle:
            for row in csv.DictReader(handle):
                reload_rows[row['file_name']] = row
        diffs = [name for name in c1_rows
                 if name not in reload_rows
                 or (float(reload_rows[name]['c1_score']) != float(c1_rows[name]['c1_score'])
                     or int(reload_rows[name]['label']) != int(c1_rows[name]['label']))]
        record('reload_equal', not diffs, diffs[:5] or 'equal')
        record('reload_submission_equal',
               read(Path(reload_out) / 'submission_20261011.json') == submission, 'compared')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog='c1_combined_delivery_20261011.run_c1')
    sub = parser.add_subparsers(dest='command', required=True)
    item = sub.add_parser('branch')
    item.add_argument('--package', required=True)
    item.add_argument('--branch', required=True, choices=sorted(BRANCHES))
    item.add_argument('--images', required=True)
    item.add_argument('--images-root')
    item.add_argument('--out', required=True)
    item.add_argument('--python', default=sys.executable)
    item.add_argument('--offline', action='store_true')
    item = sub.add_parser('run')
    item.add_argument('--package', required=True)
    item.add_argument('--images', required=True)
    item.add_argument('--images-root')
    item.add_argument('--out', required=True)
    item.add_argument('--python', default=sys.executable)
    item.add_argument('--offline', action='store_true')
    item = sub.add_parser('check')
    item.add_argument('--package', required=True)
    item.add_argument('--c1', required=True)
    item.add_argument('--anchor', action='append', default=[])
    item.add_argument('--anchor-ext', action='append', default=[])
    item.add_argument('--single', action='append', default=[])
    item.add_argument('--reload')
    item.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    if args.command == 'branch':
        paths, names = load_images(args.images, args.images_root)
        info = run_branch(args.package, args.branch, args.images, args.out, args.python,
                          offline=args.offline)
        write(Path(args.out) / 'branch_anchor_receipt_20261011.json', info)
        print(json.dumps({k: v for k, v in info.items() if k != 'command'}))
        return 0
    if args.command == 'run':
        run_c1(args.package, args.images, args.out, args.python, offline=args.offline,
               images_root=args.images_root)
        return 0
    anchors = {}
    for path in args.anchor:
        anchors['V_official'] = path
    for path in args.anchor_ext:
        anchors['V_external'] = path
    result = check(args.package, args.c1, anchors, args.single, args.reload)
    write(args.out, result)
    print(json.dumps({'pass': result['pass'], 'checks': {k: v['pass'] for k, v in result['checks'].items()}}))
    return 0 if result['pass'] else 2


if __name__ == '__main__':
    sys.exit(main())
