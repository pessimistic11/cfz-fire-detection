"""Synthetic stand-in for the frozen C1 entry, used ONLY by the CPU recovery battery.

It has the same CLI shape as `scripts.c1_combined_delivery_20261011.run_c1 run` and writes
the same set of artifacts, but it never loads a model: scores are deterministic hashes of
the synthetic image bytes. Identity values and failure modes come from FAKE_C1_* env vars
so the battery can exercise every rejection path of the dispatcher without GPU or the
official images. It refuses to run when FAKE_C1_ENABLE is unset, so it can never be
mistaken for (or accidentally used as) the real entry.
"""
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def env(name, default=None, required=False):
    value = os.environ.get(name, default)
    if required and value is None:
        raise SystemExit('fake_c1_entry: %s is required' % name)
    return value


def score_of(prefix, path):
    digest = hashlib.sha256(prefix.encode() + Path(path).read_bytes()).hexdigest()
    return (int(digest[:12], 16) % 1000003) / 1000003.0


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + '\n',
                          encoding='utf-8', newline='')


def main(argv):
    if env('FAKE_C1_ENABLE') != '1':
        print('fake_c1_entry refuses to run without FAKE_C1_ENABLE=1', file=sys.stderr)
        return 9
    mode = env('FAKE_C1_MODE', 'ok')
    logical_sha = env('FAKE_C1_LOGICAL_SHA', required=True)
    manifest_sha = env('FAKE_C1_MANIFEST_SHA', required=True)
    threshold_repr = env('FAKE_C1_THRESHOLD_REPR', '0.013605316169559956')
    branch_shas = {'V_official': env('FAKE_C1_V_OFFICIAL_SHA', required=True),
                   'V_external': env('FAKE_C1_V_EXTERNAL_SHA', required=True)}
    if mode == 'wrongpack':
        branch_shas['V_external'] = '0' * 64
    if argv[:1] != ['run']:
        print('fake_c1_entry only supports: run --package P --images L --out O', file=sys.stderr)
        return 2
    args = argv[1:]
    values = {}
    while args:
        key = args.pop(0)
        if key not in ('--package', '--images', '--out') or not args:
            print('fake_c1_entry: unexpected argument %r' % key, file=sys.stderr)
            return 2
        values[key[2:]] = args.pop(0)
    out = Path(values['out'])
    counter = os.environ.get('FAKE_C1_COUNTER')
    if counter:
        with open(counter, 'a', encoding='utf-8', newline='') as handle:
            handle.write(str(out) + '\n')
    time.sleep(float(env('FAKE_C1_SLEEP', '0')))
    if mode == 'crash_before_out':
        print('fake_c1_entry: simulated crash before writing outputs', file=sys.stderr)
        return 3
    if out.exists():
        print('fake_c1_entry: preserve existing attempt', file=sys.stderr)
        return 2
    paths = json.loads(Path(values['images']).read_text(encoding='utf-8-sig'))
    names = [Path(item).name for item in paths]
    if len(set(names)) != len(names):
        print('fake_c1_entry: duplicate names', file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    threshold = float(threshold_repr)
    old_scores = {name: score_of('old|', path) for name, path in zip(names, paths)}
    ext_scores = {name: score_of('ext|', path) for name, path in zip(names, paths)}
    if mode in ('boundary', 'boundary_bad') and len(names) >= 2:
        import math
        old_scores[names[0]] = threshold
        ext_scores[names[0]] = threshold  # fused == threshold exactly -> label must be 1
        below = math.nextafter(threshold, 0.0)
        old_scores[names[1]] = below
        ext_scores[names[1]] = below  # fused just below -> label must be 0
    rows = []
    document = {}
    for name in names:
        old, ext = old_scores[name], ext_scores[name]
        fused = (old + ext) / 2.0
        label = int(fused >= threshold)
        if mode == 'nan' and name == names[0]:
            fused = float('nan')
        if mode == 'range' and name == names[0]:
            ext = 1.5
            fused = (old + ext) / 2.0
        if mode == 'badlabel' and name == names[0]:
            label = 1 - label
        if mode == 'wrongthreshold':
            threshold_repr = '0.02'
        document[name] = label
        rows.append({'file_name': name, 'old_visual_score': repr(old),
                     'ext_visual_score': repr(ext), 'c1_score': repr(fused),
                     'threshold': threshold_repr, 'label': label})
    if mode == 'partial':
        write_json(out / 'submission_20261011.json', document)
        print('fake_c1_entry: partial outputs only (mode=partial)')
        return 0
    if mode == 'extra':
        rows.append({'file_name': 'zzz_extra_unknown.jpg', 'old_visual_score': '0.5',
                     'ext_visual_score': '0.5', 'c1_score': '0.5',
                     'threshold': threshold_repr, 'label': 0})
        document['zzz_extra_unknown.jpg'] = 0
    if mode == 'nomember':
        victim = rows.pop(1)
        document.pop(victim['file_name'])
        names = [row['file_name'] for row in rows]
    if mode == 'dupmember':
        rows.append(dict(rows[0]))
    if mode == 'boundary_bad':
        rows[0]['label'] = 1 - rows[0]['label']
        document[rows[0]['file_name']] = rows[0]['label']
    submission_text = json.dumps(document, ensure_ascii=False, indent=1, sort_keys=True) + '\n'
    if mode == 'dupkey':
        submission_text = '{\n "a.jpg": 0,\n "a.jpg": 1\n}\n'
    if mode == 'bool_label':
        submission_text = json.dumps({name: bool(value) for name, value in document.items()},
                                     indent=1, sort_keys=True) + '\n'
    if mode == 'float_label':
        submission_text = json.dumps({name: float(value) for name, value in document.items()},
                                     indent=1, sort_keys=True) + '\n'
    (out / 'submission_20261011.json').write_text(submission_text, encoding='utf-8', newline='')
    with (out / 'predictions_20261011.csv').open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, lineterminator='\n',
                                fieldnames=['file_name', 'old_visual_score', 'ext_visual_score',
                                            'c1_score', 'threshold', 'label'])
        writer.writeheader()
        writer.writerows(rows)
    branches = {}
    for branch, scores in (('V_official', old_scores), ('V_external', ext_scores)):
        branch_dir = out / ('branch_' + branch)
        branch_dir.mkdir()
        log_name = 'branch_%s_branch_run.log' % branch
        (out / log_name).write_text('fake branch %s log\n' % branch, encoding='utf-8', newline='')
        if branch == 'V_official':
            with (branch_dir / 'detailed_scores.csv').open('x', encoding='utf-8', newline='') as handle:
                writer = csv.DictWriter(handle, lineterminator='\n',
                                        fieldnames=['file_name', 'visual_score', 'yn_score',
                                                    'candidate_score', 'threshold', 'prediction'])
                writer.writeheader()
                for name in names:
                    writer.writerow({'file_name': name, 'visual_score': repr(scores[name]),
                                     'yn_score': '', 'candidate_score': repr(scores[name]),
                                     'threshold': threshold_repr,
                                     'prediction': int(scores[name] >= threshold)})
            write_json(branch_dir / 'run_receipt.json',
                       {'pass': True, 'candidate': 'V_official', 'pack_sha256': branch_shas[branch],
                        'n_images': len(names)})
        else:
            with (branch_dir / 'predictions_20261009.csv').open('x', encoding='utf-8',
                                                                newline='') as handle:
                writer = csv.DictWriter(handle, lineterminator='\n',
                                        fieldnames=['file_name', 'visual_score', 'yn_3seed_mean',
                                                    'candidate', 'score', 'threshold', 'label'])
                writer.writeheader()
                for name in names:
                    writer.writerow({'file_name': name, 'visual_score': repr(scores[name]),
                                     'yn_3seed_mean': '', 'candidate': 'V_external',
                                     'score': repr(scores[name]), 'threshold': threshold_repr,
                                     'label': int(scores[name] >= threshold)})
            lock = {'python': '3.11.0', 'torch': '2.11.0+cu128', 'transformers': '4.57.6',
                    'cuda': '12.8', 'bf16_supported': True, 'matmul_tf32': False,
                    'cudnn_tf32': False, 'attention': 'eager', 'eval_mode': True}
            if mode == 'tf32_bad':
                lock['cudnn_tf32'] = True
            if mode == 'lock_missing':
                lock = None
            receipt = {'pass': True, 'candidate': 'V_external', 'pack_sha256': branch_shas[branch],
                       'images': len(names)}
            if lock is not None:
                receipt['runtime_lock'] = lock
            write_json(branch_dir / 'predict_receipt_20261009.json', receipt)
        branches[branch] = {'branch': branch, 'pack_sha256': branch_shas[branch],
                            'manifest_sha256': manifest_sha,
                            'receipt_sha256': hashlib.sha256(
                                (branch_dir / ('run_receipt.json' if branch == 'V_official'
                                               else 'predict_receipt_20261009.json')).read_bytes()
                            ).hexdigest(),
                            'log': str(out / log_name),
                            'log_sha256': hashlib.sha256((out / log_name).read_bytes()).hexdigest(),
                            'seconds': 1.0, 'peak_vram_mib': None}
    receipt = {'schema_version': 1, 'scope': 'c1_combined_delivery_20261011_predict', 'pass': True,
               'candidate': 'C1', 'formula': 'c1_score = (float(p_old) + float(p_ext)) / 2.0',
               'threshold': threshold_repr, 'images': len(names),
               'labels': sum(document.values()),
               'combined_pack_sha256': logical_sha, 'combined_manifest_sha256': manifest_sha,
               'branches': branches,
               'timings': {'branches_seconds': {'V_official': 1.0, 'V_external': 1.0},
                           'fusion_seconds': 0.1, 'total_seconds': 2.1},
               'peak_vram_mib': {'V_official': None, 'V_external': None},
               'fusion_exactness_max_abs_error': 0.0,
               'submission_sha256': hashlib.sha256(
                   (out / 'submission_20261011.json').read_bytes()).hexdigest(),
               'predictions_sha256': hashlib.sha256(
                   (out / 'predictions_20261011.csv').read_bytes()).hexdigest(),
               'python': '3.11.0', 'executable': sys.executable, 'offline': True,
               'notes': {'fake': True}}
    write_json(out / 'run_receipt_20261011.json', receipt)
    print(json.dumps({'fake_c1_entry': 'done', 'mode': mode, 'images': len(names)}))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
