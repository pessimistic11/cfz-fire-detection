"""Synthetic stand-in for the frozen C1 entry with the FULL branch artifact set.

Same CLI shape as `scripts.c1_combined_delivery_20261011.run_c1 run` and the same C1
outputs as the mainline fake entry, plus the branch integer JSONs and receipt fields the
REAL frozen branches write (V_official: submission.json + threshold/positive_predictions;
V_external: submission_20261009.json + submission_sha256/labels/threshold). Used ONLY by
the portfolio CPU battery: it never loads a model, never touches the GPU, refuses to run
without FAKE_C1_ENABLE=1 and can never be mistaken for the real entry.

Portfolio fault-injection knobs (battery only, defaults = clean):
    FAKE_PORTFOLIO_V_OFFICIAL_THRESHOLD_REPR / FAKE_PORTFOLIO_V_EXTERNAL_THRESHOLD_REPR
        drift the branch CSV threshold column (mainline does not check it; the portfolio
        derive must)
    FAKE_PORTFOLIO_V_OFFICIAL_LABEL_FLIP=1     flip one V_official CSV prediction
    FAKE_PORTFOLIO_V_OFFICIAL_COUNT_DELTA=N    drift the V_official receipt n_images
    FAKE_PORTFOLIO_V_EXTERNAL_LABELS_DELTA=N   drift the V_external receipt positive count
    FAKE_PORTFOLIO_V_EXTERNAL_SUBMISSION_SHA=zero   break the V_external SHA anchor
    FAKE_PORTFOLIO_V_OFFICIAL_JSON=skip / FAKE_PORTFOLIO_V_EXTERNAL_JSON=skip
        omit the branch integer JSON
"""
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

V_OFFICIAL_THRESHOLD_REPR = '0.014730332884937525'
V_EXTERNAL_THRESHOLD_REPR = '0.009277916047722101'


def env(name, default=None, required=False):
    value = os.environ.get(name, default)
    if required and value is None:
        raise SystemExit('fake_portfolio_entry: %s is required' % name)
    return value


def score_of(prefix, path):
    digest = hashlib.sha256(prefix.encode() + Path(path).read_bytes()).hexdigest()
    return (int(digest[:12], 16) % 1000003) / 1000003.0


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + '\n',
                          encoding='utf-8', newline='')


def main(argv):
    if env('FAKE_C1_ENABLE') != '1':
        print('fake_portfolio_entry refuses to run without FAKE_C1_ENABLE=1', file=sys.stderr)
        return 9
    mode = env('FAKE_C1_MODE', 'ok')
    logical_sha = env('FAKE_C1_LOGICAL_SHA', required=True)
    manifest_sha = env('FAKE_C1_MANIFEST_SHA', required=True)
    threshold_repr = env('FAKE_C1_THRESHOLD_REPR', '0.013605316169559956')
    v_off_repr = env('FAKE_PORTFOLIO_V_OFFICIAL_THRESHOLD_REPR', V_OFFICIAL_THRESHOLD_REPR)
    v_ext_repr = env('FAKE_PORTFOLIO_V_EXTERNAL_THRESHOLD_REPR', V_EXTERNAL_THRESHOLD_REPR)
    branch_shas = {'V_official': env('FAKE_C1_V_OFFICIAL_SHA', required=True),
                   'V_external': env('FAKE_C1_V_EXTERNAL_SHA', required=True)}
    if mode == 'wrongpack':
        branch_shas['V_external'] = '0' * 64
    if argv[:1] != ['run']:
        print('fake_portfolio_entry only supports: run --package P --images L --out O',
              file=sys.stderr)
        return 2
    args = argv[1:]
    values = {}
    while args:
        key = args.pop(0)
        if key not in ('--package', '--images', '--out') or not args:
            print('fake_portfolio_entry: unexpected argument %r' % key, file=sys.stderr)
            return 2
        values[key[2:]] = args.pop(0)
    out = Path(values['out'])
    counter = os.environ.get('FAKE_C1_COUNTER')
    if counter:
        with open(counter, 'a', encoding='utf-8', newline='') as handle:
            handle.write(str(out) + '\n')
    time.sleep(float(env('FAKE_C1_SLEEP', '0')))
    if mode == 'crash_before_out':
        print('fake_portfolio_entry: simulated crash before writing outputs', file=sys.stderr)
        return 3
    if out.exists():
        print('fake_portfolio_entry: preserve existing attempt', file=sys.stderr)
        return 2
    paths = json.loads(Path(values['images']).read_text(encoding='utf-8-sig'))
    names = [Path(item).name for item in paths]
    if len(set(names)) != len(names):
        print('fake_portfolio_entry: duplicate names', file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    threshold = float(threshold_repr)
    t_off, t_ext = float(v_off_repr), float(v_ext_repr)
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
        print('fake_portfolio_entry: partial outputs only (mode=partial)')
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
            labels = {name: int(scores[name] >= t_off) for name in names}
            with (branch_dir / 'detailed_scores.csv').open('x', encoding='utf-8',
                                                           newline='') as handle:
                writer = csv.DictWriter(handle, lineterminator='\n',
                                        fieldnames=['file_name', 'visual_score', 'yn_score',
                                                    'candidate_score', 'threshold', 'prediction'])
                writer.writeheader()
                for index, name in enumerate(names):
                    prediction = labels[name]
                    if env('FAKE_PORTFOLIO_V_OFFICIAL_LABEL_FLIP') == '1' and index == 0:
                        prediction = 1 - prediction
                    writer.writerow({'file_name': name, 'visual_score': repr(scores[name]),
                                     'yn_score': '', 'candidate_score': repr(scores[name]),
                                     'threshold': v_off_repr, 'prediction': prediction})
            if env('FAKE_PORTFOLIO_V_OFFICIAL_JSON') != 'skip':
                write_json(branch_dir / 'submission.json',
                           {name: labels[name] for name in names})
            write_json(branch_dir / 'members_receipt.json',
                       {'n_images': len(names), 'names': names,
                        'names_sha256': hashlib.sha256(
                            json.dumps(names, ensure_ascii=True).encode()).hexdigest()})
            receipt = {'schema_version': 1, 'scope': 'f1_candidate_delivery_20261007_predict',
                       'pass': True, 'candidate': 'V_official', 'threshold': v_off_repr,
                       'pack_sha256': branch_shas[branch],
                       'n_images': len(names) + int(env('FAKE_PORTFOLIO_V_OFFICIAL_COUNT_DELTA',
                                                        '0')),
                       'positive_predictions': sum(labels.values()), 'offline': True,
                       'fake': True}
            write_json(branch_dir / 'run_receipt.json', receipt)
            receipt_name = 'run_receipt.json'
        else:
            labels = {name: int(scores[name] >= t_ext) for name in names}
            with (branch_dir / 'predictions_20261009.csv').open('x', encoding='utf-8',
                                                                newline='') as handle:
                writer = csv.DictWriter(handle, lineterminator='\n',
                                        fieldnames=['file_name', 'visual_score', 'yn_3seed_mean',
                                                    'candidate', 'score', 'threshold', 'label'])
                writer.writeheader()
                for name in names:
                    writer.writerow({'file_name': name, 'visual_score': repr(scores[name]),
                                     'yn_3seed_mean': '', 'candidate': 'V_external',
                                     'score': repr(scores[name]), 'threshold': v_ext_repr,
                                     'label': labels[name]})
            json_name = branch_dir / 'submission_20261009.json'
            if env('FAKE_PORTFOLIO_V_EXTERNAL_JSON') != 'skip':
                write_json(json_name, {name: labels[name] for name in names})
            submission_sha = (hashlib.sha256(json_name.read_bytes()).hexdigest()
                              if json_name.is_file() else None)
            if env('FAKE_PORTFOLIO_V_EXTERNAL_SUBMISSION_SHA') == 'zero':
                submission_sha = '0' * 64
            lock = {'python': '3.11.0', 'torch': '2.11.0+cu128', 'transformers': '4.57.6',
                    'cuda': '12.8', 'bf16_supported': True, 'matmul_tf32': False,
                    'cudnn_tf32': False, 'attention': 'eager', 'eval_mode': True}
            if mode == 'tf32_bad':
                lock['cudnn_tf32'] = True
            if mode == 'lock_missing':
                lock = None
            receipt = {'schema_version': 1,
                       'scope': 'external_visual_adaptation_v2_20261009_predict',
                       'pass': True, 'candidate': 'V_external',
                       'pack_sha256': branch_shas[branch], 'images': len(names),
                       'labels': sum(labels.values()) + int(env('FAKE_PORTFOLIO_V_EXTERNAL_'
                                                               'LABELS_DELTA', '0')),
                       'threshold': t_ext, 'yn_three_seed_mean': False,
                       'submission_sha256': submission_sha, 'fake': True}
            if lock is not None:
                receipt['runtime_lock'] = lock
            write_json(branch_dir / 'predict_receipt_20261009.json', receipt)
            receipt_name = 'predict_receipt_20261009.json'
        branches[branch] = {'branch': branch, 'pack_sha256': branch_shas[branch],
                            'manifest_sha256': manifest_sha,
                            'receipt_sha256': hashlib.sha256(
                                (branch_dir / receipt_name).read_bytes()).hexdigest(),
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
    print(json.dumps({'fake_portfolio_entry': 'done', 'mode': mode, 'images': len(names)}))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
