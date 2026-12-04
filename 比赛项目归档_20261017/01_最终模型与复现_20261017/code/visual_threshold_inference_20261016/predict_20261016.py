"""Reproduce a new fixed threshold with the unchanged offline V_official base pack.

For new images, the original byte-verified base entry computes all visual scores once.
Only the final global >= decision changes. The CPU export function is separately tested
against all 5313 cached accepted scores; this change does not repeat their GPU inference.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

THRESHOLDS = {'V_official_T040': '0.40', 'V_official_T055': '0.55', 'V_official_T070': '0.70'}
BASE_ID = '8d635cd4400ade37c3637e660cf74d1e9f29391e0413c93b2ce56c78bd8f354a'


def sha(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def pairs_unique(items):
    out = {}
    for key, value in items:
        if key in out:
            raise ValueError('Duplicate key')
        out[key] = value
    return out


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'), object_pairs_hook=pairs_unique)


def verify_pack(base):
    manifest = read(base / 'pack_manifest_20261007.json')
    logical = hashlib.sha256(json.dumps({'members': manifest['members'], 'config': manifest['config']}, sort_keys=True, ensure_ascii=True, allow_nan=False).encode()).hexdigest()
    if logical != BASE_ID or manifest['pack_sha256'] != BASE_ID or manifest['config']['candidate'] != 'V_official':
        raise ValueError('Wrong V_official pack')
    for relative, item in manifest['members'].items():
        path = base / relative
        if path.stat().st_size != item['bytes'] or sha(path) != item['sha256']:
            raise ValueError('Changed base pack member: ' + relative)
    return manifest


def export_scores(csv_path, output_path, candidate, *, score_column='visual_score', expected_names=None):
    if candidate not in THRESHOLDS:
        raise ValueError('Not a frozen candidate')
    threshold = float(THRESHOLDS[candidate])
    labels = {}
    with Path(csv_path).open(encoding='utf-8-sig', newline='') as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or 'file_name' not in reader.fieldnames or score_column not in reader.fieldnames:
            raise ValueError('Missing score columns')
        for row in reader:
            name = row['file_name']
            if not name or name in labels:
                raise ValueError('Empty or duplicate image name')
            score = float(row[score_column])
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError('Invalid score')
            labels[name] = int(score >= threshold)
    if not labels or (expected_names is not None and set(labels) != set(expected_names)):
        raise ValueError('Score membership mismatch')
    with Path(output_path).open('x', encoding='utf-8', newline='\n') as file:
        json.dump(labels, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write('\n')
    return labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base-pack', required=True, type=Path)
    parser.add_argument('--images', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--candidate', required=True, choices=list(THRESHOLDS))
    parser.add_argument('--device', default='cuda', choices=['cuda'])
    args = parser.parse_args()
    base, images, out = args.base_pack.resolve(), args.images.resolve(), args.out.resolve()
    verify_pack(base)
    if out.exists():
        raise ValueError('Keep existing outputs: ' + str(out))
    if images.is_dir():
        names = [p.name for p in sorted(images.iterdir()) if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}]
    else:
        names = [Path(p).name for p in read(images)]
    if not names or len(names) != len(set(names)):
        raise ValueError('Empty or duplicate image request')
    out.mkdir(parents=True)
    environment = os.environ.copy()
    environment['PYTHONPATH'] = str(base / 'code')
    environment['HF_HUB_OFFLINE'] = '1'
    environment['TRANSFORMERS_OFFLINE'] = '1'
    raw = out / 'original_visual_forward_20261016'
    command = [sys.executable, '-m', 'scripts.f1_candidate_delivery_20261007.predict',
               '--pack', str(base), '--images', str(images), '--out', str(raw), '--device', 'cuda', '--batch', '16']
    with (out / 'original_forward_20261016.log').open('x', encoding='utf-8') as log:
        process = subprocess.run(command, cwd=out, env=environment, stdout=log, stderr=subprocess.STDOUT)
    if process.returncode != 0:
        raise RuntimeError('Original visual inference failed; keep its site')
    run_receipt = read(raw / 'run_receipt.json')
    if run_receipt['pack_sha256'] != BASE_ID or run_receipt['n_images'] != len(names):
        raise ValueError('Original inference identity changed')
    output = out / 'submission.json'
    document = export_scores(raw / 'detailed_scores.csv', output, args.candidate, expected_names=names)
    receipt = {'candidate': args.candidate, 'threshold_decimal': THRESHOLDS[args.candidate],
               'base_pack_logical_sha256': BASE_ID, 'base_manifest_sha256': sha(base / 'pack_manifest_20261007.json'),
               'source_scores_sha256': sha(raw / 'detailed_scores.csv'), 'json_sha256': sha(output),
               'n_images': len(document), 'positive': sum(document.values()), 'offline': True,
               'decision_rule': 'visual_score >= threshold; unrounded', 'original_threshold_labels_ignored': True}
    with (out / 'run_receipt_20261016.json').open('x', encoding='utf-8') as file:
        json.dump(receipt, file, ensure_ascii=False, indent=2)
        file.write('\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
