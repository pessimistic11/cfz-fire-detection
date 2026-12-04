"""Portable final pipeline: unchanged V_official -> >=0.55 -> whole-image red veto."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

DATE = '20261017'
BASE_ID = '8d635cd4400ade37c3637e660cf74d1e9f29391e0413c93b2ce56c78bd8f354a'
SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def unique_pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError('Duplicate JSON key: ' + key)
        result[key] = value
    return result


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'), object_pairs_hook=unique_pairs,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def write(path, document):
    with Path(path).open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(document, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def paths_for(source):
    source = Path(source).resolve()
    if source.is_dir():
        paths = [p for p in sorted(source.iterdir()) if p.is_file() and p.suffix.lower() in SUFFIXES]
    else:
        items = read(source)
        if not isinstance(items, list) or any(not isinstance(p, str) for p in items):
            raise ValueError('--images must be a directory or JSON array of absolute image paths')
        paths = [Path(p).resolve() for p in items]
    names = [p.name for p in paths]
    if not paths or len({n.casefold() for n in names}) != len(names) or any(not p.is_file() for p in paths):
        raise ValueError('Empty, missing, or duplicate image request')
    return dict(sorted(zip(names, paths)))


def postprocess(score_csv, column, images, out, manifest=None):
    import cv2
    from PIL import Image, ImageOps
    from red_pixel_veto_20261017.run import red_pixels_rgb

    cv2.setNumThreads(1)
    scores = {}
    with Path(score_csv).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {'file_name', column}.issubset(reader.fieldnames):
            raise ValueError('Missing score columns')
        for row in reader:
            name, score = row['file_name'], float(row[column])
            if name in scores or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError('Duplicate or invalid score')
            scores[name] = score
    if set(scores) != set(images):
        raise ValueError('Score and image membership mismatch')
    records = None
    if manifest is not None:
        document = read(manifest)
        members = document['records']
        records = {row['file_name']: row for row in members}
        if document['count'] != len(members) or len(records) != len(members) or set(records) != set(images):
            raise ValueError('Image manifest membership mismatch')
    labels, rows = {}, []
    for name, path in images.items():
        score = scores[name]
        original = int(score >= 0.55)
        count, image_sha = None, None
        if original:
            image_sha = sha(path)
            if records is not None:
                record = records[name]
                if image_sha != record['sha256'] or path.stat().st_size != record['bytes']:
                    raise ValueError('Changed image: ' + name)
            with Image.open(path) as image:
                image.load()
                count = red_pixels_rgb(ImageOps.exif_transpose(image).convert('RGB'))
        label = int(original and count is not None and count >= 1)
        labels[name] = label
        rows.append({'file_name': name, 'visual_score': repr(score), 'threshold': '0.55',
                     'baseline_label': original, 'red_pixels': '' if count is None else count,
                     'prediction': label, 'image_sha256': image_sha or ''})
    if any(type(v) is not int or v not in (0, 1) for v in labels.values()):
        raise ValueError('Only integer 0/1 labels are allowed')
    submission = out / 'FINAL_T055_WHOLE_RED_20261017.json'
    write(submission, labels)
    if read(submission) != labels:
        raise ValueError('Serialized labels changed')
    with (out / 'detailed_predictions_20261017.csv').open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    return {'count': len(labels), 'baseline_positive': sum(r['baseline_label'] for r in rows),
            'positive': sum(labels.values()), 'negative': len(labels) - sum(labels.values()),
            'removed': sum(r['baseline_label'] - r['prediction'] for r in rows),
            'submission_sha256': sha(submission), 'scores_sha256': sha(score_csv)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--scores', type=Path, help='CPU audit of saved scores; does not run the model')
    parser.add_argument('--score-column', default='old_visual_score')
    parser.add_argument('--manifest', type=Path, help='Optional explicit image hash manifest')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root / 'code'))
    from visual_threshold_inference_20261016.predict_20261016 import verify_pack

    base = root / 'model' / 'V_official'
    verify_pack(base)
    images = paths_for(args.images)
    out = args.out.resolve()
    if root == out or root in out.parents:
        raise ValueError('Keep outputs outside the immutable delivery package')
    out.mkdir(parents=True, exist_ok=False)
    try:
        write(out / 'images_20261017.json', [str(p) for p in images.values()])
        if args.scores:
            score_csv, column, mode = args.scores.resolve(), args.score_column, 'CPU_SAVED_SCORE_REPLAY'
        else:
            env = os.environ.copy()
            env.update({'PYTHONPATH': str(base / 'code'), 'HF_HUB_OFFLINE': '1',
                        'TRANSFORMERS_OFFLINE': '1', 'PYTHONDONTWRITEBYTECODE': '1'})
            command = [sys.executable, '-B', '-m', 'scripts.f1_candidate_delivery_20261007.predict',
                       '--pack', str(base), '--images', str(out / 'images_20261017.json'),
                       '--out', str(out / 'visual_forward_20261017'), '--device', 'cuda', '--batch', '16']
            with (out / 'visual_forward_20261017.log').open('x', encoding='utf-8') as log:
                result = subprocess.run(command, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError('Frozen visual forward failed: ' + str(result.returncode))
            receipt = read(out / 'visual_forward_20261017' / 'run_receipt.json')
            if receipt['pack_sha256'] != BASE_ID or receipt['n_images'] != len(images):
                raise ValueError('Frozen visual identity mismatch')
            score_csv = out / 'visual_forward_20261017' / 'detailed_scores.csv'
            column, mode = 'visual_score', 'GPU_FROZEN_FORWARD_PLUS_CPU_COLOR'
        receipt = postprocess(score_csv, column, images, out, args.manifest)
        receipt.update({'pass': True, 'mode': mode, 'base_pack_sha256': BASE_ID,
                        'threshold': '0.55', 'color_rule': '((H<=10)|(H>=170))&(S>=80)&(V>=80); keep >=1',
                        'whole_original_exif_oriented_rgb': True, 'per_image_manual_override': False,
                        'finished_at_utc': datetime.now(timezone.utc).isoformat(),
                        'entry_sha256': sha(__file__)})
        write(out / 'run_receipt_20261017.json', receipt)
        print(json.dumps(receipt, ensure_ascii=False), flush=True)
    except BaseException as exc:
        write(out / 'failure_20261017.json', {'pass': False, 'error': str(exc), 'type': type(exc).__name__})
        raise


if __name__ == '__main__':
    main()
