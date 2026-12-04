"""predict: detailed scores, the official integer JSON and membership/run receipts.

The pack is self-contained (weights, code, thresholds, SHAs) and loads offline. The visual
recipe forwards each image's fixed 21 views in chunks of 8, so single-image and batch runs
share the same arithmetic and can never disagree on a near-threshold label.
"""
import argparse
import csv
import json
import math
import os
import time
from pathlib import Path
import numpy as np

from .common import (CONTRACT, SCOPE, InputError, guarded, now_utc, object_sha, read, sha, write)


def validate_submission(document, expected_names):
    """The official integer JSON: exactly the expected names, values int 0/1, nothing else."""
    if not isinstance(document, dict):
        raise InputError('Submission must be a JSON object')
    names = list(document)
    if len(names) != len(set(names)):
        raise InputError('Submission contains duplicate names')
    if sorted(names) != sorted(expected_names):
        missing = sorted(set(expected_names) - set(names))[:3]
        extra = sorted(set(names) - set(expected_names))[:3]
        raise InputError('Submission membership mismatch; missing=%s extra=%s' % (missing, extra))
    for name, value in document.items():
        if type(value) is not int or value not in (0, 1):
            raise InputError('Submission values must be integers 0/1: ' + name + '=' + repr(value))
    return True


def load_pack(pack_dir):
    pack_dir = Path(pack_dir)
    manifest = read(pack_dir / 'pack_manifest_20261007.json')
    if manifest.get('scope') != SCOPE + '_pack' or manifest.get('schema_version') != 1:
        raise InputError('Pack scope/schema')
    for relative, info in manifest['members'].items():
        path = pack_dir / relative
        if not path.is_file() or path.stat().st_size != info['bytes'] or sha(path) != info['sha256']:
            raise InputError('Pack member mismatch: ' + relative)
    if object_sha({'members': manifest['members'], 'config': manifest['config']}) != manifest.get('pack_sha256'):
        raise InputError('Pack SHA mismatch')
    return manifest


def load_visual(pack_dir, device='cuda'):
    import torch
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    from scripts.local_visual_adaptation_rev2_20261007.model import HybridClassifier
    pack_dir = Path(pack_dir)
    model = HybridClassifier(str(pack_dir / 'vision_weights'), 'adapted', None)
    model.load_state_dict(torch.load(pack_dir / 'models/FINAL_VISUAL/last.pt', weights_only=True,
                                     map_location='cpu'), strict=True)
    model.eval()
    model.to(device)
    return model


def score_visual(model, image, record_views):
    """Max-view sigmoid from the frozen 21 views; identical arithmetic for any batch size."""
    import torch
    from scripts.local_visual_adaptation_20261006.data import preprocess
    from scripts.local_visual_adaptation_rev2_20261007.model import autocast
    logits = []
    with torch.no_grad(), autocast():
        for start in range(0, CONTRACT['views'], 8):
            x = torch.from_numpy(np.stack([preprocess(image, box) for box in record_views[start:start + 8]])).cuda()
            logits.extend(model(x).float().cpu().tolist())
    if len(logits) != CONTRACT['views'] or not all(math.isfinite(value) for value in logits):
        raise InputError('View logits contract')
    best = max(range(CONTRACT['views']), key=lambda index: logits[index])
    logit = logits[best]
    score = 1 / (1 + math.exp(-logit)) if logit >= 0 else math.exp(logit) / (1 + math.exp(logit))
    return {'score': score, 'max_index': best, 'view_logits': logits}


def load_image(path):
    from scripts.local_visual_adaptation_20261006.data import load_image as _load
    return _load(path)


def views_for(image):
    from scripts.local_visual_adaptation_20261006.data import views
    return views(*image.size)


def run(pack_dir, images, out, *, device='cuda', batch=None):
    from . import detector
    pack_dir = Path(guarded(pack_dir))
    manifest = load_pack(pack_dir)
    config = manifest['config']
    names = [Path(image).name for image in images]
    if len(names) != len(set(names)):
        raise InputError('Duplicate image names in the prediction request')
    if not images:
        raise InputError('Empty prediction request')
    out = Path(guarded(out))
    if out.exists():
        raise InputError('Preserve the existing prediction attempt: ' + str(out))
    out.mkdir(parents=True)
    started = time.perf_counter()
    model = load_visual(pack_dir, device=device)
    visual = {}
    for path in images:
        image = load_image(path)
        visual[Path(path).name] = score_visual(model, image, views_for(image))
    del model
    yn = {name: [] for name in names}
    if 'FINAL_YN_seeds' in config:
        for seed in config['FINAL_YN_seeds']:
            scores, _ = detector.score_images(out / f'yn_seed{seed}',
                                              pack_dir / f'models/FINAL_YN_seed{seed}/last.pt',
                                              images, device=0 if device == 'cuda' else device)
            for name in names:
                yn[name].append(scores[name])
    threshold = float(config['threshold'])
    rows, document = [], {}
    for name in names:
        yn_mean = sum(yn[name]) / len(yn[name]) if yn[name] else None
        candidate = (yn_mean + visual[name]['score']) / 2 if yn_mean is not None else visual[name]['score']
        prediction = int(candidate >= threshold)
        document[name] = prediction
        rows.append({'file_name': name, 'visual_score': repr(visual[name]['score']),
                     'yn_score': repr(yn_mean) if yn_mean is not None else '',
                     'candidate_score': repr(candidate), 'threshold': repr(threshold),
                     'prediction': prediction})
    validate_submission(document, names)
    with (out / 'detailed_scores.csv').open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['file_name', 'visual_score', 'yn_score',
                                                    'candidate_score', 'threshold', 'prediction'],
                                lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    write(out / 'submission.json', document)
    write(out / 'members_receipt.json', {'schema_version': 1, 'n_images': len(names),
                                         'names_sha256': object_sha(sorted(names)),
                                         'names': sorted(names)})
    write(out / 'run_receipt.json', {'schema_version': 1, 'scope': SCOPE + '_predict', 'pass': True,
                                     'candidate': config['candidate'], 'threshold': repr(threshold),
                                     'pack_sha256': manifest['pack_sha256'],
                                     'pack_manifest_sha256': sha(pack_dir / 'pack_manifest_20261007.json'),
                                     'n_images': len(names), 'batch': batch, 'device': str(device),
                                     'seconds': time.perf_counter() - started,
                                     'positive_predictions': sum(document.values()),
                                     'offline': True, 'finished_at_utc': now_utc()})
    print(json.dumps({'PREDICTED': len(names), 'positive': sum(document.values()),
                      'candidate': config['candidate']}, ensure_ascii=False))
    return document


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pack', required=True)
    parser.add_argument('--images', required=True, help='Directory or JSON list of image paths')
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch', type=int)
    args = parser.parse_args()
    source = Path(args.images)
    if source.is_dir():
        images = sorted(path for path in source.iterdir()
                        if path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'})
    else:
        images = [Path(item) for item in read(source)]
    run(args.pack, images, args.out, device=args.device, batch=args.batch)


if __name__ == '__main__':
    main()
