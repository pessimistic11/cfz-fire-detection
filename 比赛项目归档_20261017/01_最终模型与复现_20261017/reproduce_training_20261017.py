"""Reviewer-owned training reproduction; reconstruct cache, then original production updates.

No internal approval documents, original cache body, absolute developer paths, or final
trained weights are needed for initialization. This is not a new competition candidate.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'model/V_official/code'))
os.environ.update({'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'PYTHONDONTWRITEBYTECODE': '1'})


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def digest_object(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def new_output(path):
    path = Path(path).resolve()
    if path == ROOT or ROOT in path.parents:
        raise ValueError('Keep all new reproduction outputs outside the immutable package')
    path.mkdir(parents=True, exist_ok=False)
    return path


def records_from_originals():
    from scripts.local_visual_adaptation_20261006.data import load_image, roi, views
    dataset = ROOT / 'data/official1100'
    labels = read(dataset / 'train_image.json')
    coco = read(dataset / 'train_coco.json')
    with (dataset / 'official1100_grouped_folds.csv').open(encoding='utf-8', newline='') as handle:
        split = list(csv.DictReader(handle))
    if len(labels) != 1100 or sum(labels.values()) != 864 or len(coco['annotations']) != 1445:
        raise ValueError('Official dataset cardinality changed')
    images = {row['file_name']: row for row in coco['images']}
    annotations = {row['id']: [] for row in coco['images']}
    for row in coco['annotations']:
        if row['category_id'] != 0 or row.get('iscrowd', 0):
            raise ValueError('Official category/crowd changed')
        annotations[row['image_id']].append(row)
    records = []
    for row in split:
        name = row['file_name']
        if Path(name).name != name or '/' in name or '\\' in name:
            raise ValueError('Unsafe image name')
        path = dataset / 'images' / name
        if sha(path) != row['sha256']:
            raise ValueError('Changed image: ' + name)
        width, height = load_image(path).size
        meta = images[name]
        if (width, height) != (meta['width'], meta['height']):
            raise ValueError('Orientation/dimension changed')
        boxes = sorted(annotations[meta['id']], key=lambda item: item['id'])
        if bool(boxes) != bool(labels[name]) or int(row['label']) != labels[name]:
            raise ValueError('Official image/box label mapping changed')
        rois = []
        for item in boxes:
            x, y, w, h = item['bbox']
            xx, yy, right, bottom = max(0, x), max(0, y), min(width, x + w), min(height, y + h)
            if w <= 0 or h <= 0 or right <= xx or bottom <= yy:
                raise ValueError('Empty official box')
            clipped = [xx, yy, right - xx, bottom - yy]
            rois.append({'annotation_id': item['id'], 'official_bbox': item['bbox'],
                         'intersection_bbox': clipped, 'crop': list(roi(clipped, width, height))})
        records.append({'file_name': name, 'label': labels[name], 'fold': int(row['fold']),
                        'source_family': row['source_family'], 'width': width, 'height': height,
                        'sha256': row['sha256'], 'views': [list(box) for box in views(width, height)], 'rois': rois})
    reference = read(ROOT / 'logs/training/data_manifest.json')['records']
    if records != reference:
        raise ValueError('Reconstructed records differ from historical production records')
    return records


def first_update_records(records, updates):
    order = list(range(len(records)))
    random.Random(20261007).shuffle(order)
    return [records[index] for index in order[:updates * 8]]


def runtime():
    import torch
    from scripts.f1_candidate_delivery_20261007.common import environment
    from scripts.local_visual_adaptation_20261006.model import set_seed
    set_seed(20261006)
    result = environment('execution')
    if result['matmul_tf32'] or result['cudnn_tf32']:
        raise ValueError('Training requires both TF32 settings off')
    return result


def cache_records(cache, records, *, require_complete):
    import numpy as np
    manifest = read(cache / 'manifest_20261017.json')
    weights = ROOT / 'model/V_official/vision_weights'
    if manifest['weights_sha256'] != sha(weights / 'model.safetensors') or manifest['records_sha256'] != digest_object(records):
        raise ValueError('Cache initialization/data changed')
    if require_complete and manifest['complete_official1100'] is not True:
        raise ValueError('Engineering subset cache is not valid for complete training')
    items = {item['file_name']: item for item in manifest['items']}
    expected = {row['file_name']: row for row in records}
    if len(items) != len(manifest['items']) or not set(items) <= set(expected):
        raise ValueError('Cache membership mismatch')
    if require_complete and set(items) != set(expected):
        raise ValueError('Incomplete cache')
    for name, item in items.items():
        record = expected[name]
        if item['image_sha256'] != record['sha256'] or item['roi_ids'] != [r['annotation_id'] for r in record['rois']]:
            raise ValueError('Cache image/ROI dependency mismatch')
        info = item['files']['prefix']
        if info['path'] != name + '.prefix.npy':
            raise ValueError('Unsafe cache member')
        path = cache / info['path']
        if sha(path) != info['sha256'] or path.stat().st_size != info['bytes']:
            raise ValueError('Damaged prefix cache')
        value = np.load(path, mmap_mode='r', allow_pickle=False)
        if value.shape != (21, 576, 768) or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError('Invalid cache tensor')
    from scripts.f1_candidate_delivery_20261007.cache_reuse import ReusedCache
    return ReusedCache(cache, items, manifest)


def extract(out, records, engineering_updates):
    import numpy as np
    import torch
    from scripts.local_visual_adaptation_20261006.data import load_image, preprocess
    from scripts.local_visual_adaptation_rev2_20261007.model import HybridClassifier, autocast
    lock = runtime()
    selected = first_update_records(records, engineering_updates) if engineering_updates else records
    needed = len(selected) * 21 * 576 * 768 * 4 + 2 * 1024**3
    if shutil.disk_usage(out).free < needed:
        raise ValueError('Insufficient output disk space; full prefix cache needs about 41GB plus workspace')
    model = HybridClassifier(str(ROOT / 'model/V_official/vision_weights'), 'frozen', None).cuda()
    prefix_id, items = model.prefix_identity(), []
    for number, record in enumerate(selected, 1):
        image = load_image(ROOT / 'data/official1100/images' / record['file_name'])
        chunks = []
        with torch.no_grad(), autocast():
            for begin in range(0, 21, 8):
                pixels = torch.from_numpy(np.stack([preprocess(image, box) for box in record['views'][begin:begin + 8]])).cuda()
                chunks.append(model.prefix(pixels).cpu())
        value = torch.cat(chunks).numpy()
        if value.shape != (21, 576, 768) or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError('Prefix extraction contract')
        path = out / (record['file_name'] + '.prefix.npy')
        np.save(path, value, allow_pickle=False)
        items.append({'file_name': record['file_name'], 'image_sha256': record['sha256'],
                      'roi_ids': [r['annotation_id'] for r in record['rois']], 'files': {'prefix': {
                          'path': path.name, 'bytes': path.stat().st_size, 'sha256': sha(path),
                          'shape': [21, 576, 768], 'dtype': 'float32'}}})
        print('prefix', number, '/', len(selected), flush=True)
    if model.prefix_identity() != prefix_id:
        raise ValueError('Prefix changed during extraction')
    weights = ROOT / 'model/V_official/vision_weights'
    manifest = {'scope': 'reviewer_rebuilt_prefix_20261017', 'records_sha256': digest_object(records),
                'weights_sha256': sha(weights / 'model.safetensors'), 'prefix_parameter_sha256': prefix_id,
                'complete_official1100': not bool(engineering_updates), 'items': items, 'runtime': lock,
                'engineering_updates': engineering_updates, 'gradient_path': 'original_RGB_batch1',
                'source_sha256': sha(__file__)}
    write(out / 'manifest_20261017.json', manifest)
    print(json.dumps({'pass': True, 'cached': len(items), 'complete_official1100': manifest['complete_official1100']}), flush=True)


def train(out, records, cache, engineering_updates):
    import torch
    from scripts.f1_candidate_delivery_20261007.common import CONTRACT, schedule_factor, updates
    from scripts.f1_candidate_delivery_20261007.visual import update, rgb_logits, validate_step_rows
    from scripts.local_visual_adaptation_20261006.model import set_seed
    from scripts.local_visual_adaptation_rev2_20261007.model import HybridClassifier
    from scripts.local_visual_adaptation_rev2_20261007.common import runtime_lock, validate_runtime_lock
    lock = runtime()
    reader = cache_records(cache, records, require_complete=not bool(engineering_updates))
    set_seed(CONTRACT['seed'])
    model = HybridClassifier(str(ROOT / 'model/V_official/vision_weights'), 'adapted', None).cuda()
    validate_runtime_lock(runtime_lock(model), 'adapted')
    prefix_id = model.prefix_identity()
    if reader.manifest['prefix_parameter_sha256'] != prefix_id:
        raise ValueError('Prefix model identity changed')
    initial_head_sha = hashlib.sha256(model.head.weight.detach().cpu().numpy().tobytes() + model.head.bias.detach().cpu().numpy().tobytes()).hexdigest()
    opt = torch.optim.AdamW(model.groups(), weight_decay=.01, betas=(.9, .999), eps=1e-8)
    total = updates(len(records))
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: schedule_factor(step, total))
    members = {row['file_name'] for row in records}
    # The original update function's checked_image expects project/train/images.
    # Adapt only that path resolver; keep the original group_loss/update functions unchanged.
    import scripts.f1_candidate_delivery_20261007.visual as original_visual
    from scripts.local_visual_adaptation_20261006.data import load_image
    def delivered_image(_project, record):
        path = ROOT / 'data/official1100/images' / record['file_name']
        if sha(path) != record['sha256']:
            raise ValueError('Training image changed')
        return load_image(path)
    original_visual.checked_image = delivered_image
    rows, step, started = [], 0, time.perf_counter()
    with (out / 'optimizer_steps.csv').open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['epoch', 'step', 'images', 'positives', 'head_lr', 'backbone_lr', 'loss', 'grad_norm', 'seconds'], lineterminator='\n')
        writer.writeheader()
        for epoch in range(1, 21):
            order = list(range(len(records)))
            random.Random(CONTRACT['seed'] + epoch).shuffle(order)
            for begin in range(0, len(order), 8):
                group = [records[index] for index in order[begin:begin + 8]]
                if any(r['file_name'] not in reader.items for r in group):
                    raise ValueError('Required member missing from cache')
                lrs = [g['lr'] for g in opt.param_groups]
                loss, norm = update(model, opt, reader, group, epoch, ROOT, members)
                scheduler.step()
                step += 1
                row = {'epoch': epoch, 'step': step, 'images': len(group), 'positives': sum(r['label'] for r in group),
                       'head_lr': lrs[0], 'backbone_lr': lrs[1], 'loss': loss, 'grad_norm': norm,
                       'seconds': time.perf_counter() - started}
                rows.append(row)
                writer.writerow(row)
                handle.flush()
                if engineering_updates and step >= engineering_updates:
                    break
            print('epoch', epoch, 'updates', step, flush=True)
            if engineering_updates:
                break
    if not engineering_updates:
        validate_step_rows(rows, 1100)
        if step != 2760 or sum(row['images'] for row in rows) != 22000:
            raise ValueError('Incomplete full training')
    if model.prefix_identity() != prefix_id:
        raise ValueError('Frozen prefix changed')
    checkpoint = out / ('engineering_last.pt' if engineering_updates else 'last.pt')
    torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, checkpoint)
    sample = first_update_records(records, 1)[:2]
    before = [rgb_logits(model, delivered_image(ROOT, row), row)[1].tolist() for row in sample]
    del opt, scheduler, model
    torch.cuda.empty_cache()
    set_seed(CONTRACT['seed'])
    reloaded = HybridClassifier(str(ROOT / 'model/V_official/vision_weights'), 'adapted', None).cuda()
    reloaded.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'), strict=True)
    after = [rgb_logits(reloaded, delivered_image(ROOT, row), row)[1].tolist() for row in sample]
    if before != after:
        raise ValueError('Checkpoint reload scoring differs')
    receipt = {'pass': True, 'scope': 'reviewer_training_reproduction_20261017',
               'mode': 'ENGINEERING_ONLY' if engineering_updates else 'FULL_OFFICIAL1100_20EPOCH_REPRODUCTION',
               'optimizer_steps': step, 'image_passes': sum(row['images'] for row in rows),
               'planned_epochs': 20, 'planned_updates': 2760, 'initial_head_sha256': initial_head_sha,
               'initialization': 'original_pretrained_vision_plus_seed20261006_fresh_head',
               'final_delivered_trained_weights_used_for_initialization': False,
               'records_sha256': digest_object(records), 'source_sha256': sha(__file__),
               'cache_manifest_sha256': sha(cache / 'manifest_20261017.json'),
               'checkpoint': checkpoint.name, 'checkpoint_sha256': sha(checkpoint),
               'prefix_parameter_sha256': prefix_id, 'frozen_prefix_unchanged': True,
               'same_process_fresh_reload_scores_exact': True, 'runtime': lock,
               'seconds': time.perf_counter() - started,
               'cross_hardware_checkpoint_hash_equivalence_promised': False}
    write(out / 'training_reproduction_receipt_20261017.json', receipt)
    print(json.dumps(receipt), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['preflight', 'cache', 'train'])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--engineering-updates', type=int, choices=[1, 2], default=0,
                        help='Separate engineering subset; never a complete training result')
    args = parser.parse_args()
    out = new_output(args.out)
    try:
        records = records_from_originals()
        write(out / 'reconstructed_records_20261017.json', {'count': len(records), 'records': records})
        if args.stage == 'preflight':
            write(out / 'preflight_receipt_20261017.json', {'pass': True, 'count': 1100, 'positive': 864,
                  'rois': 1445, 'views': 23100, 'historical_records_exact': True,
                  'source_sha256': sha(__file__), 'original_final_model_weights_not_loaded': True})
            print('PREFLIGHT_PASS_1100_RECORDS_EXACT', flush=True)
        elif args.stage == 'cache':
            extract(out, records, args.engineering_updates)
        else:
            if args.cache is None:
                raise ValueError('--cache is required for train')
            train(out, records, args.cache.resolve(), args.engineering_updates)
    except BaseException as exc:
        write(out / 'failure_20261017.json', {'pass': False, 'type': type(exc).__name__, 'error': str(exc)})
        raise


if __name__ == '__main__':
    main()
