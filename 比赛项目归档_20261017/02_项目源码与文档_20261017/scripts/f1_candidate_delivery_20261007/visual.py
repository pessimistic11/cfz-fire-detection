"""FINAL_VISUAL: the production visual fit on all 1100 official images.

Same frozen recipe as the verified rev2 adapted arm (SigLIP2 last two blocks + head, 20
epochs, 8 images per effective update, ROI positive loss 0.25, original-RGB gradients with
no-grad prefix selection from the reused cache). A production fit has no held-out fold: the
training tail writes an original-RGB audit sample and acceptance replays it from a fresh
reload. This module never imports the rev2 trainer or the old export interface.
"""
import argparse
import csv
import math
import random
import time
from pathlib import Path
import numpy as np

from .cache_reuse import open_cache
from .common import (CONTRACT, SCOPE, EnvironmentFailure, InputError, NumericFailure, TrainingFailure,
                     environment, guarded, load_resume, read, sha, source_binding, transitions,
                     updates, schedule_factor, validate_production_prepared, write)


def audit_selection(records, limit=24):
    """Fixed positive/negative sample for the post-update RGB/cache route audit.

    Groups are ordered by file name before the fixed-seed shuffle so the sample depends only
    on membership, never on the record order of the manifest that produced the fit.
    """
    rng = random.Random(CONTRACT['seed'])
    sample = []
    for label in (1, 0):
        group = sorted((record for record in records if record['label'] == label),
                       key=lambda record: record['file_name'])
        rng.shuffle(group)
        sample.extend(group[:limit // 2])
    return sample


def checked_image(project, record):
    from scripts.local_visual_adaptation_20261006.data import load_image
    path = Path(project) / 'train/images' / record['file_name']
    if sha(path) != record['sha256']:
        raise InputError('Image SHA changed: ' + record['file_name'])
    return load_image(path)


def rgb_logits(model, image, record):
    import torch
    from scripts.local_visual_adaptation_20261006.data import preprocess
    from scripts.local_visual_adaptation_rev2_20261007.model import autocast
    chunks = []
    with torch.no_grad(), autocast():
        for start in range(0, CONTRACT['views'], 8):
            x = torch.from_numpy(np.stack([preprocess(image, box) for box in record['views'][start:start + 8]])).cuda()
            chunks.append(model(x))
        z = torch.cat(chunks).float().cpu()
    if not torch.isfinite(z).all():
        raise NumericFailure('Nonfinite RGB scoring')
    return int(z.argmax()), z


def group_loss(model, cache, records, epoch, project, members):
    """Exactly one effective group; original RGB gradients; no-grad cache view selection."""
    import torch
    from scripts.local_visual_adaptation_20261006.data import preprocess
    from scripts.local_visual_adaptation_rev2_20261007.model import autocast
    count = len(records)
    positives = sum(record['label'] for record in records)
    total = 0.
    for record in records:
        picked, _ = cache.selection(model, record, 'adapted')
        image = checked_image(project, record)
        with autocast():
            x = torch.from_numpy(preprocess(image, record['views'][picked])).unsqueeze(0).cuda()
            z = model(x)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            z.float(), torch.tensor([record['label']], device='cuda', dtype=torch.float32)) / count
        if record['label']:
            index = (epoch - 1) % len(record['rois'])
            with autocast():
                region = record['rois'][index]
                x = torch.from_numpy(preprocess(image, region['crop'])).unsqueeze(0).cuda()
                rz = model(x)
            loss = loss + CONTRACT['roi_loss_weight'] * torch.nn.functional.binary_cross_entropy_with_logits(
                rz.float(), torch.ones(1, device='cuda')) / positives
        if not torch.isfinite(loss):
            raise NumericFailure('Nonfinite loss')
        loss.backward()
        total += float(loss.detach())
    return total


def update(model, opt, cache, records, epoch, project, members):
    import torch
    from scripts.local_visual_adaptation_rev2_20261007.model import validate_gradients
    opt.zero_grad(set_to_none=True)
    loss = group_loss(model, cache, records, epoch, project, members)
    validate_gradients(model, 'adapted')
    norm = torch.nn.utils.clip_grad_norm_([param for param in model.parameters() if param.requires_grad], 1.)
    if not torch.isfinite(norm):
        raise NumericFailure('Nonfinite gradient norm')
    opt.step()
    return loss, float(norm)


def validate_step_rows(rows, n_train):
    per_epoch = math.ceil(n_train / CONTRACT['microbatch'])
    expected_steps = per_epoch * CONTRACT['epochs']
    if len(rows) != expected_steps or [int(row['step']) for row in rows] != list(range(1, expected_steps + 1)):
        raise InputError('Missing, duplicate or extra optimizer updates')
    total_images = 0
    warm = max(1, math.ceil(expected_steps * CONTRACT['warmup_fraction']))
    previous_time = -1.
    for zero, row in enumerate(rows):
        if int(row['epoch']) != zero // per_epoch + 1:
            raise InputError('Epoch/step correspondence')
        n = int(row['images'])
        expected_n = n_train % CONTRACT['microbatch'] if (zero + 1) % per_epoch == 0 and n_train % CONTRACT['microbatch'] else CONTRACT['microbatch']
        if n != expected_n or not 0 <= int(row['positives']) <= n:
            raise InputError('Optimizer group count')
        total_images += n
        factor = (zero + 1) / warm if zero < warm else (1 + math.cos(math.pi * (zero - warm) / max(1, expected_steps - warm))) / 2
        if abs(float(row['head_lr']) - CONTRACT['head_lr'] * factor) > 1e-14 or \
           abs(float(row['backbone_lr']) - CONTRACT['backbone_lr'] * factor) > 1e-14:
            raise InputError('Learning-rate schedule changed')
        if not all(math.isfinite(float(row[key])) for key in ('loss', 'grad_norm', 'seconds')) or \
           float(row['grad_norm']) < 0 or float(row['seconds']) < previous_time:
            raise InputError('Invalid optimizer measurement')
        previous_time = float(row['seconds'])
    if total_images != n_train * CONTRACT['epochs']:
        raise InputError('Training image count')


def parent_hashes(prepared, weights, cache_root, cache_receipt_path):
    """The parent hashes a fit records and its independent acceptance recomputes.

    The cache manifest is read from the cache root, never from the fit directory that
    receives the reuse receipt, so both sides bind the same bytes.
    """
    return {
        'prepared_sha256': sha(Path(prepared) / 'data_manifest.json'),
        'weights_sha256': sha(Path(weights) / 'model.safetensors'),
        'config_sha256': sha(Path(weights) / 'config.json'),
        'cache_manifest_sha256': sha(Path(cache_root) / 'manifest.json'),
        'cache_reuse_receipt_sha256': sha(cache_receipt_path),
    }


def binding(prepared, weights, cache_root, cache_receipt_path, calibration, seal_path):
    from scripts.local_visual_adaptation_rev2_20261007.common import package_sources
    return {
        'task': 'FINAL_VISUAL', 'arm': 'adapted',
        'initial_sha256': None,
        **parent_hashes(prepared, weights, cache_root, cache_receipt_path),
        'calibration_sha256': sha(calibration),
        'execution_seal_sha256': sha(seal_path),
        'delivery_sources_sha256': source_binding(),
        'recipe_sources_sha256': package_sources(),
        'environment': environment('execution'),
        'contract': CONTRACT,
    }


def train(project, weights, prepared, cache_root, old_prepared, out, calibration, seal_path,
          *, ledger=None, limit=None):
    """RUNNING -> TRAINED; a failed or incomplete attempt is preserved, never reused."""
    manifest = validate_production_prepared(prepared)
    task = next(item for item in manifest['tasks'] if item['task'] == 'FINAL_VISUAL')
    out = Path(out)
    state_path = out / 'state.json'
    records = manifest['records']
    if out.exists():
        raise TrainingFailure('Attempt directory exists; a RUNNING or failed site is never reused')
    out.mkdir(parents=True)
    cache, cache_receipt = open_cache(cache_root, old_prepared, weights, records, verify_all=True, limit=limit)
    cache_receipt_path = out / 'cache_reuse_receipt_20261007.json'
    write(cache_receipt_path, cache_receipt)
    bound = binding(prepared, weights, cache_root, cache_receipt_path, calibration, seal_path)
    state = {'phase': 'RUNNING', 'task': 'FINAL_VISUAL', 'binding': bound, 'artifacts': {}}
    write(state_path, state)
    write(out / 'train_manifest.json', {'task': task, 'binding': bound, 'n_train': task['n_train']})
    try:
        import torch
        from scripts.local_visual_adaptation_20261006.model import set_seed
        from scripts.local_visual_adaptation_rev2_20261007.common import runtime_lock, validate_runtime_lock
        from scripts.local_visual_adaptation_rev2_20261007.model import HybridClassifier
        set_seed(CONTRACT['seed'])
        model = HybridClassifier(str(weights), 'adapted', None).cuda()
        lock = runtime_lock(model)
        validate_runtime_lock(lock, 'adapted')
        prefix_id = model.prefix_identity()
        if prefix_id != cache.manifest.get('prefix_parameter_sha256'):
            raise InputError('Cache prefix identity does not match the production weights')
        opt = torch.optim.AdamW(model.groups(), weight_decay=CONTRACT['weight_decay'], betas=(.9, .999), eps=1e-8)
        total_updates = updates(len(records))
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: schedule_factor(step, total_updates))
        members = set(task['train_members'])
        step = 0
        started = time.perf_counter()
        with (out / 'optimizer_steps.csv').open('x', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=['epoch', 'step', 'images', 'positives', 'head_lr', 'backbone_lr', 'loss', 'grad_norm', 'seconds'],
                                    lineterminator='\n')
            writer.writeheader()
            for epoch in range(1, CONTRACT['epochs'] + 1):
                order = list(range(len(records)))
                random.Random(CONTRACT['seed'] + epoch).shuffle(order)
                for begin in range(0, len(order), CONTRACT['microbatch']):
                    group = [records[index] for index in order[begin:begin + CONTRACT['microbatch']]]
                    lrs = [item['lr'] for item in opt.param_groups]
                    loss, norm = update(model, opt, cache, group, epoch, project, members)
                    scheduler.step()
                    step += 1
                    writer.writerow({'epoch': epoch, 'step': step, 'images': len(group),
                                     'positives': sum(record['label'] for record in group),
                                     'head_lr': lrs[0], 'backbone_lr': lrs[1] if len(lrs) > 1 else 0.,
                                     'loss': loss, 'grad_norm': norm, 'seconds': time.perf_counter() - started})
                    handle.flush()
                if ledger:
                    guard = run_budget_state(ledger)
                    if guard['stop']:
                        raise TrainingFailure('Cost guard stopped the fit: ' + str(guard))
                print('FINAL_VISUAL epoch', epoch, 'updates', step, flush=True)
        if step != total_updates or model.prefix_identity() != prefix_id:
            raise InputError('Update count or frozen-prefix identity changed')
        torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, out / 'last.pt')
        # Original-RGB audit sample from this process; acceptance replays it from a fresh reload.
        audit = []
        for record in audit_selection(records):
            image = checked_image(project, record)
            picked, raw = rgb_logits(model, image, record)
            cached_picked, cached = cache.selection(model, record, 'adapted')
            difference = float((cached - raw).abs().max())
            if cached_picked != picked or difference > 1e-4:
                raise InputError('Post-update cache selection differs from the original RGB route')
            audit.append({'file_name': record['file_name'], 'max_index': picked, 'view_logits': raw.tolist(),
                          'logit_max_diff': difference})
        write(out / 'audit_scores.json', {'task': 'FINAL_VISUAL', 'source': 'original_RGB_reloaded_checkpoint',
                                          'last_sha256': sha(out / 'last.pt'), 'rows': audit})
        write(out / 'training_receipt.json', {
            'task': 'FINAL_VISUAL', 'arm': 'adapted', 'epochs': CONTRACT['epochs'], 'optimizer_steps': step,
            'prefix_parameter_sha256': prefix_id, 'last_sha256': sha(out / 'last.pt'),
            'seconds': time.perf_counter() - started, 'runtime_lock': lock,
            'trainable_parameters': sorted(name for name, value in model.named_parameters() if value.requires_grad),
            'image_passes': len(records) * CONTRACT['epochs']})
        state = transitions(state, 'TRAINED')
        state['artifacts'] = {name: sha(out / name) for name in
                              ('last.pt', 'train_manifest.json', 'training_receipt.json', 'optimizer_steps.csv',
                               'audit_scores.json', 'cache_reuse_receipt_20261007.json')}
        write(state_path, state, replace=True)
    except BaseException as exc:
        write(out / 'training_failure.json', {'error': repr(exc), 'phase': 'RUNNING',
                                              'policy': 'Preserve attempt; no incomplete production fit reuse'})
        raise
    return state


def run_budget_state(ledger):
    from importlib import import_module
    module = import_module('scripts.metric_advancement_execution_20261007.budget')
    ledger_value = module.load_json(ledger)
    module.validate_ledger(ledger_value)
    current = module.spent(ledger_value)
    ceiling = min(module.WARNING, module.GPU_LIMIT - module.PRODUCTION_RESERVE)
    if current >= ceiling:
        return {'stop': True, 'reason': 'BUDGET_WARNING_ENVELOPE_REACHED', 'spent_gpu_cny': str(current)}
    return {'stop': False, 'spent_gpu_cny': str(current)}


def accept_fit(project, weights, prepared, cache_root, out, *, old_prepared, replay=True):
    """Independent reload acceptance; only a passing attempt advances TRAINED -> VERIFIED.

    `prepared` is the production manifest that supplies the records and the fit binding;
    the cache was built from the old prepared manifest, so the replay opens it against
    `old_prepared`. The two directories hold different manifests and are never interchanged.
    """
    import torch
    from scripts.local_visual_adaptation_20261006.model import set_seed
    from scripts.local_visual_adaptation_rev2_20261007.common import runtime_lock, validate_runtime_lock
    from scripts.local_visual_adaptation_rev2_20261007.model import HybridClassifier
    out = Path(out)
    state = read(out / 'state.json')
    if state['phase'] not in ('TRAINED', 'VERIFIED'):
        raise InputError('A training run alone is not a complete production fit')
    manifest = validate_production_prepared(prepared)
    task = next(item for item in manifest['tasks'] if item['task'] == 'FINAL_VISUAL')
    if read(out / 'train_manifest.json')['binding'] != state['binding']:
        raise InputError('Fit binding changed')
    for name, expected in state['artifacts'].items():
        if sha(out / name) != expected:
            raise InputError('Artifact hash mismatch: ' + name)
    actual = parent_hashes(prepared, weights, cache_root, out / 'cache_reuse_receipt_20261007.json')
    for key, value in actual.items():
        if state['binding'][key] != value:
            raise InputError('Independent parent hash mismatch: ' + key)
    receipt = read(out / 'training_receipt.json')
    if receipt['epochs'] != CONTRACT['epochs'] or receipt['optimizer_steps'] != updates(task['n_train']) or \
       receipt['last_sha256'] != sha(out / 'last.pt') or receipt['image_passes'] != task['n_train'] * CONTRACT['epochs']:
        raise InputError('Training receipt mismatch')
    validate_runtime_lock(receipt['runtime_lock'], 'adapted')
    with (out / 'optimizer_steps.csv').open(encoding='utf-8', newline='') as handle:
        validate_step_rows(list(csv.DictReader(handle)), task['n_train'])
    audit = read(out / 'audit_scores.json')
    if audit['last_sha256'] != receipt['last_sha256'] or audit['source'] != 'original_RGB_reloaded_checkpoint':
        raise InputError('Audit artifact identity')
    maximum_difference = 0.
    if replay:
        cache, cache_receipt = open_cache(cache_root, old_prepared, weights, manifest['records'], verify_all=False)
        if cache_receipt['prefix_parameter_sha256'] != receipt['prefix_parameter_sha256']:
            raise InputError('Cache prefix identity')
        set_seed(CONTRACT['seed'])
        model = HybridClassifier(str(weights), 'adapted', None).cuda()
        model.load_state_dict(torch.load(out / 'last.pt', weights_only=True, map_location='cpu'), strict=True)
        validate_runtime_lock(runtime_lock(model), 'adapted')
        if model.prefix_identity() != receipt['prefix_parameter_sha256']:
            raise InputError('Frozen prefix changed')
        records = {record['file_name']: record for record in manifest['records']}
        for row in audit['rows']:
            record = records[row['file_name']]
            image = checked_image(project, record)
            picked, raw = rgb_logits(model, image, record)
            difference = max(abs(a - b) for a, b in zip(raw.tolist(), row['view_logits']))
            maximum_difference = max(maximum_difference, difference)
            if difference != 0 or picked != row['max_index']:
                raise InputError('Independent same-environment RGB reload replay differs')
            cached_picked, cached = cache.selection(model, record, 'adapted')
            if cached_picked != picked or float((cached - raw).abs().max()) > 1e-4:
                raise InputError('Reloaded cache selection differs from the original RGB route')
        del model
        torch.cuda.empty_cache()
    return {'pass': True, 'phase_eligible': 'VERIFIED', 'task': 'FINAL_VISUAL',
            'audit_rows': len(audit['rows']), 'rgb_replayed': bool(replay),
            'max_rgb_replay_logit_difference': maximum_difference,
            'last_sha256': receipt['last_sha256'], 'binding_sha256': sha(out / 'train_manifest.json')}


def run(project, weights, prepared, cache_root, old_prepared, out, calibration, seal_path, ledger=None, limit=None):
    state = train(project, weights, prepared, cache_root, old_prepared, out, calibration, seal_path,
                  ledger=ledger, limit=limit)
    index = 1
    while (Path(out) / f'acceptance_attempt{index}.json').exists():
        index += 1
    filename = f'acceptance_attempt{index}.json'
    try:
        result = accept_fit(project, weights, prepared, cache_root, out, old_prepared=old_prepared, replay=True)
    except BaseException as exc:
        write(Path(out) / filename, {'pass': False, 'error': repr(exc), 'phase': 'TRAINED'})
        raise
    write(Path(out) / filename, result)
    if result.get('pass') is not True:
        raise InputError('Independent acceptance failed')
    state = transitions(state, 'VERIFIED')
    state['artifacts'][filename] = sha(Path(out) / filename)
    write(Path(out) / 'state.json', state, replace=True)
    return state


def main():
    parser = argparse.ArgumentParser()
    for key in ('project', 'weights', 'prepared', 'cache', 'old-prepared', 'out', 'calibration', 'seal'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--ledger')
    parser.add_argument('--cache-verify-limit', type=int)
    args = parser.parse_args()
    print(run(args.project, args.weights, args.prepared, args.cache, args.old_prepared, args.out,
              args.calibration, args.seal, args.ledger, args.cache_verify_limit)['phase'])


if __name__ == '__main__':
    main()
