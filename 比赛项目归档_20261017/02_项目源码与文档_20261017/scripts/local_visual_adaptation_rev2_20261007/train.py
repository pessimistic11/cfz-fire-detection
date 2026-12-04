"""A bounded formal fit; only completed training/scoring/verification phases resume."""
import argparse
import csv
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
from .common import (CONTRACT, authorize, read, write, sha, shared_binding, transitions,
                     updates, schedule_factor, validate_prepared, run_budget_state, runtime_lock,
                     validate_runtime_lock, load_resume, acceptance_transition, load_image, preprocess)
from .model import HybridClassifier, autocast, set_seed, validate_gradients
from .cache import CacheReader


class BudgetStop(RuntimeError):
    """The in-run cost guard reached its envelope; the site is preserved, never extended."""


def route_audit_records(records, limit=24):
    """Fixed-seed positive/negative sample for the post-update RGB/cache route audit."""
    rng = random.Random(CONTRACT['seed'])
    batches = []
    for label in (1, 0):
        group = [record for record in records if record['label'] == label]
        rng.shuffle(group)
        batches.extend(group[:limit // 2])
    if len(batches) < min(limit, len(records)):
        seen = {record['file_name'] for record in batches}
        batches.extend(record for record in records if record['file_name'] not in seen)
        batches = batches[:limit]
    return batches


def group_loss(model, cache, records, epoch, arm, project, members, *, raw=False, profile=None):
    """Exactly one effective group; original RGB gradients for the adapted arm."""
    count = len(records)
    positives = sum(record['label'] for record in records)
    total = 0.
    routes = []
    for record in records:
        image = None
        if raw:
            image = checked_image(project, record)
            picked, _ = rgb_logits(model, image, record)
        else:
            picked, _ = cache.selection(model, record, arm)
        gradient_started = time.perf_counter()
        with autocast():
            if arm == 'adapted' or raw:
                image = image if image is not None else checked_image(project, record)
                x = torch.from_numpy(preprocess(image, record['views'][picked])).unsqueeze(0).cuda()
                z = model(x)
            else:
                z = model.feature_logits(cache.training_feature(record, picked, members))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z.float(), torch.tensor([record['label']], device='cuda', dtype=torch.float32)) / count
        if record['label']:
            ri = (epoch - 1) % len(record['rois'])
            with autocast():
                if arm == 'adapted' or raw:
                    region = record['rois'][ri]
                    x = torch.from_numpy(preprocess(image, region['crop'])).unsqueeze(0).cuda()
                    rz = model(x)
                else:
                    rz = model.feature_logits(cache.training_roi(record, ri, members))
            loss = loss + CONTRACT['roi_loss_weight'] * torch.nn.functional.binary_cross_entropy_with_logits(rz.float(), torch.ones(1, device='cuda')) / positives
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite loss')
        loss.backward()
        total += float(loss.detach())
        routes.append({'file_name': record['file_name'], 'max_index': picked})
        if profile is not None:
            torch.cuda.synchronize()
            profile.append({'file_name': record['file_name'], 'positive': bool(record['label']), 'gradient_and_roi_seconds': time.perf_counter() - gradient_started, **(cache.last_selection_timing if not raw else {})})
    return total, routes


def checked_image(project, record):
    path = Path(project) / 'train/images' / record['file_name']
    if sha(path) != record['sha256']:
        raise ValueError('Image SHA changed')
    return load_image(path)


def rgb_logits(model, image, record):
    chunks = []
    with torch.no_grad(), autocast():
        for start in range(0, 21, 8):
            x = torch.from_numpy(np.stack([preprocess(image, box) for box in record['views'][start:start + 8]])).cuda()
            chunks.append(model(x))
        z = torch.cat(chunks).float().cpu()
    if not torch.isfinite(z).all():
        raise ValueError('Nonfinite RGB scoring')
    return int(z.argmax()), z


def optimizer(model):
    return torch.optim.AdamW(model.groups(), weight_decay=CONTRACT['weight_decay'], betas=(.9, .999), eps=1e-8)


def update(model, opt, records, epoch, arm, project, cache, members, *, raw=False, profile=None):
    opt.zero_grad(set_to_none=True)
    loss, routes = group_loss(model, cache, records, epoch, arm, project, members, raw=raw, profile=profile)
    validate_gradients(model, arm)
    norm = torch.nn.utils.clip_grad_norm_([param for param in model.parameters() if param.requires_grad], 1.)
    if not torch.isfinite(norm):
        raise ValueError('Nonfinite gradient norm')
    opt.step()
    return loss, float(norm), routes


def validate_execution_seal(seal, binding):
    content = read(seal)
    if content.get('scope') != 'rev2_cloud_execution' or content.get('pass') is not True:
        raise ValueError('Full-cache cloud execution seal required')
    for key in ('prepared_sha256', 'weights_sha256', 'config_sha256', 'initial_sha256', 'cache_manifest_sha256', 'source_sha256', 'environment', 'contract'):
        if content.get(key) != binding[key]:
            raise ValueError('Execution seal mismatch: ' + key)


def run(project, weights, prepared, cache_root, out, task_id, arm, authorization, seal,
        initial=None, ledger=None, forecast_hours=None, hourly_gpu_cny=None):
    manifest = validate_prepared(prepared)
    task = next((item for item in manifest['tasks'] if item['task'] == task_id), None)
    if task is None:
        raise ValueError('Unknown task')
    authorize(read(authorization), task_id, arm, ledger=ledger,
              forecast_hours=forecast_hours, hourly_gpu_cny=hourly_gpu_cny)
    binding = shared_binding(prepared, weights, cache_root, seal, initial)
    binding['authorization_sha256'] = sha(authorization)
    binding['authorization_path'] = str(Path(authorization).resolve())
    binding['budget_ledger_path'] = str(Path(ledger).resolve()) if ledger else None
    validate_execution_seal(seal, binding)
    cache = CacheReader(cache_root, prepared, weights, initial, complete=True)
    out = Path(out)
    records = [record for record in manifest['records'] if record['file_name'] in set(task['train_members'])]
    state_path = out / 'state.json'
    if out.exists():
        state = load_resume(out, state_path, binding, task_id, arm)
    else:
        out.mkdir(parents=True)
        state = {'phase': 'RUNNING', 'task': task_id, 'arm': arm, 'binding': binding, 'artifacts': {}}
        write(state_path, state)
        write(out / 'train_manifest.json', {'task': task, 'arm': arm, 'binding': binding})
        try:
            set_seed(CONTRACT['seed'])
            model = HybridClassifier(str(weights), arm, initial).cuda()
            lock = runtime_lock(model)
            validate_runtime_lock(lock, arm)
            prefix_id = model.prefix_identity()
            if prefix_id != cache.manifest['prefix_parameter_sha256']:
                raise ValueError('Prefix does not match warm initialization')
            opt = optimizer(model)
            total_updates = updates(len(records))
            scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: schedule_factor(step, total_updates))
            step = 0
            guard = None
            started = time.perf_counter()
            with (out / 'optimizer_steps.csv').open('x', encoding='utf-8', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=['epoch', 'step', 'images', 'positives', 'head_lr', 'backbone_lr', 'loss', 'grad_norm', 'seconds'])
                writer.writeheader()
                for epoch in range(1, CONTRACT['epochs'] + 1):
                    order = list(range(len(records)))
                    random.Random(CONTRACT['seed'] + epoch).shuffle(order)
                    for begin in range(0, len(order), 8):
                        group = [records[i] for i in order[begin:begin + 8]]
                        lrs = [item['lr'] for item in opt.param_groups]
                        loss, norm, _ = update(model, opt, group, epoch, arm, project, cache, set(task['train_members']))
                        scheduler.step()
                        step += 1
                        writer.writerow({'epoch': epoch, 'step': step, 'images': len(group), 'positives': sum(r['label'] for r in group), 'head_lr': lrs[0], 'backbone_lr': lrs[1] if len(lrs) > 1 else 0., 'loss': loss, 'grad_norm': norm, 'seconds': time.perf_counter() - started})
                        handle.flush()
                    if ledger:
                        guard = run_budget_state(ledger)
                        if guard['stop']:
                            raise BudgetStop('Cost guard stopped the fit: ' + str(guard))
                    print(task_id, arm, 'epoch', epoch, 'updates', step, flush=True)
            if step != total_updates or model.prefix_identity() != prefix_id:
                raise ValueError('Update count or frozen-prefix identity changed')
            torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, out / 'last.pt')
            write(out / 'training_receipt.json', {'task': task_id, 'arm': arm, 'epochs': CONTRACT['epochs'], 'optimizer_steps': step, 'prefix_parameter_sha256': prefix_id, 'last_sha256': sha(out / 'last.pt'), 'seconds': time.perf_counter() - started, 'runtime_lock': lock, 'budget_last_check': guard, 'trainable_parameters': validate_gradients(model, arm)})
            state = transitions(state, 'TRAINED')
            state['artifacts'] = {name: sha(out / name) for name in ('last.pt', 'train_manifest.json', 'training_receipt.json', 'optimizer_steps.csv')}
            write(state_path, state, replace=True)
            del model, opt, scheduler
            torch.cuda.empty_cache()
        except BaseException as exc:
            write(out / 'training_failure.json', {'error': repr(exc), 'phase': 'RUNNING', 'policy': 'Preserve attempt; no incomplete formal fit reuse'})
            raise
    if state['phase'] == 'TRAINED':
        attempt = 1
        while (out / f'scoring_attempt{attempt}').exists():
            attempt += 1
        score_dir = out / f'scoring_attempt{attempt}'
        score_dir.mkdir()
        try:
            set_seed(CONTRACT['seed'])
            model = HybridClassifier(str(weights), arm, initial).cuda()
            model.load_state_dict(torch.load(out / 'last.pt', weights_only=True, map_location='cpu'), strict=True)
            validate_runtime_lock(runtime_lock(model), arm)
            # Post-update route audit: training members still select exactly as original RGB.
            audit = []
            for record in route_audit_records(records):
                image = checked_image(project, record)
                picked, raw = rgb_logits(model, image, record)
                cached_picked, cached = cache.selection(model, record, arm)
                difference = float((cached - raw).abs().max())
                if cached_picked != picked or difference > CONTRACT['max_selection_logit_diff']:
                    raise ValueError('Post-update cache selection differs from original RGB route')
                audit.append({'file_name': record['file_name'], 'max_index': picked, 'logit_max_diff': difference})
            predictions = []
            for record in manifest['records']:
                if record['fold'] not in task['excluded_folds']:
                    continue
                image = checked_image(project, record)
                picked, raw = rgb_logits(model, image, record)
                predictions.append({'file_name': record['file_name'], 'fold': record['fold'],
                                    'view_logits': raw.tolist(), 'max_index': picked,
                                    'image_score': float(torch.sigmoid(raw[picked]))})
            write(score_dir / 'scores.json', {'task': task_id, 'arm': arm, 'last_sha256': sha(out / 'last.pt'),
                                              'source': 'original_RGB_reloaded_checkpoint',
                                              'route_audit': audit, 'rows': predictions})
            state = transitions(state, 'SCORED')
            state['score_path'] = str((score_dir / 'scores.json').relative_to(out))
            state['artifacts'][state['score_path']] = sha(score_dir / 'scores.json')
            write(state_path, state, replace=True)
            del model
            torch.cuda.empty_cache()
        except BaseException as exc:
            write(score_dir / 'failure.json', {'phase': 'TRAINED', 'error': repr(exc), 'policy': 'Scoring failed; training remains TRAINED and never COMPLETE'})
            raise
    if state['phase'] == 'SCORED':
        from .acceptance import accept_fit
        # A failed acceptance remains SCORED with a separately preserved attempt.
        index = 1
        while (out / f'acceptance_attempt{index}.json').exists():
            index += 1
        filename = f'acceptance_attempt{index}.json'
        try:
            result = accept_fit(project, weights, prepared, cache_root, out, initial=initial, replay=True)
        except BaseException as exc:
            write(out / filename, {'pass': False, 'error': repr(exc), 'phase': 'SCORED'})
            raise
        write(out / filename, result)
        advanced = acceptance_transition(state, result)
        if advanced is state:
            raise ValueError('Independent acceptance failed')
        state = advanced
        state['artifacts'][filename] = sha(out / filename)
        write(state_path, state, replace=True)
    return state


def main():
    parser = argparse.ArgumentParser()
    for key in ('project', 'weights', 'prepared', 'cache', 'out', 'task', 'arm', 'authorization', 'seal'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--initial-model')
    parser.add_argument('--ledger', required=True, help='Global gpu_budget.json ledger path')
    parser.add_argument('--forecast-hours', type=float)
    parser.add_argument('--hourly-gpu-cny', type=float)
    args = parser.parse_args()
    run(args.project, args.weights, args.prepared, args.cache, args.out, args.task, args.arm,
        args.authorization, args.seal, args.initial_model, args.ledger,
        args.forecast_hours, args.hourly_gpu_cny)


if __name__ == '__main__':
    main()
