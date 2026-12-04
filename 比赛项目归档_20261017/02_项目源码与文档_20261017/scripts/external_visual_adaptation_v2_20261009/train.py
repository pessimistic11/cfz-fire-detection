"""D3 training/scoring/acceptance state machine for both schemas.

One external initialization (2000 members, 5 epochs, temporary head) and the official
15-task matrix plus the single production fit (1100 members, 20 epochs each, byte-identical
reference head, optimizer from step 0). No-grad view selection reads the prefix-only cache
(or original RGB when no cache is supplied); the selected view's gradients and the ROI are
recomputed from original RGB; groups are eight images accumulated one image at a time, with
the final short group normalized by its real size. RUNNING -> TRAINED -> SCORED -> VERIFIED:
a failed scoring stays TRAINED, a failed acceptance stays SCORED, and neither is ever
silently reused or promoted.
"""
import csv
import random
import time
from pathlib import Path

import numpy as np

from .common import (CONTRACT, EXTERNAL_TASK, PLAN_DOCUMENT, PRODUCTION_TASK, TASK_TABLE, TOLERANCES,
                     AuthorizationFailure, BudgetFailure, InputError, NumericFailure, TrainingFailure,
                     object_sha, package_sources, read, require_sealed_execution, schedule_factor, sha,
                     shared_binding, transitions, updates, write)
from .cache import PrefixCache
from .data import validate_external_prepared, validate_fit_record
from .model import build_model, optimizer, runtime_lock, validate_gradients, validate_runtime_lock
from .model import frozen_tensor_shas


class BudgetStop(RuntimeError):
    """The in-run cost guard reached its envelope; the site is preserved, never extended."""


def checked_image(images_root, record):
    from scripts.local_visual_adaptation_20261006.data import load_image
    path = Path(images_root) / record['file_name']
    if sha(path) != record['sha256']:
        raise InputError('Image SHA changed: ' + record['file_name'])
    return load_image(path)


def selection(model, cache, record, images_root):
    """No-grad selection: cached prefix route when a cache is supplied, else original RGB."""
    if cache is not None:
        return cache.selection(model, record)
    image = checked_image(images_root, record)
    return rgb_logits(model, image, record)


def rgb_logits(model, image, record):
    """Original-RGB 21-view logits in 8+8+5 chunks; first maximum, no TTA."""
    import torch
    from scripts.local_visual_adaptation_20261006.data import preprocess
    from scripts.local_visual_adaptation_20261006.model import autocast
    chunks = []
    with torch.no_grad(), autocast():
        for start in range(0, CONTRACT['views'], 8):
            x = torch.from_numpy(np.stack([preprocess(image, box)
                                           for box in record['views'][start:start + 8]])).cuda()
            chunks.append(model(x))
        z = torch.cat(chunks).float().cpu()
    if not torch.isfinite(z).all():
        raise NumericFailure('Nonfinite RGB scoring: ' + record['file_name'])
    return int(z.argmax()), z


def group_loss(model, cache, records, epoch, images_root):
    """Exactly one effective group of up to eight images; per-image gradient accumulation."""
    import torch
    from scripts.local_visual_adaptation_20261006.data import preprocess
    from scripts.local_visual_adaptation_20261006.model import autocast
    count = len(records)
    positives = sum(record['label'] for record in records)
    total = 0.
    routes = []
    for record in records:
        picked, _ = selection(model, cache, record, images_root)
        image = checked_image(images_root, record)
        with autocast():
            x = torch.from_numpy(preprocess(image, record['views'][picked])).unsqueeze(0).cuda()
            z = model(x)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            z.float(), torch.tensor([record['label']], device='cuda', dtype=torch.float32)) / count
        if record['label']:
            # One ROI per positive image per epoch, rotating over the stable author order.
            ri = (epoch - 1) % len(record['rois'])
            with autocast():
                region = record['rois'][ri]
                x = torch.from_numpy(preprocess(image, region['crop'])).unsqueeze(0).cuda()
                rz = model(x)
            loss = loss + CONTRACT['roi_loss_weight'] * torch.nn.functional.binary_cross_entropy_with_logits(
                rz.float(), torch.ones(1, device='cuda')) / positives
        if not torch.isfinite(loss):
            raise NumericFailure('Nonfinite loss: ' + record['file_name'])
        loss.backward()
        total += float(loss.detach())
        routes.append({'file_name': record['file_name'], 'max_index': picked})
    return total, routes


def update(model, opt, records, epoch, images_root, cache, *, capture_gradients=False):
    import torch
    opt.zero_grad(set_to_none=True)
    loss, routes = group_loss(model, cache, records, epoch, images_root)
    validate_gradients(model)
    if capture_gradients:
        model._engineering_gradients = {name: value.grad.detach().cpu().clone()
            for name, value in model.named_parameters() if value.requires_grad and value.grad is not None}
    norm = torch.nn.utils.clip_grad_norm_([param for param in model.parameters() if param.requires_grad], 1.)
    if not torch.isfinite(norm):
        raise NumericFailure('Nonfinite gradient norm')
    opt.step()
    return loss, float(norm), routes


def route_audit_records(records, limit=24):
    """Fixed-seed positive/negative sample for the post-update RGB/cache route audit."""
    rng = random.Random(CONTRACT['seed'])
    chosen = []
    for label in (1, 0):
        group = [record for record in records if record['label'] == label]
        rng.shuffle(group)
        chosen.extend(group[:limit // 2])
    if len(chosen) < min(limit, len(records)):
        seen = {record['file_name'] for record in chosen}
        chosen.extend(record for record in records if record['file_name'] not in seen)
        chosen = chosen[:limit]
    return chosen


def run_budget_state(ledger_path, *, confirmed_range=None, production=False):
    """Periodic in-run guard; stop before the warning envelope and preserve the site."""
    from importlib import import_module
    module = import_module('scripts.metric_advancement_execution_20261007.budget')
    ledger = module.load_json(ledger_path)
    module.validate_ledger(ledger)
    current = module.spent(ledger) + module.money(ledger.get('historical_gpu_cny', 0))
    ceiling = module.GPU_LIMIT if production else min(module.WARNING, module.GPU_LIMIT - module.PRODUCTION_RESERVE)
    if confirmed_range:
        baseline = module.money(confirmed_range.get('range_start_spent_gpu_cny', ledger.get('historical_gpu_cny', 0)))
        ceiling = min(ceiling, baseline + module.money(confirmed_range['gpu_cap_yuan']))
    if current >= ceiling:
        return {'stop': True, 'reason': 'BUDGET_WARNING_ENVELOPE_REACHED',
                'spent_gpu_cny': str(current), 'ceiling_cny': str(ceiling)}
    return {'stop': False, 'spent_gpu_cny': str(current),
            'remaining_to_ceiling_cny': str(ceiling - current), 'ceiling_cny': str(ceiling)}


def _task_row(prepared_manifest, task_id):
    if task_id == EXTERNAL_TASK:
        summary = validate_external_prepared(prepared_manifest)
        return {'task': task_id, 'excluded_folds': [], 'n_train': summary['members'],
                'updates': summary['updates'], 'epochs': CONTRACT['external_epochs'],
                'train_members': [record['file_name'] for record in prepared_manifest['records']],
                'held_members': []}
    # The byte-frozen rev2 manifest intentionally stores only training-side task rows.
    # Re-derive held membership and update counts; never mutate that historical manifest.
    from .data import official_task_expectations
    tasks = official_task_expectations(prepared_manifest['records'])
    if task_id == PRODUCTION_TASK:
        from .data import production_task
        row = production_task(prepared_manifest['records'])
    elif task_id in tasks:
        row = tasks[task_id]
    else:
        raise InputError('Unknown task: ' + str(task_id))
    row = {**row, 'epochs': CONTRACT['official_epochs']}
    if task_id in TASK_TABLE and (row['updates'] != TASK_TABLE[task_id]['updates']
                                  or row['n_train'] != TASK_TABLE[task_id]['n_train']):
        raise InputError('Task table mismatch: ' + task_id)
    return row


def run(*, weights, prepared, out, task_id, images_root, project=None, cache_root=None,
        external_encoder=None, reference_head=None, seal=None, ledger=None,
        forecast_hours=None, hourly_gpu_cny=None, cache=None):
    """Train -> score -> accept with the frozen state machine; every stage is resumable-safe."""
    from . import accept as accept_module
    from .data import validate_official_prepared
    from scripts.local_visual_adaptation_20261006.model import set_seed
    set_seed(CONTRACT['seed'])
    prepared_manifest = read(Path(prepared) / 'data_manifest.json')
    if task_id != EXTERNAL_TASK:
        validate_official_prepared(prepared)
    row = _task_row(prepared_manifest, task_id)
    records = prepared_manifest['records']
    external = task_id == EXTERNAL_TASK
    if cache_root is not None and cache is None:
        from .cache import open_prefix_cache
        cache, cache_receipt = open_prefix_cache(cache_root, prepared, weights, records,
            namespace='external2000' if external else 'official1100', verify_all=True)
    if external:
        if reference_head is not None or external_encoder is not None:
            raise InputError('The external initialization starts from the base model only')
    else:
        if reference_head is None or external_encoder is None:
            raise InputError('Official fits require the external encoder and the reference head')
    if ledger:
        if forecast_hours is None or hourly_gpu_cny is None:
            raise InputError('A paid stage needs measured forecast hours and the actual price')
        from .common import budget_admission
        budget_admission(ledger, forecast_hours, hourly_gpu_cny,
            kind='production' if task_id == PRODUCTION_TASK else 'research', scope_authorized=True)
    if seal:
        seal_document = require_sealed_execution(seal)
        expected = {'weights_sha256': sha(Path(weights) / 'model.safetensors'),
                    'config_sha256': sha(Path(weights) / 'config.json')}
        expected['external_prepared_sha256' if external else 'official_prepared_sha256'] = \
            sha(Path(prepared) / 'data_manifest.json')
        if reference_head is not None:
            expected['reference_head_sha256'] = sha(reference_head)
        if external_encoder is not None:
            expected['external_encoder_sha256'] = sha(external_encoder)
        if cache_root is not None:
            expected['external_cache_manifest_sha256' if external else 'official_cache_manifest_sha256'] = \
                sha(Path(cache_root) / 'manifest.json')
        for key, value in expected.items():
            if seal_document.get(key) != value:
                raise AuthorizationFailure('Execution seal binding mismatch: ' + key)
        if seal_document.get('source_sha256') != package_sources(project):
            raise AuthorizationFailure('Execution seal source binding mismatch')
        root = Path(project).resolve() if project else Path(__file__).resolve().parents[2]
        if seal_document.get('plan_sha256') != sha(root / PLAN_DOCUMENT):
            raise AuthorizationFailure('Execution seal plan binding mismatch')
    else:
        raise AuthorizationFailure('Formal fits require a stage seal')
    binding = shared_binding(prepared, weights, cache_root=cache_root, seal=seal,
                             reference_head=reference_head, external_encoder=external_encoder,
                             project=project)
    binding['task_id'] = task_id
    out = Path(out)
    state_path = out / 'state.json'
    if out.exists():
        state = read(state_path)
        if state.get('binding') != binding or state.get('task') != task_id:
            raise InputError('Resume identity changed')
        if state.get('phase') == 'RUNNING':
            raise TrainingFailure('Incomplete site preserved (RUNNING). '
                                  'Start a NEW attempt; never reuse an unfinished formal fit.')
        for name, expected in state.get('artifacts', {}).items():
            if sha(out / name) != expected:
                raise InputError('Resume artifact damaged: ' + name)
    else:
        out.mkdir(parents=True)
        state = {'phase': 'RUNNING', 'task': task_id, 'binding': binding, 'artifacts': {}}
        write(state_path, state)
        write(out / 'train_manifest.json', {'task': row, 'binding': binding})
        try:
            _train(weights, images_root, out, row, records, state, state_path,
                   external_encoder=external_encoder, reference_head=reference_head,
                   ledger=ledger, cache=cache, cache_root=cache_root)
        except BaseException as exc:
            write(out / 'training_failure.json', {'error': repr(exc), 'phase': 'RUNNING',
                                                  'policy': 'Preserve attempt; no incomplete formal fit reuse'})
            raise
        state = read(state_path)
    if state['phase'] == 'TRAINED':
        attempt = 1
        while (out / f'scoring_attempt{attempt}').exists():
            attempt += 1
        score_dir = out / f'scoring_attempt{attempt}'
        score_dir.mkdir()
        try:
            _score(weights, images_root, out, row, records, state, state_path, score_dir,
                   external_encoder=external_encoder, reference_head=reference_head, cache=cache)
        except BaseException as exc:
            write(score_dir / 'failure.json', {'phase': 'TRAINED', 'error': repr(exc),
                                               'policy': 'Scoring failed; training remains TRAINED and never VERIFIED'})
            raise
        state = read(state_path)
    if state['phase'] == 'SCORED':
        index = 1
        while (out / f'acceptance_attempt{index}.json').exists():
            index += 1
        filename = f'acceptance_attempt{index}.json'
        try:
            if external:
                result = accept_module.accept_external_fit(
                    weights=weights, prepared=prepared, out=out, row=row, images_root=images_root,
                    binding=state['binding'], state=state, cache_root=cache_root, cache=cache,
                    reference_head=reference_head)
            else:
                result = accept_module.accept_official_fit(
                    weights=weights, prepared=prepared, out=out, row=row, images_root=images_root,
                    binding=state['binding'], state=state, cache_root=cache_root,
                    external_encoder=external_encoder, reference_head=reference_head, cache=cache)
        except BaseException as exc:
            write(out / filename, {'pass': False, 'error': repr(exc), 'phase': 'SCORED'})
            raise
        write(out / filename, result)
        if result.get('pass') is not True:
            raise TrainingFailure('Independent acceptance failed: ' + str(out))
        state = transitions(state, 'VERIFIED')
        state['artifacts'][filename] = sha(out / filename)
        write(state_path, state, replace=True)
    return state


def _train(weights, images_root, out, row, records, state, state_path, *, external_encoder,
           reference_head, ledger, cache, cache_root):
    """The real training loop: frozen schedule, per-image accumulation, guarded phases."""
    import torch
    from scripts.local_visual_adaptation_20261006.model import set_seed
    set_seed(CONTRACT['seed'])
    by_name = {record['file_name']: record for record in records}
    missing = [name for name in row['train_members'] if name not in by_name]
    if missing:
        raise InputError('Training membership unknown to the prepared manifest: ' + str(missing[:3]))
    training_records = [by_name[name] for name in row['train_members']]
    model = build_model(weights, external_encoder=external_encoder, reference_head=reference_head).cuda()
    lock = runtime_lock(model)
    validate_runtime_lock(lock)
    prefix_id = model.prefix_identity()
    frozen_before = frozen_tensor_shas(model)
    if cache_root is not None:
        manifest = read(Path(cache_root) / 'manifest.json')
        if manifest.get('prefix_parameter_sha256') != prefix_id:
            raise TrainingFailure('Cache prefix identity does not match the initialization')
    opt = optimizer(model)
    confirmed_range = read(state['binding']['execution_seal_path'])['range']
    total_updates = row['updates']
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: schedule_factor(step, total_updates))
    step = 0
    guard = None
    started = time.perf_counter()
    epochs = CONTRACT['external_epochs'] if row['task'] == EXTERNAL_TASK else CONTRACT['official_epochs']
    with (out / 'optimizer_steps.csv').open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['epoch', 'step', 'images', 'positives', 'head_lr',
                                                    'backbone_lr', 'loss', 'grad_norm', 'seconds', 'members'])
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            order = list(range(len(training_records)))
            random.Random(CONTRACT['seed'] + epoch).shuffle(order)
            for begin in range(0, len(order), CONTRACT['microbatch']):
                group = [training_records[index] for index in order[begin:begin + CONTRACT['microbatch']]]
                lrs = [item['lr'] for item in opt.param_groups]
                loss, norm, _ = update(model, opt, group, epoch, images_root, cache)
                scheduler.step()
                step += 1
                writer.writerow({'epoch': epoch, 'step': step, 'images': len(group),
                                 'positives': sum(record['label'] for record in group),
                                 'head_lr': lrs[0], 'backbone_lr': lrs[1] if len(lrs) > 1 else 0.,
                                 'loss': loss, 'grad_norm': norm, 'seconds': time.perf_counter() - started,
                                 'members': '|'.join(record['file_name'] for record in group)})
                handle.flush()
            if ledger:
                guard = run_budget_state(ledger, confirmed_range=confirmed_range,
                                         production=row['task'] == PRODUCTION_TASK)
                if guard['stop']:
                    raise BudgetStop('Cost guard stopped the fit: ' + str(guard))
            print(row['task'], 'epoch', epoch, 'updates', step, flush=True)
    frozen_after = frozen_tensor_shas(model)
    if step != total_updates or model.prefix_identity() != prefix_id or frozen_before != frozen_after:
        raise TrainingFailure('Update count or frozen-prefix identity changed')
    torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, out / 'last.pt')
    receipt = {'scope': 'external_visual_adaptation_v2_20261009_fit', 'task': row['task'],
               'epochs': epochs, 'updates': step, 'members': len(training_records),
               'image_passes': len(training_records) * epochs,
               'temporary_head': row['task'] == EXTERNAL_TASK,
               'official_labels_used': False if row['task'] == EXTERNAL_TASK else None,
               'prefix_parameter_sha256': prefix_id, 'last_sha256': sha(out / 'last.pt'),
               'frozen_tensor_sha256': frozen_after,
               'seconds': time.perf_counter() - started, 'runtime_lock': lock,
               'budget_last_check': guard, 'trainable_parameters': validate_gradients(model)}
    write(out / 'training_receipt.json', receipt)
    state = transitions(state, 'TRAINED')
    state['artifacts'] = {name: sha(out / name) for name in
                          ('last.pt', 'train_manifest.json', 'training_receipt.json', 'optimizer_steps.csv')}
    write(state_path, state, replace=True)
    del model, opt, scheduler
    torch.cuda.empty_cache()


def _score(weights, images_root, out, row, records, state, state_path, score_dir, *, external_encoder,
           reference_head, cache):
    """Reloaded-checkpoint scoring on original RGB; a failed score never leaves VERIFIED."""
    import torch
    from scripts.local_visual_adaptation_20261006.model import set_seed
    set_seed(CONTRACT['seed'])
    model = build_model(weights, external_encoder=external_encoder, reference_head=reference_head).cuda()
    model.load_state_dict(torch.load(out / 'last.pt', weights_only=True, map_location='cpu'), strict=True)
    validate_runtime_lock(runtime_lock(model))
    by_name = {record['file_name']: record for record in records}
    training_records = [by_name[name] for name in row['train_members']]
    audit = []
    for record in route_audit_records(training_records):
        image = checked_image(images_root, record)
        picked, raw = rgb_logits(model, image, record)
        if cache is not None:
            cached_picked, cached = cache.selection(model, record)
            difference = float((cached - raw).abs().max())
            if cached_picked != picked or difference > TOLERANCES['logit']:
                raise NumericFailure('Post-update cache selection differs from original RGB route')
            audit.append({'file_name': record['file_name'], 'max_index': picked,
                          'logit_max_diff': difference})
        else:
            audit.append({'file_name': record['file_name'], 'max_index': picked,
                          'logit_max_diff': 0.0})
    if row['task'] == EXTERNAL_TASK:
        held = route_audit_records(records, limit=24)
        scope = 'external_sample'
    else:
        held_names = set(row['held_members'])
        held = [record for record in records if record['file_name'] in held_names]
        scope = 'held_members'
    predictions = []
    for record in held:
        image = checked_image(images_root, record)
        picked, raw = rgb_logits(model, image, record)
        predictions.append({'file_name': record['file_name'], 'fold': record.get('fold'),
                            'view_logits': raw.tolist(), 'max_index': picked,
                            'image_score': float(torch.sigmoid(raw[picked]))})
    write(score_dir / 'scores.json', {'scope': 'external_visual_adaptation_v2_20261009_score',
                                      'task': row['task'], 'score_scope': scope,
                                      'last_sha256': sha(out / 'last.pt'),
                                      'source': 'original_RGB_reloaded_checkpoint',
                                      'route_audit': audit, 'rows': predictions})
    state = transitions(state, 'SCORED')
    state['score_path'] = str((score_dir / 'scores.json').relative_to(out))
    state['artifacts'][state['score_path']] = sha(score_dir / 'scores.json')
    write(state_path, state, replace=True)
    del model
    torch.cuda.empty_cache()
