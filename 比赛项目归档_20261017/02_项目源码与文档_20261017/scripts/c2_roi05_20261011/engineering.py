"""C2 engineering battery: identity, isolation, loss normalization, anchor and single delta.

CPU checks (always): the single-intervention contract diff, the byte-identity of the C2
training module against the sealed v2 one, shim resolution, ROI isolation against the
prepared manifest's own official boxes, and the strict-JSON refusals.

GPU checks (when CUDA is present): the platform anchor replays the sealed v2 D02 fit's
first N steps with the base weight 0.25 and requires exact loss/membership equality; the
single-intervention delta re-runs the first group at 0.50 with a forward hook and requires
the loss difference to equal 0.25 x the independently recomputed ROI BCE term; the same
0.50 update carries its own before/after evidence (parameter movement, frozen-prefix
identity, captured gradients and the paired forward-logit comparison); the routing audit
uses a fixed coverage sample (positives/negatives, source families, orientations, small
ROIs) comparing cached selection against original-RGB recompute; a reload must reproduce
scores.

No formal fit runs here: nothing writes a TRAINED state and `formal_training_started`
stays false. Engineering only; the pilot fits need their own seal and confirmed range.
"""
import csv
import json
import sys
from pathlib import Path

from .common import (ANCHOR_STEPS, ANCHOR_TASK, CONTRACT, InputError, NumericFailure, SCOPE,
                     TASK_TABLE, TOLERANCES, object_sha, read, sha, single_intervention_diff,
                     write)

V2_TRAIN_SHA = '217c58d31725f57b8041272a78870728afa7f5897a1a8ba8d648f10a541a21e9'


def cpu_checks():
    checks = []

    def record(name, ok, detail=None):
        checks.append({'name': name, 'pass': bool(ok), 'detail': detail})

    diff = single_intervention_diff()
    expected_keys = {'scope', 'roi_loss_weight', 'c2'}
    record('single_intervention_keys', set(diff) == expected_keys, sorted(diff))
    record('roi_weight_change', diff.get('roi_loss_weight') == {'base': 0.25, 'c2': 0.5},
           diff.get('roi_loss_weight'))
    here = Path(__file__).resolve().parent
    v2_dir = here.parent / 'external_visual_adaptation_v2_20261009'
    c2_train = sha(here / 'train.py')
    v2_train = sha(v2_dir / 'train.py')
    record('train_module_byte_identical', c2_train == v2_train == V2_TRAIN_SHA,
           {'c2': c2_train, 'v2': v2_train})
    for name in ('cache', 'data', 'model', 'accept'):
        text = (here / (name + '.py')).read_text(encoding='utf8')
        record('shim_' + name, ('external_visual_adaptation_v2_20261009.' + name) in text,
               're-export only')
    try:
        from . import train as c2_train_module
        record('train_imports', hasattr(c2_train_module, 'group_loss')
               and hasattr(c2_train_module, 'update'), 'c2 train importable')
    except Exception as exc:  # pragma: no cover - import guard
        record('train_imports', False, repr(exc))
    return checks


def roi_isolation(prepared_dir):
    """Every ROI comes from the record's own official fire boxes; negatives carry none."""
    manifest = read(Path(prepared_dir) / 'data_manifest.json')
    records = manifest['records']
    by_name = {record['file_name']: record for record in records}
    problems = []
    total_rois = 0
    for record in records:
        rois = record.get('rois') or []
        total_rois += len(rois)
        if record['label'] == 0 and rois:
            problems.append((record['file_name'], 'negative has rois'))
        width, height = record.get('width'), record.get('height')
        seen = set()
        for roi in rois:
            box = roi.get('official_bbox')
            crop = roi.get('crop')
            if not box or not crop or roi.get('annotation_id') is None or not width or not height:
                problems.append((record['file_name'], 'roi shape'))
                continue
            if roi['annotation_id'] in seen:
                problems.append((record['file_name'], 'duplicate annotation id'))
            seen.add(roi['annotation_id'])
            # The crop is the box expanded by a margin and clipped to the image; it must
            # contain the box's intersection with the image and stay inside the image.
            ix1, iy1 = max(0., box[0]), max(0., box[1])
            ix2, iy2 = min(float(width), box[0] + box[2]), min(float(height), box[1] + box[3])
            if ix2 <= ix1 or iy2 <= iy1:
                problems.append((record['file_name'], 'box outside the image'))
                continue
            if crop[0] > ix1 or crop[1] > iy1 or crop[2] < ix2 or crop[3] < iy2 \
                    or crop[0] < 0 or crop[1] < 0 or crop[2] > width or crop[3] > height:
                problems.append((record['file_name'], 'crop does not contain the official box'))
    from .data import official_task_expectations, production_task
    task_members = {'ALL_official1100': production_task(records)}
    task_members.update(official_task_expectations(records))
    membership_problems = []
    for task, row in sorted(task_members.items()):
        missing = [name for name in row['train_members'] if name not in by_name]
        if missing:
            membership_problems.append((task, missing[:3]))
        if row.get('n_train') is not None and row['n_train'] != len(row['train_members']):
            membership_problems.append((task, 'n_train vs members'))
    positives = sum(record['label'] for record in records)
    return {'records': len(records), 'positives': positives, 'total_rois': total_rois,
            'problems': problems[:5], 'task_membership_problems': membership_problems[:5],
            'tasks_checked': len(task_members),
            'pass': not problems and not membership_problems}


def _state_snapshot(model):
    """CPU clones of every state_dict tensor, for direct before/after comparison."""
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def _capture_logits(model):
    """Forward hook capturing (batch, output) per call; resets on demand."""
    captured = []

    def hook(module, inputs, output):
        try:
            shape = tuple(output.shape)
        except Exception:
            shape = None
        captured.append({'shape': shape, 'logit': float(output.detach().float().cpu().reshape(-1)[0])
                         if shape == (1,) else None})
    handle = model.register_forward_hook(hook)
    return captured, handle


def _bce_with_logits_f64(logit, target):
    import math
    # numerically stable BCE with logits in float64
    if logit >= 0:
        return (1 - target) * logit + math.log1p(math.exp(-logit))
    return -target * logit + math.log1p(math.exp(logit))


def route_sample(records, limit=24):
    """Fixed coverage sample for the routing audit: both labels, every source family and
    orientation present in the fit's training members, and the smallest-ROI positives.

    Deterministic: buckets are sorted by name and filled round-robin, so the same records
    produce the same sample on every run and platform.
    """
    def orientation(record):
        return 'landscape' if record['width'] >= record['height'] else 'portrait'

    def roi_ratio(record):
        boxes = [roi['official_bbox'] for roi in record.get('rois') or []]
        if not boxes or not record['width'] or not record['height']:
            return None
        areas = [max(0., box[2]) * max(0., box[3]) for box in boxes]
        return max(areas) / float(record['width'] * record['height'])

    def buckets(rows):
        grouped = {}
        for record in rows:
            grouped.setdefault((record['source_family'], orientation(record)), []).append(record)
        for group in grouped.values():
            group.sort(key=lambda record: record['file_name'])
        return [grouped[key] for key in sorted(grouped)]

    positives = [record for record in records if record['label']]
    negatives = [record for record in records if not record['label']]
    chosen, seen = [], set()

    def take(record):
        if record['file_name'] in seen:
            return False
        seen.add(record['file_name'])
        chosen.append(record)
        return True

    positive_quota = limit // 2
    negative_quota = limit - positive_quota
    # Small-ROI positives first (the weakest local evidence in the routing path).
    small = sorted((record for record in positives if roi_ratio(record) is not None),
                   key=lambda record: (roi_ratio(record), record['file_name']))
    for record in small[:min(4, positive_quota)]:
        take(record)
    for rows, label_value, quota in ((positives, 1, positive_quota), (negatives, 0, negative_quota)):
        picked = 0
        target = max(0, quota - sum(1 for item in chosen if item['label'] == label_value))
        groups = buckets([record for record in rows if record['file_name'] not in seen])
        cursor = [0] * len(groups)
        while picked < target:
            progressed = False
            for index, group in enumerate(groups):
                if picked >= target:
                    break
                while cursor[index] < len(group):
                    record = group[cursor[index]]
                    cursor[index] += 1
                    if take(record):
                        picked += 1
                        progressed = True
                        break
            if not progressed:
                break
    coverage = {
        'positives': sum(1 for record in chosen if record['label']),
        'negatives': sum(1 for record in chosen if not record['label']),
        'source_families': sorted({record['source_family'] for record in chosen}),
        'orientations': sorted({orientation(record) for record in chosen}),
        'smallest_roi_ratio': min((roi_ratio(record) for record in chosen
                                   if roi_ratio(record) is not None), default=None),
        'largest_roi_ratio': max((roi_ratio(record) for record in chosen
                                  if roi_ratio(record) is not None), default=None),
    }
    return chosen, coverage


def gpu_checks(*, weights, prepared, cache_root, external_encoder, reference_head, images_root,
               v2_steps_csv, out_dir, anchor_steps=ANCHOR_STEPS, limit=24):
    """The platform anchor and the single-intervention delta on real data."""
    import torch
    from scripts.local_visual_adaptation_20261006.model import set_seed
    from .common import PILOT_GATE_F1  # noqa: F401 - recorded in the receipt
    from .data import official_task_expectations
    from .model import build_model, optimizer, runtime_lock, validate_runtime_lock, frozen_tensor_shas
    from .cache import open_prefix_cache
    from .train import checked_image, rgb_logits, update
    from scripts.local_visual_adaptation_20261006.data import preprocess

    out_dir = Path(out_dir)
    result = {'pass': True, 'anchor_steps': anchor_steps, 'anchor_task': ANCHOR_TASK}
    manifest = read(Path(prepared) / 'data_manifest.json')
    records = manifest['records']
    tasks = official_task_expectations(records)
    row = tasks[ANCHOR_TASK]
    by_name = {record['file_name']: record for record in records}
    training_records = [by_name[name] for name in row['train_members']]
    reader, receipt = open_prefix_cache(cache_root, prepared, weights, records,
                                        namespace='official1100', verify_all=False)
    result['prefix_receipt_sha256'] = object_sha(receipt)

    # --- anchor: base weight 0.25 must reproduce the sealed v2 fit's first steps ---
    reference = []
    with Path(v2_steps_csv).open(encoding='utf8', newline='') as handle:
        for line in csv.DictReader(handle):
            reference.append(line)
            if len(reference) >= anchor_steps:
                break
    if len(reference) < anchor_steps:
        raise InputError('Reference steps CSV is short: %d' % len(reference))
    reference_state_path = Path(v2_steps_csv).parent / 'state.json'
    if reference_state_path.is_file():
        reference_state = read(reference_state_path)
        reference_weight = reference_state.get('binding', {}).get('contract', {}).get('roi_loss_weight')
        result['reference_fit'] = {'state_phase': reference_state.get('phase'),
                                   'contract_roi_loss_weight': reference_weight,
                                   'pass': reference_state.get('phase') == 'VERIFIED'
                                           and reference_weight == 0.25}
        if not result['reference_fit']['pass']:
            raise InputError('The anchor reference fit is not a VERIFIED v2 (0.25) fit')
    base_weight = 0.25
    import scripts.c2_roi05_20261011.common as c2c
    c2c.CONTRACT['roi_loss_weight'] = base_weight
    try:
        set_seed(CONTRACT['seed'])
        model = build_model(weights, external_encoder=external_encoder,
                            reference_head=reference_head).cuda()
        validate_runtime_lock(runtime_lock(model))
        opt = optimizer(model)
        total_updates = row['updates']
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda step: c2c.schedule_factor(step, total_updates))
        order = list(range(len(training_records)))
        import random
        random.Random(CONTRACT['seed'] + 1).shuffle(order)
        anchor_rows = []
        for index in range(anchor_steps):
            begin = index * CONTRACT['microbatch']
            group = [training_records[i] for i in order[begin:begin + CONTRACT['microbatch']]]
            lrs = [item['lr'] for item in opt.param_groups]
            loss, norm, _ = update(model, opt, group, 1, images_root, reader)
            scheduler.step()
            anchor_rows.append({'step': index + 1, 'loss': loss, 'grad_norm': norm,
                                'head_lr': lrs[0], 'backbone_lr': lrs[1] if len(lrs) > 1 else 0.,
                                'members': '|'.join(record['file_name'] for record in group)})
        members_mismatch, loss_diff, norm_diff, lr_diff, exact = [], 0., 0., 0., 0
        for anchor_row, ref in zip(anchor_rows, reference):
            if ref['members'] != anchor_row['members']:
                members_mismatch.append(anchor_row['step'])
            loss_diff = max(loss_diff, abs(float(ref['loss']) - anchor_row['loss']))
            norm_diff = max(norm_diff, abs(float(ref['grad_norm']) - anchor_row['grad_norm']))
            lr_diff = max(lr_diff, abs(float(ref['head_lr']) - anchor_row['head_lr']),
                          abs(float(ref['backbone_lr']) - anchor_row['backbone_lr']))
            if float(ref['loss']) == anchor_row['loss']:
                exact += 1
        anchor_ok = (not members_mismatch and loss_diff <= TOLERANCES['loss']
                     and norm_diff <= TOLERANCES['loss'] and lr_diff <= 1e-14)
        result['anchor'] = {'steps': anchor_steps, 'reference_csv': str(v2_steps_csv),
                            'members_mismatch_steps': members_mismatch[:5],
                            'loss_max_abs_diff': loss_diff, 'grad_norm_max_abs_diff': norm_diff,
                            'lr_max_abs_diff': lr_diff, 'loss_bit_exact_steps': exact,
                            'pass': anchor_ok,
                            'first_loss': anchor_rows[0]['loss'],
                            'last_loss': anchor_rows[-1]['loss']}
        result['pass'] = result['pass'] and anchor_ok

        # --- single delta: same first group at 0.50 with captured logits ---
        set_seed(CONTRACT['seed'])
        model_delta = build_model(weights, external_encoder=external_encoder,
                                  reference_head=reference_head).cuda()
        opt_delta = optimizer(model_delta)
        group = [training_records[i] for i in order[:CONTRACT['microbatch']]]
        captured, handle = _capture_logits(model_delta)
        try:
            loss_base, _, _ = update(model_delta, opt_delta, group, 1, images_root, reader)
        finally:
            handle.remove()
        base_logits = [item for item in captured if item['shape'] == (1,)]
        set_seed(CONTRACT['seed'])
        model_delta2 = build_model(weights, external_encoder=external_encoder,
                                   reference_head=reference_head).cuda()
        opt_delta2 = optimizer(model_delta2)
        # Direct before/after evidence around the 0.50 update itself.
        state_before = _state_snapshot(model_delta2)
        frozen_before = frozen_tensor_shas(model_delta2)
        prefix_before = model_delta2.prefix_identity()
        captured2, handle2 = _capture_logits(model_delta2)
        c2c.CONTRACT['roi_loss_weight'] = 0.5
        try:
            loss_roi, _, _ = update(model_delta2, opt_delta2, group, 1, images_root, reader,
                                    capture_gradients=True)
        finally:
            handle2.remove()
            c2c.CONTRACT['roi_loss_weight'] = base_weight
        changed = 0.0
        state_after = _state_snapshot(model_delta2)
        for name, value in state_after.items():
            before = state_before[name].float()
            if before.shape == value.float().shape:
                changed = max(changed, float((value.float() - before).abs().max()))
        frozen_after = frozen_tensor_shas(model_delta2)
        gradients = getattr(model_delta2, '_engineering_gradients', {})
        gradients_finite = all(bool(torch.isfinite(value).all()) for value in gradients.values())
        frozen_with_gradients = [name for name, param in model_delta2.named_parameters()
                                 if not param.requires_grad and param.grad is not None]
        result['update_c2_050'] = {'roi_loss_weight': 0.5, 'max_parameter_delta': changed,
                                   'parameters_changed': changed > 0.0,
                                   'frozen_prefix_unchanged': frozen_before == frozen_after,
                                   'prefix_identity_stable': model_delta2.prefix_identity() == prefix_before,
                                   'trainable_gradient_tensors': len(gradients),
                                   'gradients_finite': gradients_finite,
                                   'frozen_parameters_with_gradients': len(frozen_with_gradients),
                                   'loss': loss_roi, 'epoch': 1}
        update_ok = (changed > 0.0 and frozen_before == frozen_after
                     and model_delta2.prefix_identity() == prefix_before
                     and gradients_finite and not frozen_with_gradients)
        result['update_c2_050']['pass'] = update_ok
        result['pass'] = result['pass'] and update_ok
        roi_logits = [item for item in captured2 if item['shape'] == (1,)]
        if len(base_logits) != len(roi_logits) or not base_logits:
            raise NumericFailure('Forward capture shape mismatch')
        # Same weights and inputs on both forwards: the weight enters only the loss, so the
        # paired logits must be bit-identical.
        paired_diff = max(abs(left['logit'] - right['logit'])
                          for left, right in zip(base_logits, roi_logits))
        result['update_c2_050']['paired_logits_compared'] = len(roi_logits)
        result['update_c2_050']['paired_logit_max_abs_diff'] = paired_diff
        result['pass'] = result['pass'] and paired_diff == 0.0
        count = len(group)
        positives = sum(record['label'] for record in group)
        view_term = 0.0
        roi_term = 0.0
        cursor = 0
        for record in group:
            view_logit = base_logits[cursor]['logit']
            cursor += 1
            view_term += _bce_with_logits_f64(view_logit, float(record['label'])) / count
            if record['label']:
                roi_logit = base_logits[cursor]['logit']
                cursor += 1
                roi_term += _bce_with_logits_f64(roi_logit, 1.0) / positives
        if cursor != len(base_logits):
            raise NumericFailure('Forward capture count mismatch')
        expected_base = view_term + base_weight * roi_term
        expected_roi = view_term + 0.5 * roi_term
        result['delta'] = {
            'group_members': [record['file_name'] for record in group],
            'positives': positives,
            'loss_base_0.25': loss_base, 'loss_c2_0.50': loss_roi,
            'independent_view_term_f64': view_term, 'independent_roi_term_f64': roi_term,
            'expected_base_f64': expected_base, 'expected_c2_f64': expected_roi,
            'base_abs_error': abs(loss_base - expected_base),
            'c2_abs_error': abs(loss_roi - expected_roi),
            'delta': loss_roi - loss_base, 'expected_delta': 0.5 * roi_term - base_weight * roi_term,
        }
        tolerance = 2e-5
        ok = (result['delta']['base_abs_error'] < tolerance
              and result['delta']['c2_abs_error'] < tolerance)
        result['delta']['pass'] = ok
        result['pass'] = result['pass'] and ok

        # --- continuation: the C2 recipe keeps training at 0.50, frozen prefix intact ---
        frozen_before_2 = frozen_tensor_shas(model_delta2)
        state_before_2 = _state_snapshot(model_delta2)
        c2c.CONTRACT['roi_loss_weight'] = 0.5
        try:
            loss_second, _, _ = update(model_delta2, opt_delta2, group, 2, images_root, reader)
        finally:
            c2c.CONTRACT['roi_loss_weight'] = base_weight
        state_after_2 = _state_snapshot(model_delta2)
        changed_2 = 0.0
        for name, value in state_after_2.items():
            before = state_before_2[name].float()
            if before.shape == value.float().shape:
                changed_2 = max(changed_2, float((value.float() - before).abs().max()))
        result['update_second_group'] = {
            'roi_loss_weight': 0.5, 'loss': loss_second, 'epoch': 2,
            'max_parameter_delta': changed_2, 'parameters_changed': changed_2 > 0.0,
            'frozen_prefix_unchanged': frozen_before_2 == frozen_tensor_shas(model_delta2)}
        result['pass'] = result['pass'] and result['update_second_group']['frozen_prefix_unchanged'] \
            and result['update_second_group']['parameters_changed']

        # --- routing: cached selection vs original RGB recompute on the fixed coverage sample ---
        audit = []
        sample, coverage = route_sample(training_records, limit)
        for record in sample:
            image = checked_image(images_root, record)
            picked_rgb, raw = rgb_logits(model_delta2, image, record)
            picked_cache, cached = reader.selection(model_delta2, record)
            difference = float((cached - raw).abs().max())
            audit.append({'file_name': record['file_name'], 'label': int(record['label']),
                          'source_family': record['source_family'],
                          'orientation': 'landscape' if record['width'] >= record['height'] else 'portrait',
                          'roi_count': len(record.get('rois') or []),
                          'max_index_rgb': picked_rgb, 'max_index_cache': picked_cache,
                          'logit_max_diff': difference})
        route_bad = [item for item in audit
                     if item['max_index_rgb'] != item['max_index_cache']
                     or item['logit_max_diff'] > TOLERANCES['logit']]
        result['routing'] = {'sampled': len(audit), 'coverage': coverage, 'rows': audit,
                             'bad': route_bad[:5], 'pass': not route_bad,
                             'max_logit_diff': max(item['logit_max_diff'] for item in audit)}
        result['pass'] = result['pass'] and not route_bad

        # --- reload: state round trip reproduces scores ---
        torch.save({key: value.detach().cpu() for key, value in model_delta2.state_dict().items()},
                   out_dir / 'engineering_model_20261011.pt')
        set_seed(CONTRACT['seed'])
        reloaded = build_model(weights, external_encoder=external_encoder,
                               reference_head=reference_head).cuda()
        reloaded.load_state_dict(torch.load(out_dir / 'engineering_model_20261011.pt',
                                            weights_only=True, map_location='cpu'), strict=True)
        reload_diffs = []
        for record in sample[:4]:
            image = checked_image(images_root, record)
            _, z_a = rgb_logits(model_delta2, image, record)
            _, z_b = rgb_logits(reloaded, image, record)
            reload_diffs.append(float((z_a - z_b).abs().max()))
        reload_max = max(reload_diffs)
        reload_ok = reload_max <= TOLERANCES['logit']
        result['reload'] = {'max_logit_diff': reload_max, 'bit_exact': reload_max == 0.0,
                            'pass': reload_ok}
        result['pass'] = result['pass'] and reload_ok
        result['peak_gpu_allocated_bytes'] = torch.cuda.max_memory_allocated()
        del model, model_delta, model_delta2, reloaded
        torch.cuda.empty_cache()
    finally:
        c2c.CONTRACT['roi_loss_weight'] = 0.5
    return result


def run(args):
    out = Path(args.out)
    if out.exists():
        raise InputError('Preserve the existing engineering attempt: ' + str(out))
    out.mkdir(parents=True)
    checks = cpu_checks()
    isolation = roi_isolation(args.prepared)
    checks.append({'name': 'roi_isolation', 'pass': isolation['pass'],
                   'detail': {key: isolation[key] for key in ('records', 'positives',
                                                              'total_rois', 'problems')}})
    # The exact inputs this battery ran against; the seal must bind the same values, so a
    # swapped initialization or cache can never ride on this receipt.
    inputs = {'weights_sha256': sha(Path(args.weights) / 'model.safetensors'),
              'config_sha256': sha(Path(args.weights) / 'config.json'),
              'official_prepared_sha256': sha(Path(args.prepared) / 'data_manifest.json'),
              'official_cache_manifest_sha256': sha(Path(args.cache) / 'manifest.json'),
              'external_encoder_sha256': sha(args.external_encoder),
              'reference_head_sha256': sha(args.reference_head),
              'v2_steps_csv_sha256': sha(args.v2_steps_csv),
              'v2_steps_state_sha256': sha(Path(args.v2_steps_csv).parent / 'state.json')
              if (Path(args.v2_steps_csv).parent / 'state.json').is_file() else None,
              'images_root': str(Path(args.images_root).resolve()),
              'anchor_task': ANCHOR_TASK, 'anchor_steps': args.anchor_steps}
    result = {'schema_version': 1, 'scope': SCOPE + '_engineering',
              'formal_training_started': False, 'inputs': inputs,
              'contract_sha256': object_sha(CONTRACT), 'single_intervention_diff':
                  {key: value for key, value in single_intervention_diff().items()},
              'cpu_checks': checks, 'cpu_pass': all(item['pass'] for item in checks)}
    import torch
    if torch.cuda.is_available():
        gpu = gpu_checks(weights=args.weights, prepared=args.prepared, cache_root=args.cache,
                         external_encoder=args.external_encoder,
                         reference_head=args.reference_head, images_root=args.images_root,
                         v2_steps_csv=args.v2_steps_csv, out_dir=out,
                         anchor_steps=args.anchor_steps, limit=args.limit)
        result['gpu'] = gpu
        result['pass'] = result['cpu_pass'] and gpu['pass']
    else:
        result['gpu'] = None
        result['pass'] = result['cpu_pass']
    write(out / 'engineering_receipt_20261011.json', result)
    return result
