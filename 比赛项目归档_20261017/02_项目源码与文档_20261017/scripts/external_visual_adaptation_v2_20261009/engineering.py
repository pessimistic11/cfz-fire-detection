"""D engineering gate (GPU): original-RGB route vs prefix-cache route, item by item.

The sample identity is fixed before any candidate score exists: official positives and
negatives, small fire, landscape/portrait, different sources, plus external fire, pure
smoke, background and multi-box mixed images. For every sample the 21 view logits and the
argmax must agree (logit 1e-4, argmax exactly); one real eight-image update is run on both
routes and the group loss, all trainable gradients and the post-update parameters must agree
(loss 1e-5, parameter 1e-6); the updated model is saved, reloaded and re-scored. The
engineering update is stored separately and never becomes the formal initialization.
"""
import random
import time
from pathlib import Path

from .common import (CONTRACT, TOLERANCES, InputError, NumericFailure, now_utc, object_sha, read,
                     sha, write)
from .cache import open_prefix_cache, extract_prefix
from .model import build_model, optimizer, runtime_lock, validate_runtime_lock
from .numerics import (compare_argmax, compare_loss, compare_reload_score, compare_state_dicts,
                       compare_view_logits, speedup_report)


def engineering_sample(records, *, limit=24):
    """Deterministic facet coverage fixed before any candidate score exists (plan §7.3).

    Guaranteed facets, first member of each (file-name order): multi-fire-box positive,
    mixed fire+smoke positive (external namespace), background negative, pure-smoke negative
    (external namespace), smallest-fire positive, portrait and landscape members, plus one
    positive and one negative; remaining slots fill by the frozen-seed shuffle.
    """
    ordered = sorted(records, key=lambda record: record['file_name'])
    positives = [record for record in ordered if record['label'] == 1]
    negatives = [record for record in ordered if record['label'] == 0]
    facets = [
        [record for record in positives if len(record['rois']) >= 2],
        [record for record in positives if record.get('smoke_boxes')],
        [record for record in negatives if record.get('visual_category') == 'background'],
        [record for record in negatives if record.get('visual_category') == 'smoke'],
        sorted(positives, key=lambda record: sum(
            roi['official_bbox'][2] * roi['official_bbox'][3] for roi in record['rois']))[:1],
        [record for record in ordered if record['height'] > record['width']],
        [record for record in ordered if record['width'] >= record['height']],
        positives[:1],
        negatives[:1],
    ]
    for family in sorted({record.get('source_family') for record in ordered} - {None}):
        facets.append([record for record in ordered if record.get('source_family') == family][:1])
    chosen, seen = [], set()

    def take(record):
        if record['file_name'] not in seen and len(chosen) < limit:
            seen.add(record['file_name'])
            chosen.append(record)

    for group in facets:
        if group:
            take(group[0])
    rng = random.Random(CONTRACT['seed'])
    for label in (1, 0):
        group = [record for record in ordered if record['label'] == label]
        rng.shuffle(group)
        for record in group:
            take(record)
    return chosen[:limit]


def run(args):
    """The real gate; a mismatch stops and preserves the site instead of tolerating drift."""
    import torch
    from scripts.local_visual_adaptation_20261006.model import set_seed
    from .train import checked_image, group_loss, rgb_logits, update
    out = Path(args.out)
    if out.exists():
        raise InputError('Preserve the existing engineering attempt: ' + str(out))
    prepared = Path(args.prepared)
    records = read(prepared / 'data_manifest.json')['records']
    sample = engineering_sample(records)
    cache_records = records
    if not Path(args.cache).exists():
        cache_records = sample
        extract_prefix(sample, args.images_root, args.weights, args.cache,
            namespace=args.namespace, prepared_sha256=sha(prepared / 'data_manifest.json'))
    elif read(Path(args.cache) / 'manifest.json').get('engineering_sample_only'):
        cache_records = sample
    # Sample extraction is explicitly distinct from the complete formal cache.
    if len(cache_records) != len(records):
        cache_manifest = read(Path(args.cache) / 'manifest.json')
        cache_manifest['engineering_sample_only'] = True
        write(Path(args.cache) / 'manifest.json', cache_manifest, replace=True)
    reader, receipt = open_prefix_cache(args.cache, prepared, args.weights, cache_records,
                                        namespace=args.namespace, verify_all=True)
    out.mkdir(parents=True)
    set_seed(CONTRACT['seed'])
    model_raw = build_model(args.weights, external_encoder=getattr(args, 'external_encoder', None),
                            reference_head=getattr(args, 'reference_head', None)).cuda()
    set_seed(CONTRACT['seed'])
    model_cache = build_model(args.weights, external_encoder=getattr(args, 'external_encoder', None),
                              reference_head=getattr(args, 'reference_head', None)).cuda()
    lock = runtime_lock(model_raw)
    validate_runtime_lock(lock)
    old_anchor_check = replay_anchors(args, records) if getattr(args, 'anchors', None) else None
    rows = []
    for record in sample:
        image = checked_image(args.images_root, record)
        picked_raw, z_raw = rgb_logits(model_raw, image, record)
        picked_cache, z_cache = reader.selection(model_raw, record)
        difference = compare_view_logits(z_raw.tolist(), z_cache.tolist(),
                                         what='selection:' + record['file_name'])
        compare_argmax(picked_raw, picked_cache, what='selection:' + record['file_name'])
        rows.append({'file_name': record['file_name'], 'label': record['label'],
                     'max_index': picked_raw, 'logit_max_diff': difference})
    group = sample[:CONTRACT['microbatch']]
    opt_raw, opt_cache = optimizer(model_raw), optimizer(model_cache)
    loss_raw, norm_raw, _ = update(model_raw, opt_raw, group, 1, args.images_root, None,
                                  capture_gradients=True)
    loss_cache, norm_cache, _ = update(model_cache, opt_cache, group, 1, args.images_root, reader,
                                    capture_gradients=True)
    loss_difference = compare_loss(loss_raw, loss_cache, what='group_loss')
    gradient_difference = compare_state_dicts(model_raw._engineering_gradients,
        model_cache._engineering_gradients, what='unclipped_gradient')
    state_raw = {name: value.detach().cpu() for name, value in model_raw.state_dict().items()}
    state_cache = {name: value.detach().cpu() for name, value in model_cache.state_dict().items()}
    parameter_difference = compare_state_dicts(state_raw, state_cache, what='updated_parameter')
    torch.save(state_cache, out / 'engineering_model_20261009.pt')
    reloaded = build_model(args.weights, external_encoder=getattr(args, 'external_encoder', None),
                           reference_head=getattr(args, 'reference_head', None)).cuda()
    reloaded.load_state_dict(torch.load(out / 'engineering_model_20261009.pt', weights_only=True,
                                        map_location='cpu'), strict=True)
    reload_differences = []
    for record in sample[:4]:
        image = checked_image(args.images_root, record)
        _, z_a = rgb_logits(model_cache, image, record)
        _, z_b = rgb_logits(reloaded, image, record)
        reload_differences.append(compare_reload_score(float(z_a.max()), float(z_b.max()),
                                                       what='reload:' + record['file_name']))
    throughput = None
    if getattr(args, 'measure_throughput', False):
        if len(reader.items) != len(records):
            raise InputError('Serial throughput needs the complete cache, not the 24-image engineering cache')
        measurement = engineering_sample(records, limit=96)
        if len(measurement) != 96:
            raise InputError('Serial throughput requires 96 actual members')
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.perf_counter()
        for start in range(0, 96, 8):
            update(model_cache, opt_cache, measurement[start:start + 8], 1, args.images_root, reader)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        throughput = {'pass': True, 'path': 'serial_cached_selection_RGB_gradients_and_ROI',
            'members': [record['file_name'] for record in measurement], 'images': 96, 'updates': 12,
            'positives': sum(record['label'] for record in measurement),
            'seconds': elapsed, 'seconds_per_update': elapsed / 12,
            'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated(),
            'head_note': 'engineering-only updated model; never formal initialization'}
    del model_raw, model_cache, reloaded
    torch.cuda.empty_cache()
    result = {'schema_version': 1, 'scope': 'external_visual_adaptation_v2_20261009_engineering',
              'pass': True, 'namespace': args.namespace, 'samples': len(sample),
              'prefix_receipt_sha256': object_sha(receipt), 'rows': rows,
              'selection_max_logit_diff': max(row['logit_max_diff'] for row in rows),
              'group_loss_difference': loss_difference,
              'updated_parameter_max_difference': parameter_difference,
              'unclipped_gradient_max_difference': gradient_difference,
              'reload_score_max_difference': max(reload_differences) if reload_differences else 0.0,
              'runtime_lock': lock, 'tolerances': dict(TOLERANCES),
              'old_anchor_check': old_anchor_check, 'throughput': throughput,
              'engineering_model_note': 'stored separately; never the formal initialization',
              'formal_training_started': False, 'finished_at_utc': now_utc()}
    from .lifecycle import identity
    result.update(identity(getattr(args, 'project', None)))
    write(out / 'engineering_receipt_20261009.json', result)
    return result


def build_anchor_manifest(old_fits, prepared, role_scores, out):
    """Freeze two old D/E checkpoints and near-threshold samples without GPU execution."""
    from .evaluate import load_role_scores
    from .common import role_map
    from .accept import sigmoid_checked
    authority = load_role_scores(role_scores)['old_visual']
    records = {r['file_name']: r for r in read(Path(prepared) / 'data_manifest.json')['records']}
    anchors = []
    threshold = 0.5  # replaced below by the old outer2 training-side threshold
    from .evaluate import select_threshold
    labels = {name:r['label'] for name,r in records.items()}
    inner = [authority[f'inner_o2_i{i}'] for i in range(5) if i != 2]
    pool = {name: value for table in inner for name, value in table.items()}
    threshold = select_threshold(list(pool.values()), [labels[name] for name in pool])['threshold']
    for task in ('D02', 'E2'):
        fit = Path(old_fits) / (task + '_adapted')
        state = read(fit / 'state.json')
        if state.get('phase') != 'VERIFIED' or state.get('task') != task or state.get('arm') != 'adapted':
            raise InputError('Old anchor task identity')
        for name, digest in state['artifacts'].items():
            if sha(fit / name) != digest:
                raise InputError('Old anchor artifact changed: ' + name)
        scores = read(fit / state['score_path'])['rows']
        expected = {name:value for role,_ in role_map()[task] for name,value in authority[role].items()}
        if {r['file_name']:r['image_score'] for r in scores} != expected:
            raise InputError('Old anchor scores disagree with frozen role-score authority')
        ordered = sorted(scores, key=lambda row: (abs(row['image_score'] - threshold), row['file_name']))
        chosen = ordered[:8]
        for label in (0, 1):
            row = next(r for r in ordered if labels[r['file_name']] == label)
            if row not in chosen:
                chosen.append(row)
        for row in chosen:
            sigmoid_checked(row)
        anchors.append({'task': task, 'checkpoint_relative': (fit / 'last.pt').relative_to(old_fits).as_posix(),
            'checkpoint_sha256': state['artifacts']['last.pt'], 'threshold': threshold, 'rows': chosen})
    document = {'scope': 'external_visual_adaptation_v2_20261009_old_anchors',
        'prepared_sha256': sha(Path(prepared) / 'data_manifest.json'),
        'role_scores_sha256': sha(role_scores), 'anchors': anchors, 'formal_training_started': False}
    write(out, document)
    return document


def replay_anchors(args, records):
    import torch
    from scripts.local_visual_adaptation_20261006.model import set_seed
    from .train import checked_image, rgb_logits
    document = read(args.anchors)
    if document.get('scope') != 'external_visual_adaptation_v2_20261009_old_anchors' \
            or document['prepared_sha256'] != sha(Path(args.prepared) / 'data_manifest.json') \
            or {a['task'] for a in document['anchors']} != {'D02', 'E2'}:
        raise InputError('Old D/E anchor manifest scope/prepared/task binding')
    by_name = {record['file_name']:record for record in records}
    comparisons = []
    for anchor in document['anchors']:
        path = Path(args.anchors_root) / anchor['checkpoint_relative']
        if sha(path) != anchor['checkpoint_sha256']:
            raise InputError('Old checkpoint anchor SHA changed')
        set_seed(CONTRACT['seed'])
        model = build_model(args.weights).cuda()
        model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'), strict=True)
        validate_runtime_lock(runtime_lock(model))
        for row in anchor['rows']:
            image = checked_image(args.images_root, by_name[row['file_name']])
            picked, logits = rgb_logits(model, image, by_name[row['file_name']])
            difference = compare_view_logits(logits.tolist(), row['view_logits'], what='old-anchor')
            compare_argmax(picked, row['max_index'], what='old-anchor')
            score = float(torch.sigmoid(logits[picked]))
            if (score >= anchor['threshold']) != (row['image_score'] >= anchor['threshold']):
                raise NumericFailure('Near-threshold old anchor label changed')
            comparisons.append({'task': anchor['task'], 'file_name': row['file_name'], 'logit_difference': difference})
        del model
        torch.cuda.empty_cache()
    return {'pass': True, 'manifest_sha256': sha(args.anchors), 'rows': comparisons}


def dual_path_measurement(serial_seconds, dual_runs):
    """Serial vs dual admission: at least three dual measurements and a >=1.20 speedup."""
    if len(dual_runs) < 3:
        raise InputError('Dual-path admission needs at least three measurements')
    import math
    if not math.isfinite(serial_seconds) or serial_seconds<=0 \
            or any(not math.isfinite(seconds) or seconds<=0 for seconds in dual_runs):
        raise InputError('Dual-path durations must be positive')
    reports = [{'speedup':serial_seconds/seconds,'admitted':serial_seconds/seconds>=1.20} for seconds in dual_runs]
    return {'serial_seconds': serial_seconds, 'dual_runs': list(dual_runs),
            'speedups': [report['speedup'] for report in reports],
            'admitted': all(report['admitted'] for report in reports),
            'note': 'a failed admission falls back to the pre-defined serial path; the model '
                    'protocol never changes'}
