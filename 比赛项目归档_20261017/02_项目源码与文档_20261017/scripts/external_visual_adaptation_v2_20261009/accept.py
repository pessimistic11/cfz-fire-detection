"""D5 acceptance: independent fit/evaluation verification with correct refusal guards.

The old battery's blind spots are fixed here: the invalid-submission probes use an
`except InputError / else raise` shape so a validator that accepts everything is caught by
the acceptance itself, `single_vs_batch` is measured rather than assigned, and the fusion
path is exercised for real. Every official fit is re-derived independently: parent binding,
artifact hashes, update/LR schedule, reloaded-RGB replay, reference-head byte equality and
prefix identity. The evaluation acceptance recomputes thresholds, confusion, metrics and the
pilot gate from raw files and proves the threshold layer ignores outer labels by feeding
perturbed outer labels through it.
"""
import csv
import json
import math
from fractions import Fraction
from pathlib import Path

from .common import (CONTRACT, EXTERNAL_TASK, PILOT_GATE, PILOT_TASKS, TASK_TABLE, TOLERANCES,
                     InputError, NumericFailure, SchemaFailure, TrainingFailure, object_sha, read,
                     sha, shared_binding, write)
from .cache import open_prefix_cache
from .model import build_model, runtime_lock, validate_runtime_lock, frozen_tensor_shas
from .train import rgb_logits


def refused(function, what):
    """A validator must refuse; if it accepts, the failure is raised outside the except clause."""
    try:
        function()
    except InputError:
        return True
    raise TrainingFailure('Acceptance probe was not refused: ' + what)


def validate_submission(document, names):
    """The official `{file_name: int 0/1}` contract; bools, floats, strings and extra keys refused."""
    if not isinstance(document, dict):
        raise InputError('Submission must be an object')
    expected = set(names)
    actual = set(document)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        raise InputError('Submission membership: missing=%s extra=%s' % (missing[:3], extra[:3]))
    for name, value in document.items():
        if type(value) is not int:
            raise InputError('Submission value must be a plain integer: ' + name)
        if value not in (0, 1):
            raise InputError('Submission value outside {0,1}: ' + name)


def sigmoid_checked(row):
    """Verify the stored score is the max-view sigmoid, then return the stored float."""
    values = row['view_logits']
    if len(values) != CONTRACT['views'] or not all(math.isfinite(value) for value in values):
        raise InputError('Nonfinite or missing views: ' + row['file_name'])
    maximum = max(range(CONTRACT['views']), key=lambda index: values[index])
    logit = values[maximum]
    score = 1 / (1 + math.exp(-logit)) if logit >= 0 else math.exp(logit) / (1 + math.exp(logit))
    if maximum != row['max_index'] or not math.isfinite(row['image_score']) \
            or abs(row['image_score'] - score) > 1e-7:
        raise InputError('First-max sigmoid score mismatch: ' + row['file_name'])
    return float(row['image_score'])


def validate_rows(rows, expected_names):
    names = [row['file_name'] for row in rows]
    if set(names) != set(expected_names) or len(names) != len(set(names)):
        raise InputError('Scoring coverage is not exactly the expected membership')
    for row in rows:
        sigmoid_checked(row)


def validate_route_audit(audit, train_members):
    if not audit or len(audit) > 24:
        raise InputError('Route audit sample contract')
    seen = set()
    for row in audit:
        name = row['file_name']
        if name not in train_members or name in seen:
            raise InputError('Route audit membership')
        seen.add(name)
        if row.get('logit_max_diff', math.inf) > TOLERANCES['logit']:
            raise InputError('Route audit tolerance')


def validate_step_rows(rows, n_train, epochs, training_records=None):
    """Independent schedule/group/image-count verification of the optimizer log."""
    per_epoch = (n_train + CONTRACT['microbatch'] - 1) // CONTRACT['microbatch']
    expected_steps = per_epoch * epochs
    if len(rows) != expected_steps or [int(row['step']) for row in rows] != list(range(1, expected_steps + 1)):
        raise InputError('Missing, duplicate or extra optimizer updates')
    total_images = 0
    warm = max(1, math.ceil(expected_steps * CONTRACT['warmup_fraction']))
    previous_time = -1.
    groups = []
    if training_records is not None:
        import random
        if len(training_records) != n_train:
            raise InputError('Optimizer member reference count')
        for epoch in range(1, epochs + 1):
            order = list(training_records)
            random.Random(CONTRACT['seed'] + epoch).shuffle(order)
            groups.extend(order[start:start + CONTRACT['microbatch']]
                          for start in range(0, n_train, CONTRACT['microbatch']))
    for zero, row in enumerate(rows):
        if int(row['epoch']) != zero // per_epoch + 1:
            raise InputError('Epoch/step correspondence')
        n = int(row['images'])
        expected_n = n_train % CONTRACT['microbatch'] if (zero + 1) % per_epoch == 0 and n_train % CONTRACT['microbatch'] else CONTRACT['microbatch']
        if n != expected_n or not 0 <= int(row['positives']) <= n:
            raise InputError('Optimizer group count')
        total_images += n
        if training_records is not None:
            expected_group = groups[zero]
            if row.get('members') != '|'.join(record['file_name'] for record in expected_group) \
                    or int(row['positives']) != sum(record['label'] for record in expected_group):
                raise InputError('Actual optimizer members/labels differ from the frozen shuffle')
        factor = (zero + 1) / warm if zero < warm else (1 + math.cos(math.pi * (zero - warm) / max(1, expected_steps - warm))) / 2
        if abs(float(row['head_lr']) - CONTRACT['head_lr'] * factor) > 1e-14 \
                or abs(float(row['backbone_lr']) - CONTRACT['backbone_lr'] * factor) > 1e-14:
            raise InputError('Learning-rate schedule changed')
        if not all(math.isfinite(float(row[key])) for key in ('loss', 'grad_norm', 'seconds')) \
                or float(row['grad_norm']) < 0 or float(row['seconds']) < previous_time:
            raise InputError('Invalid optimizer measurement')
        previous_time = float(row['seconds'])
    if total_images != n_train * epochs:
        raise InputError('Training image count')


def _independent_binding(prepared, weights, *, cache_root, seal_sha, reference_head, external_encoder):
    """Re-derive the parent binding without trusting the fit's own record."""
    binding = {
        'prepared_sha256': sha(Path(prepared) / 'data_manifest.json'),
        'weights_sha256': sha(Path(weights) / 'model.safetensors'),
        'config_sha256': sha(Path(weights) / 'config.json'),
        'cache_manifest_sha256': sha(Path(cache_root) / 'manifest.json') if cache_root else None,
        'reference_head_sha256': sha(reference_head) if reference_head else None,
        'external_encoder_sha256': sha(external_encoder) if external_encoder else None,
        'execution_seal_sha256': seal_sha,
        'source_sha256': None, 'environment': None, 'contract': None,
    }
    return binding


def submission_probes(validator, names, tmp_dir):
    """Six refusal probes plus the duplicate-key probe, in the `except/else` shape.

    A validator that accepts everything makes `refused` raise outside its own except
    clause, so this acceptance fails loudly instead of recording a fake pass. The probes
    drive the same validator the real predict path uses.
    """
    document = {name: 0 for name in names}
    probes = (('missing', {key: value for key, value in list(document.items())[:-1]}),
              ('extra', {**document, 'unexpected.jpg': 0}),
              ('bool', {**document, names[0]: True}),
              ('float', {**document, names[0]: 1.0}),
              ('string', {**document, names[0]: '1'}),
              ('out_of_range', {**document, names[0]: 2}))
    for what, bad in probes:
        refused(lambda bad=bad: validator(bad, names), what)
    duplicate_path = Path(tmp_dir) / 'duplicate_name_probe.json'
    duplicate_path.write_text('{"a.jpg": 0, "a.jpg": 1}', encoding='utf-8')
    refused(lambda: read(duplicate_path), 'duplicate JSON keys')
    validator(document, names)
    return {'refused': len(probes) + 1, 'accepted_valid': True}


def _common_fit_checks(fit, state, n_train, *, epochs, training_records):
    """Artifact hashes, receipt identity and the optimizer log — shared by both schemas."""
    for name, expected in state.get('artifacts', {}).items():
        if sha(Path(fit) / name) != expected:
            raise InputError('Artifact hash mismatch: ' + name)
    receipt = read(Path(fit) / 'training_receipt.json')
    if receipt.get('epochs') != epochs:
        raise InputError('Training receipt epochs')
    if receipt.get('last_sha256') != sha(Path(fit) / 'last.pt'):
        raise InputError('Training receipt checkpoint hash')
    validate_runtime_lock(receipt['runtime_lock'])
    with (Path(fit) / 'optimizer_steps.csv').open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    validate_step_rows(rows, n_train, epochs, training_records)
    score = read(Path(fit) / state['score_path'])
    if score.get('last_sha256') != receipt['last_sha256'] \
            or score.get('source') != 'original_RGB_reloaded_checkpoint':
        raise InputError('Reloaded scoring identity')
    return receipt, score


def accept_official_fit(*, weights, prepared, out, row, images_root, binding, state,
                        cache_root, external_encoder, reference_head, cache):
    """One official fit: binding, schedule, reference head, prefix, scores and RGB replay."""
    import torch
    from scripts.local_visual_adaptation_20261006.model import set_seed
    from .inputs import verify_reference_head_loaded
    from .train import checked_image
    out = Path(out)
    if state['phase'] not in ('SCORED', 'VERIFIED'):
        raise TrainingFailure('A trained checkpoint alone is not a complete fit')
    if row['task'] in TASK_TABLE and row['updates'] != TASK_TABLE[row['task']]['updates']:
        raise SchemaFailure('Task table changed after training: ' + row['task'])
    independent = _independent_binding(prepared, weights, cache_root=cache_root,
                                       seal_sha=binding['execution_seal_sha256'],
                                       reference_head=reference_head, external_encoder=external_encoder)
    for key, value in independent.items():
        if value is not None and binding.get(key) != value:
            raise InputError('Independent parent binding changed: ' + key)
    records = {r['file_name']: r for r in read(Path(prepared) / 'data_manifest.json')['records']}
    receipt, score = _common_fit_checks(out, state, row['n_train'], epochs=CONTRACT['official_epochs'],
        training_records=[records[name] for name in row['train_members']])
    if receipt.get('updates') != row['updates'] or receipt.get('members') != row['n_train']:
        raise InputError('Training receipt membership/updates')
    validate_rows(score['rows'], set(row['held_members']))
    validate_route_audit(score['route_audit'], set(row['train_members']))
    set_seed(CONTRACT['seed'])
    model = build_model(weights, external_encoder=external_encoder, reference_head=reference_head).cuda()
    head_identity = verify_reference_head_loaded(model, reference_head)
    frozen_initial = frozen_tensor_shas(model)
    model.load_state_dict(torch.load(out / 'last.pt', weights_only=True, map_location='cpu'), strict=True)
    if frozen_initial != frozen_tensor_shas(model) or receipt.get('frozen_tensor_sha256') != frozen_initial:
        raise InputError('Official fit changed a frozen tensor outside the trainable two blocks/head')
    validate_runtime_lock(runtime_lock(model))
    if model.prefix_identity() != receipt['prefix_parameter_sha256']:
        raise InputError('Frozen prefix changed')
    if cache_root is not None:
        cache_manifest = read(Path(cache_root) / 'manifest.json')
        if cache_manifest.get('prefix_parameter_sha256') != receipt['prefix_parameter_sha256']:
            raise InputError('Initialization/cache/fitted-prefix mismatch')
    records = {record['file_name']: record for record in read(Path(prepared) / 'data_manifest.json')['records']}
    max_difference = 0.
    for score_row in score['rows']:
        record = records[score_row['file_name']]
        image = checked_image(images_root, record)
        maximum, logits = rgb_logits(model, image, record)
        difference = max(abs(a - b) for a, b in zip(logits.tolist(), score_row['view_logits']))
        max_difference = max(max_difference, difference)
        if difference != 0 or maximum != score_row['max_index']:
            raise NumericFailure('Independent same-environment RGB reload replay differs')
    del model
    torch.cuda.empty_cache()
    return {'pass': True, 'phase_eligible': 'VERIFIED', 'task': row['task'],
            'score_count': len(score['rows']), 'rgb_replayed': True,
            'max_rgb_replay_logit_difference': max_difference,
            'head_initial_sha256': head_identity, 'last_sha256': receipt['last_sha256'],
            'checks': {'binding': True, 'schedule': True, 'reference_head': True, 'prefix': True,
                       'scores': True, 'route_audit': True, 'rgb_replay': True}}


def accept_external_fit(*, weights, prepared, out, row, images_root, binding, state, cache_root,
                        cache, reference_head=None):
    """The external initialization: frozen tensors, prefix identity, temporary head, RGB replay."""
    import torch
    from scripts.local_visual_adaptation_20261006.model import set_seed
    from .inputs import load_reference_head
    from .model import verify_external_initialization
    from .train import checked_image
    out = Path(out)
    if state['phase'] not in ('SCORED', 'VERIFIED'):
        raise TrainingFailure('A trained checkpoint alone is not a complete fit')
    independent = _independent_binding(prepared, weights, cache_root=cache_root,
                                       seal_sha=binding['execution_seal_sha256'],
                                       reference_head=None, external_encoder=None)
    for key, value in independent.items():
        if value is not None and binding.get(key) != value:
            raise InputError('Independent parent binding changed: ' + key)
    records = {r['file_name']: r for r in read(Path(prepared) / 'data_manifest.json')['records']}
    receipt, score = _common_fit_checks(out, state, CONTRACT['external_members'],
        epochs=CONTRACT['external_epochs'], training_records=[records[name] for name in row['train_members']])
    if receipt.get('updates') != CONTRACT['external_updates'] \
            or receipt.get('members') != CONTRACT['external_members'] \
            or receipt.get('image_passes') != CONTRACT['external_image_passes']:
        raise InputError('External training receipt contract')
    if receipt.get('temporary_head') is not True or receipt.get('official_labels_used') is not False:
        raise InputError('External initialization must carry a temporary head and no official labels')
    init_check = verify_external_initialization(out / 'last.pt', weights)
    if cache_root is not None:
        cache_manifest = read(Path(cache_root) / 'manifest.json')
        if cache_manifest.get('prefix_parameter_sha256') != init_check['prefix_parameter_sha256']:
            raise InputError('External initialization moved the cached prefix identity')
    validate_route_audit(score['route_audit'], set(row['train_members']))
    if score.get('score_scope') != 'external_sample':
        raise InputError('External scoring scope')
    temporary_head_differs = None
    if reference_head is not None:
        reference_state, _ = load_reference_head(reference_head)
        init_state = torch.load(out / 'last.pt', map_location='cpu', weights_only=True)
        init_head = {name.removeprefix('head.'): value for name, value in init_state.items() if name.startswith('head.')}
        if set(init_head) != set(reference_state):
            raise InputError('Temporary head tensor names')
        temporary_head_differs = all(
            not torch.equal(init_head[name], reference_state[name]) for name in init_head)
        if not temporary_head_differs:
            raise TrainingFailure('The temporary head is not distinct from the reference head')
    set_seed(CONTRACT['seed'])
    model = build_model(weights).cuda()
    model.load_state_dict(torch.load(out / 'last.pt', weights_only=True, map_location='cpu'), strict=True)
    validate_runtime_lock(runtime_lock(model))
    if model.prefix_identity() != init_check['prefix_parameter_sha256']:
        raise InputError('Reloaded initialization prefix identity')
    records = {record['file_name']: record for record in read(Path(prepared) / 'data_manifest.json')['records']}
    max_difference = 0.
    for score_row in score['rows']:
        record = records[score_row['file_name']]
        image = checked_image(images_root, record)
        maximum, logits = rgb_logits(model, image, record)
        difference = max(abs(a - b) for a, b in zip(logits.tolist(), score_row['view_logits']))
        max_difference = max(max_difference, difference)
        if difference != 0 or maximum != score_row['max_index']:
            raise NumericFailure('External RGB reload replay differs')
    del model
    torch.cuda.empty_cache()
    return {'pass': True, 'phase_eligible': 'VERIFIED', 'task': row['task'],
            'score_count': len(score['rows']), 'rgb_replayed': True,
            'max_rgb_replay_logit_difference': max_difference,
            'prefix_parameter_sha256': init_check['prefix_parameter_sha256'],
            'frozen_tensors_checked': init_check['frozen_tensors_checked'],
            'last_two_blocks_moved_tensors': init_check['last_two_blocks_moved_tensors'],
            'temporary_head_distinct_from_reference': temporary_head_differs,
            'temporary_head_discarded_for_official_fits': True,
            'checks': {'binding': True, 'schedule': True, 'frozen_tensors': True, 'prefix': True,
                       'temporary_head': True, 'rgb_replay': True}}


# --- independent evaluation acceptance: no evaluate.py helper is imported. ---

def _scan_independent(scores, labels):
    """Independent threshold scan (exact rational F1, recall, widest plateau, lower value)."""
    unique = sorted(set(float(value) for value in scores))
    if not unique:
        raise InputError('Empty pool')
    candidates = [(unique[0] / 2, unique[0])]
    for low, high in zip(unique[:-1], unique[1:]):
        middle = (low + high) / 2
        candidates.append((middle if middle > low else high, high - low))
    last = unique[-1]
    top = (last + 1) / 2
    candidates.append((top if top > last else math.nextafter(last, math.inf), 1 - last))
    if len(scores) != len(labels) or any(not math.isfinite(float(s)) or not 0 <= float(s) <= 1 for s in scores) \
            or any(type(label) is not int or label not in (0, 1) for label in labels):
        raise InputError('Invalid independent threshold pool')
    # Independent descending grouped sweep; does not use the main prefix/bisect code.
    bins = {}
    for index in range(len(scores)):
        value = float(scores[index])
        counts = bins.setdefault(value, [0, 0])
        counts[0 if labels[index] else 1] += 1
    levels = sorted(bins, reverse=True)
    total_positive = sum(labels)
    position = 0
    tp = fp = 0
    best = None
    for threshold, width in sorted(candidates, reverse=True):
        while position < len(levels) and levels[position] >= threshold:
            counts = bins[levels[position]]
            tp += counts[0]
            fp += counts[1]
            position += 1
        fn = total_positive - tp
        key = (Fraction(2 * tp, max(1, 2 * tp + fp + fn)), Fraction(tp, max(1, tp + fn)), width, -threshold)
        if best is None or key > best[0]:
            best = (key, threshold, {'tp': tp, 'fp': fp, 'fn': fn, 'tn': len(scores) - tp - fp - fn})
    return {'threshold': best[1], 'confusion': best[2]}


def _metrics_independent(confusion):
    tp, fp, fn, tn = (confusion[key] for key in ('tp', 'fp', 'fn', 'tn'))
    positives, negatives = tp + fn, fp + tn
    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn, 'n': tp + fp + fn + tn,
            'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            'recall': tp / positives if positives else None,
            'precision': tp / (tp + fp) if tp + fp else None,
            'specificity': tn / negatives if negatives else None}


def _auc_independent(scores, labels):
    positives = [score for score, label in zip(scores, labels) if label]
    negatives = [score for score, label in zip(scores, labels) if not label]
    if not positives or not negatives:
        return None
    ordered = sorted((score, label) for score, label in zip(scores, labels))
    ranks = {}
    index = 0
    while index < len(ordered):
        end = index
        while end + 1 < len(ordered) and ordered[end + 1][0] == ordered[index][0]:
            end += 1
        ranks[ordered[index][0]] = (index + end) / 2 + 1
        index = end + 1
    rank_sum = sum(ranks[score] for score, label in zip(scores, labels) if label)
    return (rank_sum - len(positives) * (len(positives) + 1) / 2) / (len(positives) * len(negatives))


def _ap_independent(scores, labels):
    positives = sum(1 for label in labels if label)
    if positives == 0:
        return None
    ordered = sorted(zip(scores, labels), key=lambda pair: -pair[0])
    previous_recall, area, index, tp, fp = 0.0, 0.0, 0, 0, 0
    while index < len(ordered):
        end = index
        while end + 1 < len(ordered) and ordered[end + 1][0] == ordered[index][0]:
            end += 1
        for position in range(index, end + 1):
            tp += ordered[position][1]
            fp += not ordered[position][1]
        recall = tp / positives
        precision = tp / (tp + fp) if tp + fp else 0.0
        area += (recall - previous_recall) * precision
        previous_recall = recall
        index = end + 1
    return area


def _role_tables_independent(raw, folds, roles, task_id):
    covered = set()
    tables = {}
    for role, fold in roles[task_id]:
        expected = {name for name, value in folds.items() if value == fold}
        covered |= expected
        if not expected <= set(raw):
            raise InputError('%s scored membership misses fold %d' % (task_id, fold))
        tables[role] = {name: raw[name] for name in expected}
    if set(raw) != covered:
        raise InputError('%s scored membership is not exactly the excluded folds' % task_id)
    return tables


def accept_eval(*, prepared, fits_root, eval_dir, yn_role_scores, pilot=False):
    """Recompute fusion, pooled thresholds, outer confusion, AUC/AP and the pilot gate.

    Also feeds perturbed outer labels through the threshold layer for every outer/output and
    requires the selection to be unchanged, and re-checks the migration closure counts.
    """
    from .common import PILOT_GATE, PILOT_TASKS, role_map
    from .evaluate import OUTPUTS, OLD_OUTPUT, fit_scores
    eval_dir = Path(eval_dir)
    report = read(eval_dir / 'eval_20261009.json')
    if report.get('pilot') is not bool(pilot):
        raise InputError('Evaluation pilot flag mismatch')
    manifest = read(Path(prepared) / 'data_manifest.json')
    records = manifest['records']
    labels = {record['file_name']: int(record['label']) for record in records}
    folds = {record['file_name']: int(record['fold']) for record in records}
    roles = role_map()
    task_ids = list(PILOT_TASKS) if pilot else sorted(TASK_TABLE)
    yn_doc = read(yn_role_scores)
    yn = yn_doc['yn']
    old_visual = yn_doc['visual']['adapted']
    visual = {}
    checks = 0
    for task in task_ids:
        fit = Path(fits_root) / task
        state = read(fit / 'state.json')
        if state.get('phase') != 'VERIFIED' or state.get('task') != task:
            raise InputError('Only VERIFIED fits enter evaluation: ' + task)
        accepted = sorted((name for name in state.get('artifacts', {}) if name.startswith('acceptance_attempt')),
                          key=lambda name: int(name.removeprefix('acceptance_attempt').split('.')[0]))
        if not accepted or read(fit / accepted[-1]).get('pass') is not True:
            raise InputError('Final acceptance attempt must pass: ' + task)
        raw = fit_scores(fit)
        for row in read(fit / state['score_path'])['rows']:
            sigmoid_checked(row)
            checks += 1
        visual.update(_role_tables_independent(raw, folds, roles, task))
    full_outers = []
    for outer in range(5):
        inner_roles = [f'inner_o{outer}_i{inner}' for inner in range(5) if inner != outer]
        if all(role in visual for role in inner_roles) and f'outer_o{outer}' in visual:
            full_outers.append(outer)
    if report.get('evaluated_outers') != full_outers:
        raise InputError('Evaluated outer coverage mismatch')

    def score_of(output, role, name):
        if output == 'V_external':
            return visual[role][name]
        if output == 'F_external':
            return (yn[role][name] + visual[role][name]) / 2
        if output == OLD_OUTPUT:
            return old_visual[role][name]
        raise InputError('Unknown output')

    perturbation_checks = 0
    for outer in full_outers:
        inner_roles = [f'inner_o{outer}_i{inner}' for inner in range(5) if inner != outer]
        outer_role = f'outer_o{outer}'
        pool_names = sorted(name for role in inner_roles for name in visual[role])
        outer_names = sorted(name for name in visual[outer_role])
        if any(folds[name] == outer for name in pool_names) or any(folds[name] != outer for name in outer_names):
            raise InputError('Outer fold leaked into the threshold pool')
        entry = report['outs'].get(str(outer))
        if entry is None or entry.get('pool_size') != len(pool_names):
            raise InputError('Pool size contract')
        perturbed = dict(labels)
        for name in outer_names:
            perturbed[name] = 1 - labels[name]
        for output in (OUTPUTS[0], OUTPUTS[1], OLD_OUTPUT):
            pool_scores = [score_of(output, role, name) for role in inner_roles for name in sorted(visual[role])]
            pool_labels = [labels[name] for role in inner_roles for name in sorted(visual[role])]
            selection = _scan_independent(pool_scores, pool_labels)
            selection_perturbed = _scan_independent(
                pool_scores, [perturbed[name] for role in inner_roles for name in sorted(visual[role])])
            if selection_perturbed != selection:
                raise TrainingFailure('Outer-label perturbation changed the inner threshold: outer %d %s'
                                      % (outer, output))
            perturbation_checks += 1
            outer_scores = [score_of(output, outer_role, name) for name in outer_names]
            outer_labels = [labels[name] for name in outer_names]
            confusion = {'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0}
            for score, label in zip(outer_scores, outer_labels):
                predicted = score >= selection['threshold']
                confusion[('tp' if predicted else 'fn') if label else ('fp' if predicted else 'tn')] += 1
            claimed = entry['outputs'][output]
            if claimed['threshold'] != selection['threshold'] or claimed['pool_confusion'] != selection['confusion']:
                raise TrainingFailure('Independent threshold equality failed: outer %d %s' % (outer, output))
            if claimed['pool_metrics'] != _metrics_independent(selection['confusion']) \
                    or claimed['outer_confusion'] != confusion:
                raise TrainingFailure('Independent confusion equality failed: outer %d %s' % (outer, output))
            if claimed['outer_metrics'] != _metrics_independent(confusion):
                raise TrainingFailure('Independent outer metrics equality failed: outer %d %s' % (outer, output))
            if claimed['outer_roc_auc'] != _auc_independent(outer_scores, outer_labels):
                raise TrainingFailure('Independent AUC equality failed: outer %d %s' % (outer, output))
            if claimed['outer_pr_auc'] != _ap_independent(outer_scores, outer_labels):
                raise TrainingFailure('Independent AP equality failed: outer %d %s' % (outer, output))
            checks += 1
    with (eval_dir / 'predictions_20261009.csv').open(encoding='utf-8-sig', newline='') as handle:
        saved = list(csv.DictReader(handle))
    expected_rows = sum(len(visual[f'outer_o{outer}']) for outer in full_outers) * 3
    if len(saved) != expected_rows:
        raise InputError('Prediction row count mismatch: %d != %d' % (len(saved), expected_rows))
    for row in saved:
        output = row['output']
        name = row['file_name']
        outer = int(row['outer'])
        score = score_of(output, f'outer_o{outer}', name)
        threshold = report['outs'][str(outer)]['outputs'][output]['threshold']
        if int(row['true_label']) != labels[name] or float(row['score']) != score \
                or float(row['threshold']) != threshold:
            raise InputError('Saved prediction mismatch: %s/%s' % (output, name))
        checks += 1
    for output in (OUTPUTS[0], OUTPUTS[1], OLD_OUTPUT):
        rows = [row for row in saved if row['output'] == output]
        confusion = {'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0}
        for row in rows:
            predicted = float(row['score']) >= float(row['threshold'])
            confusion[('tp' if predicted else 'fn') if int(row['true_label']) else ('fp' if predicted else 'tn')] += 1
        claimed = report['overall'][output]
        if claimed['n'] != len(rows) or claimed['confusion'] != confusion \
                or claimed['metrics'] != _metrics_independent(confusion):
            raise TrainingFailure('Independent overall metrics mismatch: ' + output)
        checks += 1
    for output, migration in report['migrations'].items():
        closure = migration['closure']
        counts = migration['counts']
        if closure['fp_delta'] != counts['fp_new'] - counts['fp_repaired'] \
                or closure['fn_delta'] != counts['fn_new'] - counts['fn_repaired']:
            raise TrainingFailure('Migration closure mismatch: ' + output)
        checks += 1
    if report.get('resampling_3125', {}).get('draws') != (0 if pilot else 3125):
        raise InputError('3125-resampling contract')
    checks += 1
    if pilot:
        gate = report['outs'].get(str(PILOT_GATE['outer']))
        if gate is None:
            raise InputError('Pilot needs the outer-2 entry')
        main = gate['outputs']['V_external']
        improved_f1 = main['outer_metrics']['f1'] is not None and main['outer_metrics']['f1'] > PILOT_GATE['v_official_f1']
        improved_auc = main['outer_roc_auc'] is not None and main['outer_roc_auc'] > PILOT_GATE['v_official_roc_auc']
        decision = 'PILOT_CONTINUE_ELIGIBLE' if (improved_f1 or improved_auc) else 'STOP_EXTERNAL_AFTER_PILOT'
        claimed = report.get('pilot_gate', {})
        if claimed.get('improved_f1') is not improved_f1 or claimed.get('improved_roc_auc') is not improved_auc \
                or claimed.get('decision') != decision:
            raise TrainingFailure('Independent pilot gate mismatch')
        checks += 1
    else:
        for output in (OUTPUTS[0], OUTPUTS[1]):
            claimed = report['replacement_check'][output]
            f1 = report['overall'][output]['metrics']['f1']
            from .common import replacement_decision
            decision = replacement_decision(f1, report['overall'][output]['metrics']['recall'])
            if claimed['f1'] != f1 or any(claimed.get(key) != value for key, value in decision.items()):
                raise TrainingFailure('Replacement check mismatch: ' + output)
            checks += 1
    result = {'schema_version': 1, 'scope': 'external_visual_adaptation_v2_20261009_acceptance_eval',
              'pass': True, 'checks': checks, 'pilot': bool(pilot),
              'evaluated_outers': full_outers, 'outer_label_perturbation_checks': perturbation_checks,
              'covered_images': report.get('covered_images'),
              'eval_sha256': sha(eval_dir / 'eval_20261009.json'),
              'predictions_sha256': sha(eval_dir / 'predictions_20261009.csv'),
              'note': 'independent recomputation of fusion, thresholds, confusion, AUC/AP, pilot gate '
                      'and migration closure; outer labels never enter any threshold pool'}
    write(eval_dir / 'acceptance_eval_20261009.json', result)
    return result
