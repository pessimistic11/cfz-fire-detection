"""Synthetic fixtures for the v2 schemas and batteries: local interface tests only.

These documents are shaped exactly like the real artifacts (official prepared records,
external2000 prepared manifest, fit states) but they are not evidence about any real
dataset; they exist so schemas, batteries and CPU tests can run without a GPU and without
the frozen production inputs. Counts mirror the frozen facts (1100 = 864/236 over
8/82/486/187/337; 2000 = 1000/500/500 with 847 mixed fire rows, 2139 fire boxes and 1566
smoke boxes) so every census check is exercised against the real numbers.
"""
from .common import (ALLOWLIST_COUNTS, ALLOWLIST_FIRE_BOXES, ALLOWLIST_FIRE_WITH_SMOKE_BOXES,
                     ALLOWLIST_SMOKE_BOXES, ALLOWLIST_TOTAL, CONTRACT, EXTERNAL_NAMESPACE,
                     EXTERNAL_TASK, PRODUCTION_TASK, SCOPE, object_sha, updates)
from .data import EXTERNAL_PREPARED_SCOPE, FIT_SCOPE, PREFIX_RECEIPT_SCOPE
from scripts.local_visual_adaptation_20261006.data import views as fixed_views

FOLD_COUNTS = {0: 8, 1: 82, 2: 486, 3: 187, 4: 337}
FOLD_POSITIVES = {0: 0, 1: 57, 2: 339, 3: 178, 4: 290}
OFFICIAL_ROIS = 1445
BOXES_PER_IMAGE = 1.3127272727272727


def official_records(*, members=1100):
    """Synthetic official records with the frozen fold/label census and 21 views."""
    if members != 1100:
        raise ValueError('The official census fixture is 1100 only')
    records = []
    index = 0
    for fold in sorted(FOLD_COUNTS):
        positives = FOLD_POSITIVES[fold]
        for position in range(FOLD_COUNTS[fold]):
            label = 1 if position < positives else 0
            name = f'src{fold}_{position:04d}.jpg'
            box_count = 1 if label else 0
            rois = [{'annotation_id': index * 3 + offset, 'official_bbox': [1.0, 1.0, 8.0, 8.0],
                     'intersection_bbox': [1.0, 1.0, 8.0, 8.0], 'crop': [0, 0, 16, 16]}
                    for offset in range(box_count)]
            records.append({'file_name': name, 'label': label, 'fold': fold,
                            'source_family': f'family{fold}', 'width': 64, 'height': 64,
                            'sha256': '%064x' % (index + 1), 'views': [list(box) for box in fixed_views(64, 64)],
                            'rois': rois})
            index += 1
    # Distribute the frozen 1445 official boxes over the positive images.
    remaining = OFFICIAL_ROIS - sum(len(record['rois']) for record in records)
    for record in records:
        if remaining <= 0:
            break
        if record['label']:
            extra = min(remaining, 1)
            record['rois'].extend({'annotation_id': 900000 + len(record['rois']),
                                   'official_bbox': [2.0, 2.0, 4.0, 4.0],
                                   'intersection_bbox': [2.0, 2.0, 4.0, 4.0],
                                   'crop': [0, 0, 16, 16]} for _ in range(extra))
            remaining -= extra
    if sum(len(record['rois']) for record in records) != OFFICIAL_ROIS:
        raise ValueError('Fixture ROI census')
    return records


def official_prepared(*, members=1100):
    """Synthetic prepared manifest passing the delivery's validate_production_prepared."""
    records = official_records(members=members)
    names = [record['file_name'] for record in records]
    from scripts.f1_candidate_delivery_20261007.common import CONTRACT as DELIVERY_CONTRACT, TASKS
    tasks = []
    for task_id in TASKS:
        entry = {'task': task_id, 'excluded_folds': [], 'train_members': names, 'n_train': len(names),
                 'n_train_rois': OFFICIAL_ROIS}
        if task_id.startswith('FINAL_YN_seed'):
            entry['seed'] = int(task_id.replace('FINAL_YN_seed', ''))
        tasks.append(entry)
    return {'scope': 'f1_candidate_delivery_20261007_prepared', 'records': records, 'tasks': tasks,
            'dependencies': {}, 'views_total': members * DELIVERY_CONTRACT['views'],
            'official_rois': OFFICIAL_ROIS, 'official_box_clipping': [],
            'formal_training_started': False}


def external_records():
    """Synthetic external2000 records with the exact 847/2139/1566 census."""
    records = []
    mixed = ALLOWLIST_FIRE_WITH_SMOKE_BOXES
    fire_only = ALLOWLIST_COUNTS['fire'] - mixed
    fire_boxes = ALLOWLIST_FIRE_BOXES - mixed          # 1292 over `fire_only` images
    smoke_boxes = ALLOWLIST_SMOKE_BOXES - mixed        # 719 over the 500 pure-smoke images
    for index in range(ALLOWLIST_COUNTS['fire']):
        name = f'dfire_fire_{index:04d}.jpg'
        if index < mixed:
            fires, smokes = 1, 1
        else:
            fires = fire_boxes // fire_only + (1 if index - mixed < fire_boxes % fire_only else 0)
            smokes = 0
        records.append(_external_record(name, 'fire', 1, fires, smokes))
    for index in range(ALLOWLIST_COUNTS['smoke']):
        smokes = smoke_boxes // ALLOWLIST_COUNTS['smoke'] + \
            (1 if index < smoke_boxes % ALLOWLIST_COUNTS['smoke'] else 0)
        records.append(_external_record(f'dfire_smoke_{index:04d}.jpg', 'smoke', 0, 0, max(1, smokes)))
    for index in range(ALLOWLIST_COUNTS['background']):
        records.append(_external_record(f'dfire_bg_{index:04d}.jpg', 'background', None, 0, 0))
    if sum(record['fire_boxes'] for record in records) != ALLOWLIST_FIRE_BOXES \
            or sum(record['smoke_boxes'] for record in records) != ALLOWLIST_SMOKE_BOXES:
        raise ValueError('Fixture external box census')
    return records


def _external_record(name, category, author, fires, smokes):
    label = 1 if category == 'fire' else 0
    rois = [{'annotation_id': offset, 'author_class': 1, 'kind': 'fire', 'original_line': offset + 1,
             'normalized_xywh': [0.5, 0.5, 0.2, 0.2], 'official_bbox': [1.0, 1.0, 8.0, 8.0],
             'intersection_bbox': [1.0, 1.0, 8.0, 8.0], 'crop': [0, 0, 16, 16]}
            for offset in range(fires)]
    boxes = [[1, 0.5, 0.5, 0.2, 0.2]] * fires + [[0, 0.3, 0.3, 0.1, 0.1]] * smokes
    return {'file_name': name, 'component_id': 'component_' + name, 'label': label,
            'visual_category': category, 'author_category': author, 'width': 64, 'height': 64,
            'sha256': '%064x' % (abs(hash(name)) % (16 ** 16)), 'label_sha256': '%064x' % (abs(hash(name + 'L')) % (16 ** 16)),
            'views': [list(box) for box in fixed_views(64, 64)], 'rois': rois,
            'fire_boxes': fires, 'smoke_boxes': smokes, 'original_boxes': boxes,
            'positive_roi_classes': [1]}


def external_prepared(*, allowlist_sha256='a' * 64):
    """Synthetic external2000 prepared manifest passing validate_external_prepared."""
    records = external_records()
    names = [record['file_name'] for record in records]
    return {'schema_version': 2, 'scope': EXTERNAL_PREPARED_SCOPE, 'namespace': EXTERNAL_NAMESPACE,
            'records': records, 'counts': dict(ALLOWLIST_COUNTS),
            'fire_with_smoke_boxes': ALLOWLIST_FIRE_WITH_SMOKE_BOXES,
            'fire_boxes_total': ALLOWLIST_FIRE_BOXES, 'smoke_boxes_total': ALLOWLIST_SMOKE_BOXES,
            'allowlist_sha256': allowlist_sha256, 'members_sha256': object_sha(sorted(names)),
            'official_collisions_checked': True,
            'task': {'task': EXTERNAL_TASK, 'epochs': CONTRACT['external_epochs'],
                     'members': ALLOWLIST_TOTAL,
                     'updates': updates(ALLOWLIST_TOTAL, CONTRACT['external_epochs']),
                     'image_passes': CONTRACT['external_image_passes'], 'temporary_head': True,
                     'official_labels_used': False, 'seed': CONTRACT['seed'],
                     'roi_positive_classes': [1]},
            'formal_training_started': False}


def fit_record(task_id, *, phase='TRAINED', **overrides):
    record = {'scope': FIT_SCOPE, 'task': task_id, 'phase': phase,
              'checkpoint_sha256': 'b' * 64, 'head_initial_sha256': 'c' * 64,
              'prefix_identity_sha256': 'd' * 64}
    if task_id == EXTERNAL_TASK:
        record.update({'epochs': CONTRACT['external_epochs'], 'updates': CONTRACT['external_updates'],
                       'members': CONTRACT['external_members'],
                       'image_passes': CONTRACT['external_image_passes'], 'temporary_head': True,
                       'official_labels_used': False})
    else:
        from .common import TASK_TABLE
        n_train = CONTRACT['official_members'] if task_id == PRODUCTION_TASK else TASK_TABLE[task_id]['n_train']
        record.update({'epochs': CONTRACT['official_epochs'], 'updates': updates(n_train),
                       'members': n_train, 'temporary_head': False})
    record.update(overrides)
    return record


def prefix_receipt(*, namespace=EXTERNAL_NAMESPACE, items=2000, **overrides):
    receipt = {'scope': PREFIX_RECEIPT_SCOPE, 'namespace': namespace, 'pass': True, 'items': items,
               'initial_sha256': None, 'last_layers_reused': False, 'frozen_features_reused': False,
               'roi_features_reused': False, 'original_rgb_gradients': True, 'original_rgb_roi': True,
               'prefix_parameter_sha256': 'e' * 64, 'old_manifest_sha256': 'f' * 64}
    receipt.update(overrides)
    return receipt


def state(*, task_id, phase='RUNNING', artifacts=None):
    return {'phase': phase, 'task': task_id, 'binding': {'k': 'v'}, 'artifacts': artifacts or {}}
