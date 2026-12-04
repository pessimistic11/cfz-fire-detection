"""Synthetic fixtures for the external-branch schemas: local interface tests only.

These documents are shaped exactly like the published artifacts (allowlist, external prepared
manifest) but they are not evidence about any real dataset; they exist so the schemas and the
interface battery can be exercised without the Stage C review and without a GPU.
"""
from .common import (ALLOWLIST_COUNTS, ALLOWLIST_TOTAL, CONTRACT, EXTERNAL_NAMESPACE, EXTERNAL_TASK,
                     OFFICIAL_NAMESPACE, SCOPE, object_sha, updates)
from .schema import ALLOWLIST_SCOPE, EXTERNAL_PREPARED_SCOPE


def allowlist_document(*, dataset='d-fire', rows=None, training_allowed=1, uncertainty=None,
                       counts=None, dedup=None, quarantine=None):
    rows = rows if rows is not None else _default_rows()
    return {'schema_version': 1, 'scope': ALLOWLIST_SCOPE, 'dataset': dataset, 'immutable': True,
            'counts': counts if counts is not None else dict(ALLOWLIST_COUNTS),
            'dedup': dedup if dedup is not None else {'closed': True, 'unresolved': [],
                                                      'cross_source_pairs': 0},
            'quarantine': quarantine if quarantine is not None else [],
            'rows': rows, 'published_at_utc': '2026-10-07T00:00:00Z'}


def _default_rows():
    rows = []
    for index in range(ALLOWLIST_TOTAL):
        if index < ALLOWLIST_COUNTS['fire']:
            category, author, fire, smoke = 'fire', 1, 2, 0
        elif index < ALLOWLIST_COUNTS['fire'] + ALLOWLIST_COUNTS['smoke']:
            category, author, fire, smoke = 'smoke', 0, 0, 1
        else:
            category, author, fire, smoke = 'background', None, 0, 0
        rows.append({'member_id': f'dfire_{index:05d}.jpg', 'component_id': f'component_{index:05d}',
                     'namespace': EXTERNAL_NAMESPACE, 'visual_category': category,
                     'author_category': author, 'fire_boxes': fire, 'smoke_boxes': smoke,
                     'image_sha256': '%064x' % (index + 1), 'label_sha256': '%064x' % (index + 100001),
                     'reviewer': 'stage-c-reviewer', 'evidence': 'component sheet + original pixels',
                     'uncertainty': None, 'training_allowed': 1,
                     'source': {'dataset': 'd-fire', 'split': 'author_train'}})
    return rows


def external_prepared_manifest(*, members=None, epochs=None, allowlist_sha256='a' * 64,
                               namespace=EXTERNAL_NAMESPACE, updates_override=None):
    members = members if members is not None else CONTRACT['external_members']
    epochs = epochs if epochs is not None else CONTRACT['external_epochs']
    records = []
    for index in range(members):
        category = 'fire' if index % 4 == 0 else ('smoke' if index % 4 == 1 else 'background')
        rois = []
        if category == 'fire':
            rois = [{'annotation_id': index * 3 + offset, 'author_class': 1, 'kind': 'fire',
                     'official_bbox': [1.0, 1.0, 8.0, 8.0], 'intersection_bbox': [1.0, 1.0, 8.0, 8.0],
                     'crop': [0, 0, 16, 16]} for offset in range(2)]
        records.append({'file_name': f'dfire_{index:05d}.jpg', 'label': 1 if category == 'fire' else 0,
                        'visual_category': category, 'author_category': 1 if category == 'fire' else 0,
                        'width': 64, 'height': 64, 'sha256': '%064x' % (index + 7),
                        'views': [[0, 0, 64, 64]] * CONTRACT['views'], 'rois': rois})
    task = {'task': EXTERNAL_TASK, 'epochs': epochs, 'members': members,
            'updates': updates_override if updates_override is not None else updates(members, epochs),
            'image_passes': members * epochs, 'temporary_head': True,
            'official_labels_used': False, 'seed': CONTRACT['seed'],
            'roi_positive_classes': list(CONTRACT['roi_positive_classes'])}
    return {'schema_version': 1, 'scope': EXTERNAL_PREPARED_SCOPE, 'namespace': namespace,
            'records': records, 'task': task, 'allowlist_sha256': allowlist_sha256,
            'official_labels_used': False, 'formal_training_started': False,
            'views_total': members * CONTRACT['views'],
            'members_sha256': object_sha(sorted(record['file_name'] for record in records))}


def fit_record(task_id, *, phase='TRAINED', **overrides):
    record = {'scope': SCOPE + '_fit', 'task': task_id, 'phase': phase,
              'checkpoint_sha256': 'b' * 64, 'head_initial_sha256': 'c' * 64,
              'prefix_identity_sha256': 'd' * 64}
    if task_id == EXTERNAL_TASK:
        record.update({'epochs': CONTRACT['external_epochs'], 'updates': CONTRACT['external_updates'],
                       'members': CONTRACT['external_members'],
                       'image_passes': CONTRACT['external_image_passes'], 'temporary_head': True,
                       'official_labels_used': False})
    else:
        record.update({'epochs': CONTRACT['official_epochs'], 'updates': CONTRACT['official_updates'],
                       'members': CONTRACT['official_members'],
                       'image_passes': CONTRACT['official_image_passes'], 'temporary_head': False})
    record.update(overrides)
    return record


def prefix_receipt(*, namespace=EXTERNAL_NAMESPACE, items=2000, **overrides):
    receipt = {'scope': SCOPE + '_prefix_reuse', 'namespace': namespace, 'pass': True, 'items': items,
               'initial_sha256': None, 'last_layers_reused': False, 'frozen_features_reused': False,
               'roi_features_reused': False, 'original_rgb_gradients': True, 'original_rgb_roi': True,
               'prefix_parameter_sha256': 'e' * 64, 'old_manifest_sha256': 'f' * 64}
    receipt.update(overrides)
    return receipt


def official_names(count=1100):
    return [f'image_{index:05d}.jpg' for index in range(count)]
