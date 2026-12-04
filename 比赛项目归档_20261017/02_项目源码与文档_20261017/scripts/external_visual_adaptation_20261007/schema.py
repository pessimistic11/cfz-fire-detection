"""Strict schemas for the external branch: allowlist, prepared manifests and fit records.

Two schemas only, per plan §7: external2000/5 epochs and official1100/20 epochs. The official
schema delegates to the delivery's `validate_production_prepared`, so the frozen 1100/864,
21-view and four-ALL-membership contracts can never be relaxed here. The allowlist schema is
the Stage C publication gate; it is validated, never authored, by this module.
"""
from pathlib import Path

from .common import (ALLOWLIST_COUNTS, ALLOWLIST_TOTAL, AUTHOR_CATEGORIES, CONTRACT, EXTERNAL_NAMESPACE,
                     EXTERNAL_TASK, OFFICIAL_NAMESPACE, OFFICIAL_TASK, SCOPE, VISUAL_CATEGORIES,
                     InputError, IsolationError, SchemaFailure, dataset_gate, object_sha, read, require,
                     updates)

ALLOWLIST_SCOPE = SCOPE + '_allowlist'
EXTERNAL_PREPARED_SCOPE = SCOPE + '_external_prepared'
OFFICIAL_PREPARED_SCOPE = SCOPE + '_official_prepared'
FIT_SCOPE = SCOPE + '_fit'
PREFIX_RECEIPT_SCOPE = SCOPE + '_prefix_reuse'
ALLOWLIST_REQUIRED_FIELDS = ('member_id', 'component_id', 'image_sha256', 'label_sha256',
                             'author_category', 'visual_category', 'reviewer', 'evidence',
                             'uncertainty', 'training_allowed', 'fire_boxes', 'smoke_boxes')


def validate_allowlist(path, *, official_names=None):
    """The immutable publication gate: counts, uniqueness, dedup closure, training_allowed."""
    document = read(path)
    if document.get('scope') != ALLOWLIST_SCOPE or document.get('immutable') is not True:
        raise SchemaFailure('Allowlist scope/immutability')
    dataset_gate(document.get('dataset', ''))
    rows = document.get('rows')
    if not isinstance(rows, list) or len(rows) != ALLOWLIST_TOTAL:
        raise SchemaFailure('Allowlist must hold exactly %d members' % ALLOWLIST_TOTAL)
    dedup = document.get('dedup') or {}
    if dedup.get('closed') is not True or dedup.get('unresolved'):
        raise SchemaFailure('Deduplication is not closed; the allowlist cannot be published')
    quarantine = {entry['component_id'] for entry in document.get('quarantine', [])}
    member_ids, component_ids, counts, names = set(), set(), {key: 0 for key in VISUAL_CATEGORIES}, []
    for row in rows:
        missing = [field for field in ALLOWLIST_REQUIRED_FIELDS if field not in row]
        if missing:
            raise SchemaFailure('Allowlist row misses: ' + ','.join(missing))
        if type(row['training_allowed']) is not int or row['training_allowed'] != 1:
            raise SchemaFailure('Every published row must be training_allowed=1: ' + str(row['member_id']))
        if row['uncertainty'] not in (None, ''):
            raise SchemaFailure('Uncertain members must be quarantined, not published: ' + str(row['member_id']))
        for field in ('reviewer', 'evidence'):
            if not isinstance(row[field], str) or not row[field].strip():
                raise SchemaFailure('Every row records its reviewer and evidence: ' + str(row['member_id']))
        category = row['visual_category']
        if category not in VISUAL_CATEGORIES:
            raise SchemaFailure('Unknown visual category: ' + str(category))
        if category == 'background':
            if row['author_category'] is not None:
                raise SchemaFailure('Background members carry no author box class: ' + str(row['member_id']))
        elif AUTHOR_CATEGORIES.get(row['author_category']) != category:
            raise SchemaFailure('Author/visual category mismatch: ' + str(row['member_id']))
        if row['component_id'] in quarantine:
            raise SchemaFailure('Quarantined component published: ' + str(row['component_id']))
        if row['member_id'] in member_ids or row['component_id'] in component_ids:
            raise SchemaFailure('Duplicate member or component: ' + str(row['member_id']))
        member_ids.add(row['member_id'])
        component_ids.add(row['component_id'])
        if row['namespace'] != EXTERNAL_NAMESPACE:
            raise SchemaFailure('Allowlist namespace')
        names.append(row['member_id'])
        counts[category] += 1
        for field in ('image_sha256', 'label_sha256'):
            if not isinstance(row[field], str) or len(row[field]) != 64:
                raise SchemaFailure('Row hash field: ' + field + ' ' + str(row['member_id']))
        fire, smoke = row['fire_boxes'], row['smoke_boxes']
        if category == 'fire' and (fire < 1 or smoke != 0):
            raise SchemaFailure('Fire rows carry fire boxes only: ' + str(row['member_id']))
        if category == 'smoke' and (smoke < 1 or fire != 0):
            raise SchemaFailure('Smoke rows carry smoke boxes only: ' + str(row['member_id']))
        if category == 'background' and (fire or smoke):
            raise SchemaFailure('Background rows carry no boxes: ' + str(row['member_id']))
    if counts != ALLOWLIST_COUNTS:
        raise SchemaFailure('Category counts must be exactly %s, found %s' % (ALLOWLIST_COUNTS, counts))
    if document.get('counts') != ALLOWLIST_COUNTS:
        raise SchemaFailure('Declared counts disagree with the rows')
    if official_names is not None:
        from .common import refuse_collisions
        refuse_collisions(names, official_names)
    return {'rows': len(rows), 'counts': counts, 'dataset': document['dataset'],
            'members_sha256': object_sha(sorted(names)), 'components': len(component_ids)}


def validate_external_prepared(manifest):
    """external2000/5 epochs: 2000 members, 21 views, ROI only from class 1 fire boxes."""
    if manifest.get('scope') != EXTERNAL_PREPARED_SCOPE or manifest.get('namespace') != EXTERNAL_NAMESPACE:
        raise SchemaFailure('External prepared scope/namespace')
    if manifest.get('formal_training_started') is not False:
        raise SchemaFailure('External prepared must not claim formal training')
    records = manifest.get('records') or []
    if len(records) != CONTRACT['external_members']:
        raise SchemaFailure('External membership must be %d' % CONTRACT['external_members'])
    names = [record['file_name'] for record in records]
    if len(set(names)) != len(names):
        raise SchemaFailure('Duplicate external member')
    for record in records:
        if len(record.get('views') or []) != CONTRACT['views']:
            raise SchemaFailure('External view contract: ' + record['file_name'])
        if record.get('visual_category') not in VISUAL_CATEGORIES:
            raise SchemaFailure('External visual category: ' + record['file_name'])
        for region in record.get('rois') or []:
            if region.get('author_class') != 1:
                raise SchemaFailure('Smoke boxes may never be fire ROI: ' + record['file_name'])
            if region.get('kind') != 'fire':
                raise SchemaFailure('External ROI kind must be fire: ' + record['file_name'])
        if record.get('label') != (1 if record.get('visual_category') == 'fire' else 0):
            raise SchemaFailure('External label/category mapping: ' + record['file_name'])
    task = manifest.get('task') or {}
    if task.get('task') != EXTERNAL_TASK or task.get('epochs') != CONTRACT['external_epochs']:
        raise SchemaFailure('External task contract')
    if task.get('updates') != updates(len(records), CONTRACT['external_epochs']):
        raise SchemaFailure('External update count')
    if task.get('image_passes') != CONTRACT['external_image_passes']:
        raise SchemaFailure('External image passes')
    if task.get('temporary_head') is not True or task.get('official_labels_used') is not False:
        raise SchemaFailure('External initialization may only use deduplicated external data')
    if not manifest.get('allowlist_sha256'):
        raise SchemaFailure('External prepared must bind its allowlist')
    return {'members': len(records), 'task': EXTERNAL_TASK, 'epochs': task['epochs'],
            'updates': task['updates'], 'image_passes': task['image_passes']}


def validate_official_prepared(prepared):
    """official1100/20 epochs: the delivery contract verbatim, never a relaxed copy."""
    from scripts.f1_candidate_delivery_20261007.common import validate_production_prepared
    manifest = validate_production_prepared(prepared)
    if manifest.get('namespace') not in (None, OFFICIAL_NAMESPACE):
        raise SchemaFailure('Official prepared namespace')
    return {'members': len(manifest['records']), 'tasks': [task['task'] for task in manifest['tasks']],
            'official_rois': manifest['official_rois']}


def validate_fit_record(record, *, task_id):
    """Fit records for both schemas: state, frozen recipe, head and checkpoint identity."""
    if record.get('scope') != FIT_SCOPE or record.get('task') != task_id:
        raise SchemaFailure('Fit record scope/task')
    if record.get('phase') not in ('TRAINED', 'SCORED', 'VERIFIED'):
        raise SchemaFailure('Fit record phase')
    if task_id == EXTERNAL_TASK:
        expected = {'epochs': CONTRACT['external_epochs'], 'updates': CONTRACT['external_updates'],
                    'members': CONTRACT['external_members'], 'image_passes': CONTRACT['external_image_passes'],
                    'temporary_head': True}
    elif task_id == OFFICIAL_TASK:
        expected = {'epochs': CONTRACT['official_epochs'], 'updates': CONTRACT['official_updates'],
                    'members': CONTRACT['official_members'], 'image_passes': CONTRACT['official_image_passes'],
                    'temporary_head': False}
    else:
        raise SchemaFailure('Unknown external-branch task: ' + str(task_id))
    for key, value in expected.items():
        if record.get(key) != value:
            raise SchemaFailure('Fit record %s must be %r' % (key, value))
    for key in ('checkpoint_sha256', 'head_initial_sha256', 'prefix_identity_sha256'):
        if not isinstance(record.get(key), str) or len(record[key]) != 64:
            raise SchemaFailure('Fit record hash field: ' + key)
    if task_id == EXTERNAL_TASK and record.get('official_labels_used') is not False:
        raise SchemaFailure('External initialization used official labels')
    return {**expected, 'task': task_id}


def validate_prefix_receipt(receipt, *, namespace):
    """A read-only prefix reuse receipt: provenance is recorded, never re-verified silently."""
    if receipt.get('scope') != PREFIX_RECEIPT_SCOPE or receipt.get('namespace') != namespace:
        raise SchemaFailure('Prefix receipt scope/namespace')
    if receipt.get('pass') is not True or receipt.get('items', 0) <= 0:
        raise SchemaFailure('Prefix receipt is not a passing reuse')
    if receipt.get('initial_sha256') is not None:
        raise SchemaFailure('A warm-initialized cache cannot supply a prefix')
    if receipt.get('last_layers_reused') is not False:
        raise SchemaFailure('Only the prefix may be reused; the last two layers changed')
    if receipt.get('frozen_features_reused') is not False or receipt.get('roi_features_reused') is not False:
        raise SchemaFailure('Frozen features/ROI are not applicable after the last layers changed')
    if receipt.get('original_rgb_gradients') is not True or receipt.get('original_rgb_roi') is not True:
        raise SchemaFailure('Selected-view gradients and ROI must be recomputed from original RGB')
    return {'items': receipt['items'], 'prefix_parameter_sha256': receipt.get('prefix_parameter_sha256'),
            'old_manifest_sha256': receipt.get('old_manifest_sha256')}


def summarize(document):
    """A compact, hash-stable summary for receipts and handover records."""
    return {'scope': document.get('scope'), 'keys': sorted(document),
            'sha256': object_sha({key: document[key] for key in sorted(document)})}
