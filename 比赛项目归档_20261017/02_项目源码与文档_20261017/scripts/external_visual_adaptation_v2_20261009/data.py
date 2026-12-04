"""D1: the external2000 data contract (v2) and the official dataset validation.

The v2 contract preserves the author labels exactly: a fire image keeps its smoke boxes,
image label 1 needs at least one author class-1 box, pure smoke and background are label 0,
and only class-1 boxes ever become ROI supervision. The old v1 interface that rejected
legal fire+smoke images is not reused. The official side delegates to the delivery's
`validate_production_prepared`, so the frozen 1100/864/21-view contract cannot be relaxed.

Records are built from the immutable release (allowlist v2 + the published data tar or the
same relative layout) and every image/label byte and geometry value is re-verified; an empty
or malformed ROI exits and preserves the site instead of patching labels.
"""
from pathlib import Path

from .common import (ALLOWLIST_COUNTS, ALLOWLIST_FIRE_BOXES, ALLOWLIST_FIRE_WITH_SMOKE_BOXES,
                     ALLOWLIST_SMOKE_BOXES, ALLOWLIST_TOTAL, CONTRACT, EXTERNAL_NAMESPACE,
                     EXTERNAL_TASK, OFFICIAL_NAMESPACE, PRODUCTION_TASK, ROI_POSITIVE_CLASSES, SCOPE,
                     TASK_TABLE, VISUAL_CATEGORIES, InputError, IsolationError, SchemaFailure,
                     dataset_gate, held_members, object_sha, read, refuse_collisions, sha,
                     task_members, updates)
from scripts.local_visual_adaptation_20261006.data import roi as roi_crop, views as fixed_views

EXTERNAL_PREPARED_SCOPE = SCOPE + '_external_prepared'
FIT_SCOPE = SCOPE + '_fit'
PREFIX_RECEIPT_SCOPE = SCOPE + '_prefix_reuse'


def validate_allowlist(path, *, official_names=None):
    """The immutable v2 publication gate, re-verified by its own rule set.

    Reuses the published `dfire_visual_release_20261007.schema.validate_document` rule set
    (mixed fire+smoke rows are legal) and adds this branch's checks: the declared file hashes
    must match, the fixed 847/2139/1566 counts must hold, and external members must not
    casefold-collide with official members.
    """
    document = read(path)
    from scripts.dfire_visual_release_20261007.schema import validate_document
    try:
        summary = validate_document(document)
    except ValueError as exc:
        raise SchemaFailure('Allowlist v2: ' + str(exc))
    dataset_gate(document.get('dataset', ''))
    rows = document['rows']
    for row in rows:
        if row.get('namespace') != EXTERNAL_NAMESPACE:
            raise SchemaFailure('Allowlist namespace: ' + str(row.get('member_id')))
    names = [row['member_id'] for row in rows]
    mixed = sum(1 for row in rows if row['visual_category'] == 'fire' and row['smoke_boxes'] > 0)
    fire_boxes = sum(row['fire_boxes'] for row in rows)
    smoke_boxes = sum(row['smoke_boxes'] for row in rows)
    if mixed != ALLOWLIST_FIRE_WITH_SMOKE_BOXES or fire_boxes != ALLOWLIST_FIRE_BOXES \
            or smoke_boxes != ALLOWLIST_SMOKE_BOXES:
        raise SchemaFailure('Published box census changed: %d/%d/%d' % (mixed, fire_boxes, smoke_boxes))
    if official_names is not None:
        refuse_collisions(names, official_names)
    return {'rows': len(rows), 'counts': dict(summary['counts']), 'dataset': document['dataset'],
            'members_sha256': object_sha(sorted(names)), 'components': summary['members'],
            'fire_with_smoke_boxes': mixed, 'fire_boxes_total': fire_boxes,
            'smoke_boxes_total': smoke_boxes}


def _parse_author_label(path, what):
    """YOLO rows `class xc yc w h` in author order; the raw line order is preserved."""
    rows = []
    text = Path(path).read_text(encoding='utf-8')
    for line_number, line in enumerate(text.splitlines()):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise InputError('Author label row shape: %s line %d' % (what, line_number + 1))
        author_class = int(float(parts[0]))
        values = [float(value) for value in parts[1:]]
        if author_class not in (0, 1):
            raise InputError('Author class outside {0,1}: %s line %d' % (what, line_number + 1))
        rows.append({'annotation_id': line_number, 'author_class': author_class,
                     'normalized_xywh': values})
    return rows


def build_external_record(row, source_root):
    """One published member -> one prepared record; class-1 boxes become the only ROI source."""
    source_root = Path(source_root)
    image_path = source_root / row['relative_image_path']
    label_path = source_root / row['relative_label_path']
    if not image_path.is_file() or not label_path.is_file():
        raise InputError('Published member missing under the source root: ' + str(row['member_id']))
    if sha(image_path) != row['image_sha256'] or sha(label_path) != row['label_sha256']:
        raise InputError('Published member bytes changed: ' + str(row['member_id']))
    width, height = int(row['width']), int(row['height'])
    if width < 1 or height < 1:
        raise InputError('Invalid published dimensions: ' + str(row['member_id']))
    labels = _parse_author_label(label_path, str(row['member_id']))
    fire_rows = [entry for entry in labels if entry['author_class'] == 1]
    smoke_rows = [entry for entry in labels if entry['author_class'] == 0]
    if len(fire_rows) != int(row['fire_boxes']) or len(smoke_rows) != int(row['smoke_boxes']):
        raise InputError('Author box census mismatch: ' + str(row['member_id']))
    if row.get('original_boxes') is not None and len(row['original_boxes']) != len(labels):
        raise InputError('Published original_boxes length: ' + str(row['member_id']))
    regions = []
    for entry in fire_rows:  # author line order is the stable ROI order
        xc, yc, bw, bh = entry['normalized_xywh']
        x, y = (xc - bw / 2) * width, (yc - bh / 2) * height
        box_w, box_h = bw * width, bh * height
        if box_w <= 0 or box_h <= 0:
            raise InputError('Empty author box: %s line %d' % (row['member_id'], entry['annotation_id']))
        left, top = max(0.0, x), max(0.0, y)
        right, bottom = min(float(width), x + box_w), min(float(height), y + box_h)
        if right <= left or bottom <= top:
            raise InputError('Empty pixel intersection: %s line %d' % (row['member_id'], entry['annotation_id']))
        intersection = [left, top, right - left, bottom - top]
        crop = roi_crop(intersection, width, height)
        if crop[2] <= crop[0] or crop[3] <= crop[1]:
            raise InputError('Empty ROI crop: %s line %d' % (row['member_id'], entry['annotation_id']))
        regions.append({'annotation_id': entry['annotation_id'], 'author_class': 1, 'kind': 'fire',
                        'original_line': entry['annotation_id'] + 1,
                        'normalized_xywh': entry['normalized_xywh'],
                        'official_bbox': [x, y, box_w, box_h], 'intersection_bbox': intersection,
                        'crop': list(crop)})
    category = row['visual_category']
    expected_label = 1 if category == 'fire' else 0
    if int(row['image_label']) != expected_label:
        raise InputError('Image label/category mapping: ' + str(row['member_id']))
    if category == 'fire' and not regions:
        raise InputError('Fire member without a class-1 ROI: ' + str(row['member_id']))
    if category == 'background' and (fire_rows or smoke_rows):
        raise InputError('Background member with author boxes: ' + str(row['member_id']))
    return {'file_name': row['member_id'], 'component_id': row['component_id'],
            'label': expected_label, 'visual_category': category,
            'author_category': row['author_category'],
            'width': width, 'height': height, 'sha256': row['image_sha256'],
            'label_sha256': row['label_sha256'],
            'views': [list(box) for box in fixed_views(width, height)],
            'rois': regions, 'fire_boxes': len(fire_rows), 'smoke_boxes': len(smoke_rows),
            'original_boxes': [[entry['author_class'], *entry['normalized_xywh']] for entry in labels],
            'positive_roi_classes': list(ROI_POSITIVE_CLASSES)}


def build_external_prepared(allowlist_path, source_root, official_names):
    """Build the full external2000 prepared manifest from the immutable release."""
    summary = validate_allowlist(allowlist_path, official_names=official_names)
    document = read(allowlist_path)
    records = [build_external_record(row, source_root) for row in document['rows']]
    names = [record['file_name'] for record in records]
    if len(records) != ALLOWLIST_TOTAL or len(set(names)) != ALLOWLIST_TOTAL:
        raise SchemaFailure('External membership must be exactly %d unique members' % ALLOWLIST_TOTAL)
    components = [record['component_id'] for record in records]
    if len(set(components)) != ALLOWLIST_TOTAL:
        raise SchemaFailure('Duplicate external component')
    counts = {key: 0 for key in VISUAL_CATEGORIES}
    for record in records:
        counts[record['visual_category']] += 1
    if counts != ALLOWLIST_COUNTS:
        raise SchemaFailure('Category counts must be exactly %s, found %s' % (ALLOWLIST_COUNTS, counts))
    manifest = {
        'schema_version': 2, 'scope': EXTERNAL_PREPARED_SCOPE, 'namespace': EXTERNAL_NAMESPACE,
        'records': records, 'counts': counts,
        'fire_with_smoke_boxes': summary['fire_with_smoke_boxes'],
        'fire_boxes_total': summary['fire_boxes_total'], 'smoke_boxes_total': summary['smoke_boxes_total'],
        'allowlist_sha256': sha(allowlist_path), 'members_sha256': object_sha(sorted(names)),
        'official_collisions_checked': True,
        'task': {'task': EXTERNAL_TASK, 'epochs': CONTRACT['external_epochs'],
                 'members': ALLOWLIST_TOTAL,
                 'updates': updates(ALLOWLIST_TOTAL, CONTRACT['external_epochs']),
                 'image_passes': CONTRACT['external_image_passes'], 'temporary_head': True,
                 'official_labels_used': False, 'seed': CONTRACT['seed'],
                 'roi_positive_classes': list(ROI_POSITIVE_CLASSES)},
        'formal_training_started': False,
    }
    validate_external_prepared(manifest)
    return manifest


def validate_external_prepared(manifest):
    """external2000/5 epochs: 2000 members, 21 views, ROI only from class-1 fire boxes."""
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
    counts = {key: 0 for key in VISUAL_CATEGORIES}
    mixed = fire_total = smoke_total = 0
    for record in records:
        if len(record.get('views') or []) != CONTRACT['views']:
            raise SchemaFailure('External view contract: ' + record['file_name'])
        category = record.get('visual_category')
        if category not in VISUAL_CATEGORIES:
            raise SchemaFailure('External visual category: ' + record['file_name'])
        counts[category] += 1
        for region in record.get('rois') or []:
            if region.get('author_class') != 1:
                raise SchemaFailure('Smoke boxes may never be fire ROI: ' + record['file_name'])
            if region.get('kind') != 'fire':
                raise SchemaFailure('External ROI kind must be fire: ' + record['file_name'])
        if category == 'fire' and not record.get('rois'):
            raise SchemaFailure('Fire member without ROI: ' + record['file_name'])
        if category != 'fire' and record.get('rois'):
            raise SchemaFailure('Non-fire member with ROI: ' + record['file_name'])
        if record.get('label') != (1 if category == 'fire' else 0):
            raise SchemaFailure('External label/category mapping: ' + record['file_name'])
        if record.get('positive_roi_classes') != ROI_POSITIVE_CLASSES:
            raise SchemaFailure('External ROI class contract: ' + record['file_name'])
        fire_total += int(record.get('fire_boxes', 0))
        smoke_total += int(record.get('smoke_boxes', 0))
        if category == 'fire' and int(record.get('smoke_boxes', 0)) > 0:
            mixed += 1
    if counts != ALLOWLIST_COUNTS:
        raise SchemaFailure('External category counts: %s' % counts)
    if mixed != ALLOWLIST_FIRE_WITH_SMOKE_BOXES or fire_total != ALLOWLIST_FIRE_BOXES \
            or smoke_total != ALLOWLIST_SMOKE_BOXES:
        raise SchemaFailure('External box census: %d/%d/%d' % (mixed, fire_total, smoke_total))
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
            'updates': task['updates'], 'image_passes': task['image_passes'], 'counts': counts,
            'fire_with_smoke_boxes': mixed, 'fire_boxes_total': fire_total,
            'smoke_boxes_total': smoke_total}


def validate_official_prepared(prepared):
    """The frozen official1100 prepared document: byte-frozen, censused, never relaxed.

    The document is the rev2 engineering prepared manifest frozen by SHA in AUTHORITATIVE_INPUTS;
    its dependency list points at the cloud tree, so the local guarantee is the frozen document
    hash plus the full record/task census (the same bytes were dependency-verified on the cloud).
    """
    from .inputs import AUTHORITATIVE_INPUTS
    prepared = Path(prepared)
    manifest_path = prepared / 'data_manifest.json'
    expected_sha = AUTHORITATIVE_INPUTS['official_prepared_copy']['sha256']
    if sha(manifest_path) != expected_sha:
        raise InputError('Official prepared document is not the frozen copy: ' + str(manifest_path))
    manifest = read(manifest_path)
    if manifest.get('formal_training_started') is not False:
        raise InputError('The official prepared must not claim formal training')
    records = manifest.get('records')
    if not isinstance(records, list) or len(records) != CONTRACT['official_members']:
        raise SchemaFailure('Official membership coverage')
    names = [record.get('file_name') for record in records]
    if len(set(names)) != len(names):
        raise SchemaFailure('Official duplicate members')
    if sum(int(record['label']) for record in records) != 864:
        raise SchemaFailure('Official label counts')
    for record in records:
        if set(record) != {'file_name', 'label', 'fold', 'source_family', 'width', 'height',
                           'sha256', 'views', 'rois'}:
            raise SchemaFailure('Official record fields: ' + str(record.get('file_name')))
        if int(record['label']) not in (0, 1) or int(record['fold']) not in range(5):
            raise SchemaFailure('Official record label/fold: ' + record['file_name'])
        if not isinstance(record['sha256'], str) or len(record['sha256']) != 64:
            raise SchemaFailure('Official record image hash: ' + record['file_name'])
        views = record['views']
        if len(views) != CONTRACT['views'] or views[0] != [0, 0, record['width'], record['height']]:
            raise SchemaFailure('Official record views: ' + record['file_name'])
        for roi in record['rois']:
            if set(roi) != {'annotation_id', 'official_bbox', 'intersection_bbox', 'crop'}:
                raise SchemaFailure('Official ROI fields: ' + record['file_name'])
            if len(roi['official_bbox']) != 4 or len(roi['intersection_bbox']) != 4 \
                    or len(roi['crop']) != 4:
                raise SchemaFailure('Official ROI geometry: ' + record['file_name'])
    views_total = sum(len(record['views']) for record in records)
    rois_total = sum(len(record['rois']) for record in records)
    if views_total != 23100 or rois_total != 1445:
        raise SchemaFailure('Official view/ROI census: %d/%d' % (views_total, rois_total))
    derived = official_task_expectations(records)
    rows = manifest.get('tasks')
    if not isinstance(rows, list) or len(rows) != len(TASK_TABLE):
        raise SchemaFailure('Official task rows')
    for row in rows:
        task = row.get('task')
        if task not in derived:
            raise SchemaFailure('Unknown official task row: ' + str(task))
        expected = derived[task]
        if list(row.get('excluded_folds') or []) != list(expected['excluded_folds']):
            raise SchemaFailure('Official task exclusions: ' + task)
        if row.get('train_members') != expected['train_members']:
            raise SchemaFailure('Official task membership: ' + task)
        if row.get('n_train') != expected['n_train'] or row.get('n_train_rois') != expected['n_train_rois']:
            raise SchemaFailure('Official task counts: ' + task)
    return manifest


def official_records(prepared):
    """The official prepared manifest's records, verbatim from the frozen document."""
    return validate_official_prepared(prepared)['records']


def official_task_expectations(records):
    """Re-derive the frozen 15-task table from the official records and compare every field.

    Dij excludes i/j and its held side is the union of both folds; Eo excludes o and holds
    only o. Membership order follows the frozen prepared record order.
    """
    derived = {}
    for task, row in sorted(TASK_TABLE.items()):
        members = task_members(records, row['excluded'])
        held = held_members(records, row['excluded'])
        expected = updates(len(members))
        if len(members) != row['n_train'] or len(held) != row['held'] or expected != row['updates']:
            raise SchemaFailure('Task table mismatch %s: n_train=%d held=%d updates=%d'
                                % (task, len(members), len(held), expected))
        derived[task] = {'task': task, 'excluded_folds': list(row['excluded']),
                         'train_members': members, 'held_members': held,
                         'n_train': len(members), 'n_held': len(held), 'updates': expected,
                         'n_train_rois': sum(len(record['rois']) for record in records
                                             if record['file_name'] in set(members))}
    return derived


def production_task(records):
    """The single ALL-membership production fit: 1100 members, 2760 updates, no exclusions."""
    members = [record['file_name'] for record in records]
    if len(members) != CONTRACT['official_members']:
        raise SchemaFailure('Production membership')
    return {'task': PRODUCTION_TASK, 'excluded_folds': [], 'train_members': members,
            'held_members': [], 'n_train': len(members), 'n_held': 0,
            'updates': updates(len(members)), 'n_train_rois': sum(len(record['rois']) for record in records)}


def validate_fit_record(record, *, task_id):
    """Fit records: state, frozen recipe, head and checkpoint identity for both schemas."""
    if record.get('scope') != FIT_SCOPE or record.get('task') != task_id:
        raise SchemaFailure('Fit record scope/task')
    if record.get('phase') not in ('TRAINED', 'SCORED', 'VERIFIED'):
        raise SchemaFailure('Fit record phase')
    if task_id == EXTERNAL_TASK:
        expected = {'epochs': CONTRACT['external_epochs'], 'updates': CONTRACT['external_updates'],
                    'members': CONTRACT['external_members'],
                    'image_passes': CONTRACT['external_image_passes'], 'temporary_head': True}
    elif task_id == PRODUCTION_TASK:
        expected = {'epochs': CONTRACT['official_epochs'], 'updates': updates(CONTRACT['official_members']),
                    'members': CONTRACT['official_members'], 'temporary_head': False}
    elif task_id in TASK_TABLE:
        n_train = TASK_TABLE[task_id]['n_train']
        expected = {'epochs': CONTRACT['official_epochs'], 'updates': updates(n_train),
                    'members': n_train, 'temporary_head': False}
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
    """A read-only prefix reuse receipt: provenance is recorded, never re-verified silently.

    Both namespaces read from-base prefixes (no warm-initialized cache exists in this
    branch), so `initial_sha256` must be null; the ten-layer prefix identity is bound
    separately and must equal the consuming model's prefix identity.
    """
    if receipt.get('scope') != PREFIX_RECEIPT_SCOPE or receipt.get('namespace') != namespace:
        raise SchemaFailure('Prefix receipt scope/namespace')
    if receipt.get('pass') is not True or receipt.get('items', 0) <= 0:
        raise SchemaFailure('Prefix receipt is not a passing reuse')
    if receipt.get('initial_sha256') is not None:
        raise SchemaFailure('This branch has no warm-initialized cache; the prefix is from-base')
    if receipt.get('last_layers_reused') is not False:
        raise SchemaFailure('Only the prefix may be reused; the last two layers changed')
    if receipt.get('frozen_features_reused') is not False or receipt.get('roi_features_reused') is not False:
        raise SchemaFailure('Frozen features/ROI are not applicable after the last layers changed')
    if receipt.get('original_rgb_gradients') is not True or receipt.get('original_rgb_roi') is not True:
        raise SchemaFailure('Selected-view gradients and ROI must be recomputed from original RGB')
    return {'items': receipt['items'], 'prefix_parameter_sha256': receipt.get('prefix_parameter_sha256'),
            'old_manifest_sha256': receipt.get('old_manifest_sha256')}
