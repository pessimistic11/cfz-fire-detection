"""Bind manually supplied observations to an actually viewed all-fire-ROI panel.

This helper validates provenance; it never supplies semantic decisions. Call it
only after actually viewing both the full page and every numbered original ROI.
"""
from .rereview import load
from scripts.dfire_visual_release_20261007.review import OUTPUT, boxes, record, sha


def record_fire(role, page, roi_role, reviewer, decisions):
    directory = OUTPUT / role
    rows = {r['review_id']: r for r in load(directory / 'queue_20261007.json')}
    roi_path = OUTPUT / roi_role / f'all_fire_roi_{page:03d}_20261008.json'
    receipt = load(roi_path)
    image = roi_path.with_suffix('.jpg')
    if sha(image) != receipt['roi_sha256']:
        raise ValueError('Actually viewed original-fire ROI panel changed')
    if sha(OUTPUT / roi_role / 'queue_20261007.json') != receipt['queue_sha256']:
        raise ValueError('Original-fire ROI source queue changed')
    roi_by_id = {}
    for roi in receipt['rois']:
        roi_by_id.setdefault(roi['review_id'], []).append(roi)
    if len(decisions) != len(roi_by_id):
        raise ValueError('All actually viewed page members must be recorded')
    observations = []
    for rank, decision, evidence in decisions:
        identity = f'fire_{rank:04d}'
        row = rows[identity]
        original = [list(b[1:]) for b in boxes(row) if b[0] == 1]
        rois = sorted(roi_by_id[identity], key=lambda r: r['fire_box_number'])
        if (len(original) != len(rois) or len(original) != int(row['n_fire_boxes'])
                or [r['fire_box_number'] for r in rois] != list(range(1, len(original) + 1))):
            raise ValueError('Numbered ROI omitted an original fire box')
        for expected, roi in zip(original, rois):
            if (roi['original_box'] != expected or roi['image_sha256'] != row['sha256']
                    or roi['label_sha256'] != row['label_sha256']
                    or roi['component_id'] != row['component_id']):
                raise ValueError('Original-fire ROI geometry or source binding changed')
        observations.append({'review_id': identity, 'decision': decision,
            'visual_category': 'fire' if decision == 'accept' else 'uncertain',
            'evidence': evidence, 'full_image_reviewed': True,
            'all_original_class1_boxes_reviewed': True,
            'original_class1_box_count': len(original),
            'reviewed_original_fire_box_ids': [f'F{i}' for i in range(1, len(original) + 1)],
            'zoom_path': str(image), 'original_fire_roi_receipt_path': str(roi_path),
            'original_fire_roi_receipt_sha256': sha(roi_path)})
    record(role, page, reviewer, observations)
