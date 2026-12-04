"""Allowlist v2: preserve both author box classes in fire-positive images.

The earlier external interface v1 incorrectly required smoke_boxes==0 for a
fire image. This independent validator does not mutate that frozen interface
or remove author smoke labels. Training ROI is explicitly class 1 only.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

COUNTS = {'fire': 1000, 'smoke': 500, 'background': 500}
SCOPE = 'external_visual_adaptation_20261007_allowlist'


def validate_document(document):
    if document.get('schema_version') != 2 or document.get('scope') != SCOPE or document.get('immutable') is not True:
        raise ValueError('Allowlist v2 scope or immutability')
    if document.get('dataset') != 'd-fire' or document.get('counts') != COUNTS:
        raise ValueError('Dataset or fixed counts')
    if document.get('roi_positive_classes') != [1]:
        raise ValueError('Smoke cannot supply positive flame ROI')
    dedup = document.get('dedup', {})
    if dedup.get('closed') is not True or dedup.get('unresolved'):
        raise ValueError('Duplicate closure incomplete')
    rows = document.get('rows')
    if not isinstance(rows, list) or len(rows) != 2000:
        raise ValueError('Exactly 2000 reviewed members required')
    quarantine = {r['component_id'] for r in document.get('quarantine', [])}
    counts = Counter()
    for row in rows:
        if type(row.get('training_allowed')) is not int or row['training_allowed'] != 1:
            raise ValueError('Training flag must be integer one')
        if row.get('uncertainty') not in (None, '') or row.get('decision') != 'accept':
            raise ValueError('Uncertain or rejected row cannot be published')
        if not row.get('reviewer', '').strip() or not row.get('evidence', '').strip():
            raise ValueError('Missing visual evidence')
        if row.get('namespace') != 'external2000' or row.get('source') != {'dataset':'d-fire','split':'author_train'}:
            raise ValueError('External author train only')
        if row.get('component_id') in quarantine:
            raise ValueError('Held component included')
        for key in ('image_sha256', 'label_sha256', 'review_record_sha256', 'panel_sha256'):
            if not re.fullmatch('[0-9a-f]{64}', row.get(key, '')):
                raise ValueError('Missing or malformed evidence hash')
        fire, smoke = row.get('fire_boxes'), row.get('smoke_boxes')
        if type(fire) is not int or type(smoke) is not int or fire < 0 or smoke < 0:
            raise ValueError('Invalid original box counts')
        category = row.get('visual_category')
        if type(row.get('image_label')) is not int or (row.get('author_category') is not None and type(row['author_category']) is not int):
            raise ValueError('Label and author class must be integers, not booleans')
        if category == 'fire':
            if fire < 1 or row.get('author_category') != 1 or row.get('image_label') != 1:
                raise ValueError('Fire requires original class 1 evidence')
        elif category == 'smoke':
            if fire or smoke < 1 or row.get('author_category') != 0 or row.get('image_label') != 0:
                raise ValueError('Pure smoke must have no fire boxes')
        elif category == 'background':
            if fire or smoke or row.get('author_category') is not None or row.get('image_label') != 0:
                raise ValueError('Background must have empty original labels')
        else:
            raise ValueError('Unknown visual category')
        counts[category] += 1
    if dict(counts) != COUNTS:
        raise ValueError('Fixed category totals')
    for key in ('member_id', 'component_id', 'image_sha256'):
        if len({r[key].casefold() for r in rows}) != 2000:
            raise ValueError('Duplicate member or component: ' + key)
    return {'pass':True, 'schema_version':2, 'members':2000, 'counts':dict(counts),
            'fire_images_also_with_smoke_boxes':sum(r['visual_category']=='fire' and r['smoke_boxes']>0 for r in rows)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('allowlist')
    args = parser.parse_args()
    print(json.dumps(validate_document(json.loads(Path(args.allowlist).read_text(encoding='utf8')))))


if __name__ == '__main__':
    main()
