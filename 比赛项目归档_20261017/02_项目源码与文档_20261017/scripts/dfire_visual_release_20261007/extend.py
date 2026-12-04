"""Append the next fixed component-hash review tranche, never rewrite queues."""
import hashlib
import json

from .review import EXPECTED, OUTPUT, SOURCE, read_csv, sha, write_json


def extend():
    for path, digest in EXPECTED.items():
        if sha(SOURCE / path) != digest:
            raise ValueError('Preparation input changed')
    protocol = json.loads((OUTPUT / 'review_protocol_20261007.json').read_text(encoding='utf8'))
    queue = SOURCE / 'attempt3/canonical_visual_review_queue_20261007.csv'
    if sha(queue) != protocol['inputs'][str(queue)]:
        raise ValueError('Canonical queue changed')
    holds = {r['component_id'] for r in read_csv(SOURCE / 'additional_component_holds_20261007.csv')}
    rows = [r for r in read_csv(queue) if not r['quarantine_reasons'] and r['component_id'] not in holds and r['exif_orientation'] == '1']
    for row in rows:
        row['selection_key'] = hashlib.sha256(('dfire-20261007\0' + row['component_id']).encode()).hexdigest()
    rows.sort(key=lambda r: (r['selection_key'], r['component_id']))
    definition = [('fire_c', 'fire', 1401, 1800), ('fire_d', 'fire', 1801, 2200), ('smoke_b', 'pure_smoke', 801, 1200)]
    receipt = {'reason': 'Conservative semantic exclusions and newly suspected video components require further fixed-order review buffers.',
               'original_protocol_sha256': sha(OUTPUT / 'review_protocol_20261007.json'), 'tranches': [],
               'selection_unchanged': True, 'no_quota_relaxation': True}
    for shard, category, start, end in definition:
        pool = [r for r in rows if r['category'] == category]
        chosen = [dict(r, category_rank=rank, review_id=f'{category}_{rank:04d}', shard=shard)
                  for rank, r in enumerate(pool, 1) if start <= rank <= end]
        if len(chosen) != end - start + 1:
            raise ValueError('Insufficient fixed-order buffer')
        directory = OUTPUT / shard
        directory.mkdir(exist_ok=False)
        write_json(directory / 'queue_20261007.json', chosen)
        receipt['tranches'].append({'shard': shard, 'category': category, 'start': start, 'end': end,
                                    'queue_sha256': sha(directory / 'queue_20261007.json')})
    write_json(OUTPUT / 'review_extension_20261007.json', receipt)


if __name__ == '__main__':
    extend()
