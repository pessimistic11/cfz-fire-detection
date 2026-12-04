"""Append fixed author-train reserves and bind actual, distinct review actors.

Existing queues, reviews, and failed previews remain immutable. The caller may
prepare a tranche only within the already authorized local semantic audit.
"""
import hashlib
import json
import re
from datetime import datetime, timezone

from scripts.dfire_visual_release_20261007.review import OUTPUT, SOURCE, read_csv, sha, write_json


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def prepare_primary(category, start, end, primary_role, secondary_role, protocol_name):
    if (any(not re.fullmatch(r'reserve[0-9]*_[a-z_]+', role) for role in (primary_role, secondary_role))
            or not re.fullmatch(r'reserve[0-9]*_[a-z_]+_protocol_20261008.json', protocol_name)):
        raise ValueError('Reserve paths must be explicit local leaf names')
    if category not in ('fire', 'pure_smoke') or not 1 <= start <= end:
        raise ValueError('Invalid reserve category or ranks')
    canonical = SOURCE / 'attempt3/canonical_visual_review_queue_20261007.csv'
    original = load(OUTPUT / 'review_protocol_20261007.json')
    if sha(canonical) != original['inputs'][str(canonical)]:
        raise ValueError('Canonical source changed')
    holds_path = SOURCE / 'additional_component_holds_20261007.csv'
    if sha(holds_path) != original['inputs']['additional_component_holds_20261007.csv']:
        raise ValueError('Canonical component holds changed')
    held = {r['component_id'] for r in read_csv(holds_path)}
    pool = [r for r in read_csv(canonical) if r['category'] == category
            and not r['quarantine_reasons'] and r['exif_orientation'] == '1'
            and r['component_id'] not in held]
    for row in pool:
        row['selection_key'] = hashlib.sha256(('dfire-20261007\0' + row['component_id']).encode()).hexdigest()
    pool.sort(key=lambda r: (r['selection_key'], r['component_id']))
    if end > len(pool):
        raise ValueError('Author-train reserve exhausted; cannot relax quota')
    parent_role = 'fire_d' if category == 'fire' else 'smoke_b'
    target = OUTPUT / primary_role
    protocol_path = OUTPUT / protocol_name
    if target.exists() or (OUTPUT / secondary_role).exists() or protocol_path.exists():
        raise FileExistsError('Reserve already exists; preserve prior attempt')
    rows = [dict(row, category_rank=rank, review_id=f'{category}_{rank:04d}',
                 shard=primary_role, first_reviewer='UNREVIEWED')
            for rank, row in enumerate(pool, 1) if start <= rank <= end]
    target.mkdir()
    write_json(target / 'queue_20261007.json', rows)
    write_json(protocol_path, {
        'version': 1, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'original_queue_sha256': sha(OUTPUT / parent_role / 'queue_20261007.json'),
        'canonical_queue_sha256': sha(canonical), 'category': category,
        'fixed_rank_start': start, 'fixed_rank_end': end,
        'rows_identity': [r['review_id'] for r in rows],
        'primary_role': primary_role, 'secondary_role': secondary_role,
        'primary_queue_sha256': sha(target / 'queue_20261007.json'),
        'reason': 'Next fixed component-hash tranche; actual first and independent second review required.',
        'training_allowed': 0, 'no_training_started': True,
    })
    return len(rows)


def prepare_secondary(primary_role, secondary_role):
    if any(not re.fullmatch(r'reserve[0-9]*_[a-z_]+', role) for role in (primary_role, secondary_role)):
        raise ValueError('Reserve paths must be explicit local leaf names')
    primary = OUTPUT / primary_role
    secondary = OUTPUT / secondary_role
    rows = load(primary / 'queue_20261007.json')
    observations = {}
    evidence = {}
    for path in sorted(primary.glob('review_*_20261007.json')):
        for row in load(path)['observations']:
            if row['review_id'] in observations:
                raise ValueError('Repeated primary observation')
            observations[row['review_id']] = row
    if len(rows) != len(observations) or {r['review_id'] for r in rows} != set(observations):
        raise ValueError('Primary must actually finish before second queue is created')
    for row in rows:
        obs = observations[row['review_id']]
        if obs['image_sha256'] != row['sha256'] or obs['label_sha256'] != row['label_sha256']:
            raise ValueError('Primary source mismatch')
    for path in sorted(primary.iterdir()):
        if path.is_file():
            evidence[str(path)] = sha(path)
    contract = primary / 'reserve_secondary_contract_20261008.json'
    if secondary.exists() or contract.exists():
        raise FileExistsError('Second queue or contract already exists; do not overwrite')
    secondary.mkdir()
    # Only identities and source bindings are passed on; no first decisions.
    write_json(secondary / 'queue_20261007.json', [dict(row, shard=secondary_role,
               first_reviewer=observations[row['review_id']]['reviewer']) for row in rows])
    write_json(contract, {
        'version': 1, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'primary_evidence': evidence,
        'secondary_queue_sha256': sha(secondary / 'queue_20261007.json'),
        'primary_role': primary_role, 'secondary_role': secondary_role,
        'membership': [r['review_id'] for r in rows],
        'policy': 'Actual distinct review actors required; first decisions are not copied.',
    })
    return len(rows)
