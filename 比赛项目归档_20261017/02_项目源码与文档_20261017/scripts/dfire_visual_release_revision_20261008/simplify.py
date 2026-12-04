"""Prospective positive-only second review; preserve all actual old observations."""
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from scripts.dfire_visual_release_20261007.review import OUTPUT, SOURCE, read_csv, sha, write_json

AUTHORIZATION = Path(__file__).resolve().parents[2] / 'docs/coordination/D-Fire白名单审核流程精简修订_20261008.md'
MODE = 'ACCEPTED_UNHELD_ONLY_USER_SIMPLIFICATION_20261008'


def load(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def required_members(rows, first, contract, evidence):
    if contract['mode'] != MODE or contract['authorization_path'] != str(AUTHORIZATION):
        raise ValueError('Simplified review authorization mismatch')
    if sha(AUTHORIZATION) != contract['authorization_sha256']:
        raise ValueError('Simplified review authorization changed')
    members_path = SOURCE / 'attempt3/local_train_audit_members_20261007.csv'
    if sha(members_path) != contract['source_members_sha256']:
        raise ValueError('Simplified hold source changed')
    members = {r['file_name']: r for r in read_csv(members_path)}
    held = set()
    for item in contract['held_members']:
        source = members[item['file_name']]
        if item['image_sha256'] != source['sha256'] or item['component_id'] != source['component_id']:
            raise ValueError('Simplified component hold source mismatch')
        held.add(source['component_id'])
    if held and not contract['hold_evidence']:
        raise ValueError('Simplified component holds lack bound evidence')
    for path, digest in contract['hold_evidence'].items():
        if sha(path) != digest:
            raise ValueError('Simplified component hold evidence changed')
        evidence[path] = digest
    evidence[str(AUTHORIZATION)] = sha(AUTHORIZATION)
    evidence[str(members_path)] = sha(members_path)
    required = {k for k, row in rows.items()
                if first[k]['decision'] == 'accept' and row['component_id'] not in held}
    if required != set(contract['required_members']):
        raise ValueError('Simplified second review omitted an eligible first acceptance')
    excluded = {k: ('held_component' if row['component_id'] in held else 'primary_' + first[k]['decision'])
                for k, row in rows.items() if k not in required}
    if excluded != contract['excluded_members']:
        raise ValueError('Simplified first exclusions changed')
    return required, held


def prepare(primary_role, compact_role, held_members, hold_evidence, existing_roles=()):
    from .rereview import read_reviews
    if any(not re.fullmatch(r'reserve[0-9]*_[a-z_]+', name) for name in (primary_role, compact_role)):
        raise ValueError('Simplified role must be an explicit safe leaf')
    primary = OUTPUT / primary_role
    rows = {r['review_id']: r for r in load(primary / 'queue_20261007.json')}
    source_rows = {k: {x: v for x, v in r.items() if x != 'first_reviewer'} for k, r in rows.items()}
    first_evidence = {}
    first = read_reviews(primary, source_rows, {k: {'reviewer': 'UNREVIEWED'} for k in rows}, first_evidence)
    contract_path = primary / 'reserve_secondary_simplified_contract_20261008.json'
    compact = OUTPUT / compact_role
    if contract_path.exists() or compact.exists():
        raise FileExistsError('Simplified scope already exists; never overwrite')
    members_path = SOURCE / 'attempt3/local_train_audit_members_20261007.csv'
    held = {r['component_id'] for r in held_members}
    required = {k for k, r in rows.items() if first[k]['decision'] == 'accept' and r['component_id'] not in held}
    roles, covered = [], set()
    for name in existing_roles:
        directory = OUTPUT / name
        actual = [r['review_id'] for p in sorted(directory.glob('review_*_20261007.json'))
                  for r in load(p)['observations']]
        if covered.intersection(actual) or len(actual) != len(set(actual)) or not set(actual).issubset(rows):
            raise ValueError('Actual prior second coverage overlaps or differs')
        if actual:
            role_rows = {r['review_id']: {x: v for x, v in r.items() if x != 'first_reviewer'}
                         for r in load(directory / 'queue_20261007.json')}
            read_reviews(directory, role_rows, first, {}, active_members=actual)
            roles.append({'role': name, 'members': actual, 'queue_sha256': sha(directory / 'queue_20261007.json')})
            covered.update(actual)
    missing = [k for k in rows if k in required and k not in covered]
    contract = {'version': 2, 'mode': MODE, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
                'authorization_path': str(AUTHORIZATION), 'authorization_sha256': sha(AUTHORIZATION),
                'source_members_sha256': sha(members_path), 'primary_evidence': first_evidence,
                'held_members': held_members, 'hold_evidence': hold_evidence,
                'required_members': sorted(required),
                'excluded_members': {k: ('held_component' if r['component_id'] in held else 'primary_' + first[k]['decision'])
                                     for k, r in rows.items() if k not in required},
                'secondary_roles': roles,
                'limits': 'Unreviewed old rows remain preserved; only actual second observations count.'}
    old = primary / 'reserve_secondary_contract_20261008.json'
    if old.exists():
        contract['prior_contract'] = {'path': str(old), 'sha256': sha(old)}
    required_members(source_rows, first, contract, {})
    if missing:
        compact.mkdir()
        write_json(compact / 'queue_20261007.json', [dict(rows[k], shard=compact_role, first_reviewer=first[k]['reviewer']) for k in missing])
        roles.append({'role': compact_role, 'members': missing, 'queue_sha256': sha(compact / 'queue_20261007.json')})
    write_json(contract_path, contract)
    return {'primary_count': len(rows), 'required_second': len(required), 'already_reviewed': len(covered),
            'new_second_queue': len(missing), 'excluded_without_additional_second': len(rows) - len(required)}
