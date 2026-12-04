"""Read-only audit progress and conservative upper bounds, never a release gate."""
import json
from collections import Counter

from scripts.dfire_visual_release_20261007.review import OUTPUT, SOURCE, read_csv


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def summarize():
    members = {r['file_name']: r for r in read_csv(SOURCE / 'attempt3/local_train_audit_members_20261007.csv')}
    held = set(load(OUTPUT / 'selection_preview_20261007.json')['quarantine'])
    queue, first, second, roles = {}, {}, {}, {}
    base = ('fire_a', 'fire_b', 'smoke', 'background', 'fire_c', 'fire_d', 'smoke_b')
    reserves = [load(p) for p in sorted(OUTPUT.glob('reserve*protocol_20261008.json'))]
    first_roles = list(base) + [p['primary_role'] for p in reserves]
    second_roles = ['full_cross_fire_a', 'full_cross_fire_b', 'full_cross_pure_smoke',
                    'reserve_cross_fire_tail'] + [p['secondary_role'] for p in reserves]
    for protocol in reserves:
        simplified = OUTPUT / protocol['primary_role'] / 'reserve_secondary_simplified_contract_20261008.json'
        if simplified.exists():
            second_roles.extend(r['role'] for r in load(simplified)['secondary_roles'])
    for names, observations in ((first_roles, first), (second_roles, second)):
        for role in dict.fromkeys(names):
            path = OUTPUT / role
            if not path.exists():
                roles[role] = {'recorded': 0}
                continue
            rows = load(path / 'queue_20261007.json')
            queue.update({r['review_id']: r for r in rows})
            seen = [r for p in sorted(path.glob('review_*_20261007.json')) for r in load(p)['observations']]
            observations.update({r['review_id']: r for r in seen})
            roles[role] = {'queued': len(rows), 'recorded': len(seen),
                           'decisions': dict(Counter(r['decision'] for r in seen))}
    for observations in (first, second):
        for key, row in observations.items():
            if row['decision'] != 'accept':
                held.add(queue[key]['component_id'])
    for case in load(OUTPUT / 'root_additional_duplicate_observations_20261008.json')['cases']:
        held.update(members[name]['component_id'] for name in case[:-1])
    for pattern in ('residual_pair_panel_*_20261008.json', 'residual_scene_panel_*_20261008.json',
                    'residual_adjacent_panel_*_20261008.json'):
        for path in OUTPUT.glob(pattern):
            doc = load(path)
            rows = doc.get('members', []) + doc.get('rows', [])
            held.update(members[r['file_name']]['component_id'] for r in rows)
    root_stage = OUTPUT / 'root_scene_component_closure_stage1_20261008.json'
    if root_stage.exists():
        for case in load(root_stage)['cases']:
            held.update(r['component_id'] for r in case['observed_members'])
    for role in first_roles + second_roles:
        for path in (OUTPUT / role).glob('*scene_closure_20261008.json'):
            doc = load(path)
            for case in doc.get('cases', []):
                held.update(r['component_id'] for r in case['observed_members'])
            for item in doc.get('conservative_component_exclusions', []):
                held.add(item if isinstance(item, str) else item['component_id'])
    for role in first_roles + second_roles:
        completion = OUTPUT / role / 'completion_20261008.json'
        if completion.exists():
            doc = load(completion)
            for key in ('near_duplicate_leads', 'new_scene_candidate_clues'):
                for case in doc.get(key, []):
                    held.update(queue[r]['component_id'] for r in case.get('review_ids', []) if r in queue)
    from .scene_evidence import known_scene_evidence
    held.update(r['component_id'] for r in known_scene_evidence()['held_members'])
    actual, pending = Counter(), Counter()
    for key, row in first.items():
        source = queue[key]
        if row['decision'] != 'accept' or source['component_id'] in held:
            continue
        if source['category'] == 'background' or key in second and second[key]['decision'] == 'accept':
            actual[source['category']] += 1
        elif key not in second:
            pending[source['category']] += 1
    return {'status': 'PRELIMINARY_UNVERIFIED_NOT_RELEASED', 'roles': roles,
            'both_reviewed_or_original_background_after_known_holds': dict(actual),
            'pending_second_first_accept_maximum_increment': dict(pending),
            'maximum_if_all_pending_second_accept': dict(actual + pending),
            'held_components': len(held),
            'limits': 'Source and evidence hashes must be independently verified by rereview/release before publication; pending scene leads are already conservatively held here.'}


if __name__ == '__main__':
    print(json.dumps(summarize(), ensure_ascii=True))
