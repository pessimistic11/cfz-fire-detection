"""Normalize actual scene observations into conservative, source-bound holds.

Never promote a suspected relation into a confirmed near duplicate. Explicit
completed receipts are used; no image enumeration or automatic visual decision.
"""
from datetime import datetime, timezone

from scripts.dfire_visual_release_20261007.review import OUTPUT, SOURCE, read_csv, sha, write_json
from .rereview import load


def known_scene_evidence():
    members_path = SOURCE / 'attempt3/local_train_audit_members_20261007.csv'
    members = {r['file_name']: r for r in read_csv(members_path)}
    queues = {}
    for directory in OUTPUT.iterdir():
        if directory.is_dir() and not directory.is_symlink() and directory.name.startswith(('fire', 'smoke', 'background', 'reserve', 'full_cross')):
            q = directory / 'queue_20261007.json'
            if q.exists():
                queues.update({r['review_id']: r for r in load(q)})
    paths = [OUTPUT / 'root_scene_component_closure_stage1_20261008.json',
             OUTPUT / 'reserve_cross_pure_smoke/additional_scene_closure_20261008.json',
             OUTPUT / 'reserve_cross_fire/mid_and_tail_scene_closure_20261008.json',
             OUTPUT / 'reserve2_primary_fire/supplemental_scene_closure_20261008.json',
             OUTPUT / 'reserve2_primary_pure_smoke/supplemental_scene_closure_20261008.json',
             OUTPUT / 'reserve2_cross_fire/scene_clues_agent_first192_20261008.json',
             OUTPUT / 'reserve2_selected_cross_fire/scene_clues_20261008.json',
             OUTPUT / 'reserve3_primary_fire/suspected_scene_holds_20261008.json',
             OUTPUT / 'reserve3_primary_fire/suspected_scene_holds_append_20261009.json',
             OUTPUT / 'reserve3_preselected_cross_fire/scene_clues_20261009.json']
    paths += list(OUTPUT.glob('root_scene_component_closure_stage[2-9]_20261008.json'))
    paths += [OUTPUT / role / 'completion_20261008.json' for role in
              ('reserve2_selected_cross_fire', 'reserve3_primary_fire', 'reserve3_primary_pure_smoke',
               'reserve3_selected_cross_fire', 'reserve3_selected_cross_pure_smoke',
               'reserve4_primary_fire', 'reserve4_primary_pure_smoke')]
    for protocol_path in OUTPUT.glob('reserve*protocol_20261008.json'):
        protocol = load(protocol_path)
        primary = OUTPUT / protocol['primary_role']
        for date in ('20261008', '20261009'):
            paths += [primary / f'completion_{date}.json', primary / f'suspected_scene_holds_{date}.json']
        contract = primary / 'reserve_secondary_simplified_contract_20261008.json'
        if contract.exists():
            for role in load(contract)['secondary_roles']:
                for date in ('20261008', '20261009'):
                    paths += [OUTPUT / role['role'] / f'completion_{date}.json',
                              OUTPUT / role['role'] / f'scene_clues_{date}.json']
    paths = list(dict.fromkeys(paths))
    cases, evidence = [], {}
    for path in paths:
        if not path.exists():
            continue
        document = load(path)
        evidence[str(path)] = sha(path)
        incoming = document.get('cases', document.get('lead_results', document.get('near_duplicate_leads', document.get('new_scene_candidate_clues', []))))
        if path.name.startswith('completion_'):
            incoming = document.get('near_duplicate_leads', document.get('new_scene_candidate_clues', []))
        for number, case in enumerate(incoming, 1):
            source_rows = case.get('observed_members', case.get('source_rows', []))
            names = [r['file_name'] for r in source_rows]
            names += [queues[key]['file_name'] for key in case.get('review_ids', []) if key in queues]
            names = list(dict.fromkeys(names))
            if not names:
                raise ValueError('Scene evidence has no frozen source identity: ' + str(path))
            normalized = []
            for name in names:
                row = members[name]
                for supplied in source_rows:
                    if supplied['file_name'] == name:
                        if supplied.get('image_sha256', supplied.get('sha256')) != row['sha256'] or supplied['component_id'] != row['component_id']:
                            raise ValueError('Scene evidence source binding mismatch')
                normalized.append({'file_name': name, 'image_sha256': row['sha256'], 'component_id': row['component_id']})
            description = case.get('evidence', case.get('evidence_english', case.get('visual_basis', case.get('reason', ''))))
            if not description:
                raise ValueError('Scene observation lacks actual evidence')
            cases.append({'case_id': f'{path.parent.name}_{path.stem}_{number:03d}',
                          'evidence': description,
                          'confirmation': case.get('confirmation', case.get('decision', case.get('status', 'suspected_not_proven'))),
                          'observed_members': normalized, 'source_receipt': str(path),
                          'action': 'conservative_component_exclusion'})
        for p, digest in document.get('evidence_files', {}).items() if isinstance(document.get('evidence_files', {}), dict) else ():
            if sha(p) != digest:
                raise ValueError('Completed scene evidence changed')
            evidence[p] = digest
        # The filename erratum is evidence; it does not alter source identities.
        errata = path.with_name('supplemental_scene_closure_name_errata_20261008.json')
        if errata.exists():
            evidence[str(errata)] = sha(errata)
    held_members = {r['file_name']: r for case in cases for r in case['observed_members']}
    evidence[str(members_path)] = sha(members_path)
    return {'cases': cases, 'held_members': list(held_members.values()), 'evidence_files': evidence}


def close_all_known():
    bundle = known_scene_evidence()
    issue_path = OUTPUT / 'post_freeze_duplicate_issue_20261008.json'
    write_json(OUTPUT / 'post_freeze_duplicate_resolution_20261008.json', {
        'status': 'CLOSED_BY_COMPONENT_EXCLUSION', 'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'initial_issue_sha256': sha(issue_path), 'cases': bundle['cases'], 'evidence_files': bundle['evidence_files'],
        'limits': 'All explicitly recorded leads are conservatively excluded. No exhaustive visual uniqueness guarantee, no suspected relation promoted to confirmed near.',
        'training_started': False})
    return {'cases': len(bundle['cases']), 'held_components': len({r['component_id'] for r in bundle['held_members']})}
