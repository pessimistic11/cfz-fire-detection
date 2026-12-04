"""D2: the task contract — official dataset validation separate from per-fit member checks.

The 15 official tasks, the single ALL-membership production task and the external
initialization task are three independent ID spaces. Dij excludes i/j and serves two
directed inner roles over the held folds; Eo excludes o and serves one outer role. Held
sources never enter training membership or ROI access, and every membership list, held
union and update count is re-derived from the official prepared records and compared.
"""
from .common import (CONTRACT, EXTERNAL_TASK, PRODUCTION_TASK, PILOT_TASKS, REST_TASKS,
                     TASK_TABLE, InputError, IsolationError, SchemaFailure, held_members,
                     object_sha, role_map, task_members, updates)
from .data import official_task_expectations, production_task, validate_external_prepared


def task_id_spaces():
    """Three independent ID spaces; a task id must belong to exactly one."""
    return {'official_fits': sorted(TASK_TABLE), 'production': [PRODUCTION_TASK],
            'external': [EXTERNAL_TASK]}


def verify_task_matrix(records):
    """Re-derive the whole 15-task table plus the production task and verify every field."""
    derived = official_task_expectations(records)
    production = production_task(records)
    fold_counts = {}
    for record in records:
        fold_counts[int(record['fold'])] = fold_counts.get(int(record['fold']), 0) + 1
    if fold_counts != {0: 8, 1: 82, 2: 486, 3: 187, 4: 337}:
        raise SchemaFailure('Source fold counts changed: %s' % fold_counts)
    for task, row in derived.items():
        expected_held = sum(fold_counts[fold] for fold in row['excluded_folds'])
        if row['n_held'] != expected_held:
            raise SchemaFailure('Held union mismatch: ' + task)
        if set(row['train_members']) & set(row['held_members']):
            raise IsolationError('Held members inside the training side: ' + task)
        if len(row['train_members']) + len(row['held_members']) != CONTRACT['official_members']:
            raise SchemaFailure('Membership partition incomplete: ' + task)
    pilot_rows = [derived[task] for task in PILOT_TASKS]
    rest_rows = [derived[task] for task in REST_TASKS]
    pilot_updates = sum(row['updates'] for row in pilot_rows)
    rest_updates = sum(row['updates'] for row in rest_rows)
    if pilot_updates != 6180 or rest_updates != 21480 or pilot_updates + rest_updates != 27660:
        raise SchemaFailure('Pilot/rest update split: %d/%d' % (pilot_updates, rest_updates))
    roles = role_map()
    if len(roles) != 15:
        raise SchemaFailure('Role table size')
    inner_roles = sorted(role for task in roles for role, _ in roles[task] if role.startswith('inner_'))
    outer_roles = sorted(role for task in roles for role, _ in roles[task] if role.startswith('outer_'))
    if len(inner_roles) != 20 or len(set(inner_roles)) != 20:
        raise SchemaFailure('Directed inner role count: %d' % len(inner_roles))
    if outer_roles != [f'outer_o{outer}' for outer in range(5)]:
        raise SchemaFailure('Outer role set: %s' % outer_roles)
    return {'tasks': derived, 'production': production, 'fold_counts': fold_counts,
            'pilot_updates': pilot_updates, 'rest_updates': rest_updates,
            'inner_roles': inner_roles, 'outer_roles': outer_roles,
            'members_sha256': object_sha({task: row['train_members'] for task, row in sorted(derived.items())})}


def verify_fit_membership(row, records):
    """One fit: member order, exclusion, held union and update count re-derived and compared."""
    task = row['task']
    excluded = list(row['excluded_folds'])
    members = task_members(records, excluded)
    held = held_members(records, excluded)
    if members != row['train_members']:
        raise SchemaFailure('Training membership order changed: ' + task)
    if held != row['held_members']:
        raise SchemaFailure('Held membership order changed: ' + task)
    if row['updates'] != updates(len(members)):
        raise SchemaFailure('Update count: ' + task)
    if set(members) & set(held):
        raise IsolationError('Held member inside training membership: ' + task)
    return {'task': task, 'n_train': len(members), 'n_held': len(held), 'updates': row['updates']}


def verify_role_slices(row, records):
    """Dij: each directed inner role receives only its own fold from the held union."""
    roles = role_map()[row['task']]
    fold_of = {record['file_name']: int(record['fold']) for record in records}
    slices = {}
    covered = set()
    for role, fold in roles:
        expected = {name for name, value in fold_of.items() if value == fold}
        covered |= expected
        slices[role] = sorted(expected)
    if covered != set(row['held_members']):
        raise SchemaFailure('Role slices are not exactly the held union: ' + row['task'])
    for role, fold in roles:
        if any(fold_of[name] != fold for name in slices[role]):
            raise SchemaFailure('Role slice carries a foreign fold: ' + role)
    return slices


def verify_held_isolation(row, records):
    """Held sources never enter training membership or ROI access."""
    held = set(row['held_members'])
    members = set(row['train_members'])
    for record in records:
        if record['file_name'] in held:
            if record['file_name'] in members:
                raise IsolationError('Held member in the training side: ' + row['task'])
    roi_members = {record['file_name'] for record in records
                   if record['file_name'] in members and record['label'] == 1}
    if roi_members & held:
        raise IsolationError('Held member supplies ROI supervision: ' + row['task'])
    return {'held_excluded_from_train': True, 'held_excluded_from_roi': True}


def verify_external_task(manifest):
    """The external initialization is its own ID space and may only use external members."""
    summary = validate_external_prepared(manifest)
    task = manifest['task']
    if task['task'] != EXTERNAL_TASK or task.get('official_labels_used') is not False:
        raise SchemaFailure('External task space')
    return summary


def verify_three_spaces(records, external_manifest):
    """All three ID spaces verified together; the external side never touches official records."""
    matrix = verify_task_matrix(records)
    external = verify_external_task(external_manifest)
    official_names = {record['file_name'] for record in records}
    external_names = {record['file_name'] for record in external_manifest['records']}
    if official_names & external_names:
        raise IsolationError('External and official member overlap')
    return {'official_tasks': len(matrix['tasks']), 'production_updates': matrix['production']['updates'],
            'external': external}
