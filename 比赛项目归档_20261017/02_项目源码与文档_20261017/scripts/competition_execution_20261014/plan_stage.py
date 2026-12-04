"""plan: fixed shard layout over the frozen member list (I/O organisation only).

Formal mode arranges the 5313 official members by original file name (Unicode ascending)
into 11 shards of 512/512/.../193. Engineering mode arranges a supplied absolute image
array (the frozen 31 training anchors) by file name into the fixed 16+15 split. The plan
only organises references: it never reads pixel data, never scores anything and never
changes the per-image 21-view / 8+8+5 forward.
"""
from pathlib import Path

from .common import (ANCHOR_SPLIT, C1_ENTRY_MODULE, C1_PACKAGE_DEFAULT, C1_THRESHOLD_REPR,
                     FORMAL_PER_SHARD, FORMAL_SHARD_COUNT, InputError, TEST_MANIFEST_COUNT,
                     TEST_MANIFEST_SHA, check_equal, now_utc, object_sha, read, sha, write)

PLAN_SCOPE = 'competition_execution_20261014_plan'


def _basename_guard(name, what):
    if not isinstance(name, str) or not name or Path(name).name != name or \
            '/' in name or '\\' in name or ':' in name:
        raise InputError('%s is not a plain file name: %r' % (what, name))


def _block_split(count, split):
    if sum(split) != count:
        raise InputError('Split %r does not sum to %d' % (split, count))
    if any(part <= 0 for part in split):
        raise InputError('Split parts must be positive: %r' % (split,))
    blocks, start = [], 0
    for part in split:
        blocks.append((start, start + part))
        start += part
    return blocks


def build_plan(*, mode, manifest_path=None, images_root=None, images_path=None, members_path=None,
               split=None, out_path, expect_count=None, expect_manifest_sha=TEST_MANIFEST_SHA,
               package=C1_PACKAGE_DEFAULT, compute_missing_members=False):
    """Build and persist the plan document; every member SHA binding is materialised here."""
    if mode == 'formal':
        if not manifest_path or not images_root:
            raise InputError('Formal plan needs --manifest and --images-root')
        expect_count = TEST_MANIFEST_COUNT if expect_count is None else expect_count
        manifest = read(manifest_path)
        records = manifest.get('records')
        if not isinstance(records, list):
            raise InputError('Manifest records missing')
        check_equal(manifest.get('count'), len(records), 'Manifest internal count')
        check_equal(len(records), expect_count, 'Manifest member count')
        names, member_shas = [], {}
        for record in records:
            name = record['file_name']
            _basename_guard(name, 'Manifest member')
            if name in member_shas:
                raise InputError('Duplicate manifest member: ' + name)
            member_shas[name] = record['sha256']
            names.append(name)
        manifest_binding = {'path': str(Path(manifest_path).resolve()),
                            'sha256': sha(manifest_path), 'count': len(records)}
        images_root = Path(images_root).resolve()
        split = [FORMAL_PER_SHARD] * (FORMAL_SHARD_COUNT - 1) + \
                [expect_count - FORMAL_PER_SHARD * (FORMAL_SHARD_COUNT - 1)]
        if len(split) != FORMAL_SHARD_COUNT or split[-1] != 193:
            raise InputError('Formal split must be 512x10 + 193 for 5313 members')
    elif mode == 'engineering':
        if not images_path:
            raise InputError('Engineering plan needs --images (absolute paths array)')
        if not split:
            raise InputError('Engineering plan needs --split, e.g. 16,15')
        paths_in = read(images_path)
        if not isinstance(paths_in, list) or not paths_in:
            raise InputError('Images array must be a non-empty JSON list')
        paths_in = [Path(item) for item in paths_in]
        if any(not path.is_absolute() for path in paths_in):
            raise InputError('Images array entries must be absolute paths')
        names = [path.name for path in paths_in]
        if len(set(names)) != len(names):
            raise InputError('Images array has duplicate file names')
        if members_path:
            spec = read(members_path)
            member_shas = {}
            for name, digest in spec.get('sha256', {}).items():
                member_shas[name] = digest
            if sorted(spec.get('names', [])) != sorted(names):
                raise InputError('Members spec names differ from the images array')
        elif compute_missing_members:
            member_shas = {}
            for path in paths_in:
                if not path.is_file():
                    raise InputError('Missing image for member binding: ' + str(path))
                member_shas[path.name] = sha(path)
        else:
            raise InputError('Engineering plan needs --members (name+sha spec) '
                             'or --compute-members for synthetic self-binding')
        if expect_count is not None:
            check_equal(len(names), expect_count, 'Image count')
        images_root = str(Path(paths_in[0]).parent.resolve())
        manifest_binding = {'path': None, 'sha256': None, 'count': None}
        if split is None:
            split = list(ANCHOR_SPLIT)
    else:
        raise InputError('Unknown plan mode: ' + str(mode))
    order = sorted(range(len(names)), key=lambda index: names[index])
    ordered = [names[index] for index in order]
    shards = []
    for index, (start, stop) in enumerate(_block_split(len(ordered), split)):
        shard_names = ordered[start:stop]
        if shard_names != sorted(shard_names):
            raise InputError('Shard members must be in ascending name order')
        members = [[name, member_shas[name]] for name in shard_names]
        if mode == 'formal':
            shard_paths = [str((Path(images_root) / name).resolve()) for name in shard_names]
        else:
            by_name = {path.name: str(path.resolve()) for path in paths_in}
            shard_paths = [by_name[name] for name in shard_names]
        shards.append({'index': index, 'name': 'shard_%02d' % index, 'count': len(shard_names),
                       'names': shard_names, 'names_sha256': object_sha(shard_names),
                       'members': members, 'members_sha256': object_sha(members),
                       'paths': shard_paths})
    plan = {'schema_version': 1, 'scope': PLAN_SCOPE, 'mode': mode, 'created_at_utc': now_utc(),
            'expect_count': len(ordered), 'split': split, 'shard_count': len(shards),
            'per_shard': split[0],
            'manifest': manifest_binding,
            'images_root': str(images_root),
            'entry': {'module': C1_ENTRY_MODULE, 'package': str(package),
                      'candidate': 'C1', 'threshold_repr': C1_THRESHOLD_REPR},
            'names_sha256': object_sha(ordered),
            'paths_sha256': object_sha([path for shard in shards for path in shard['paths']]),
            'shards': shards}
    if mode == 'formal':
        check_equal(plan['manifest']['sha256'], expect_manifest_sha, 'Frozen test manifest SHA')
    validate_plan(plan, formal_manifest_sha=expect_manifest_sha if mode == 'formal' else None)
    write(out_path, plan)
    return plan


def validate_plan(plan, *, formal_manifest_sha=None):
    """Internal consistency of the plan; identity constants are re-checked, not trusted."""
    if plan.get('schema_version') != 1 or plan.get('scope') != PLAN_SCOPE:
        raise InputError('Plan scope/schema')
    mode = plan.get('mode')
    if mode not in ('formal', 'engineering'):
        raise InputError('Plan mode')
    shards = plan.get('shards')
    if not isinstance(shards, list) or len(shards) != plan.get('shard_count'):
        raise InputError('Plan shard count')
    if [shard.get('index') for shard in shards] != list(range(len(shards))):
        raise InputError('Plan shard indices')
    split = plan.get('split')
    if not isinstance(split, list) or len(split) != len(shards):
        raise InputError('Plan split list')
    check_equal(plan.get('entry', {}).get('module'), C1_ENTRY_MODULE, 'Entry module')
    check_equal(plan.get('entry', {}).get('threshold_repr'), C1_THRESHOLD_REPR, 'Threshold repr')
    if mode == 'formal':
        if formal_manifest_sha is not None:
            check_equal(plan.get('manifest', {}).get('sha256'), formal_manifest_sha,
                        'Formal plan manifest SHA')
        check_equal(split, [FORMAL_PER_SHARD] * (FORMAL_SHARD_COUNT - 1) + [193], 'Formal split')
        check_equal(len(shards), FORMAL_SHARD_COUNT, 'Formal shard count')
    seen = set()
    ordered = []
    for shard, expected_count in zip(shards, split):
        names = shard.get('names')
        if not isinstance(names, list) or len(names) != expected_count:
            raise InputError('Shard %s count != split' % shard.get('name'))
        if shard.get('count') != expected_count:
            raise InputError('Shard %s declared count' % shard.get('name'))
        if names != sorted(names):
            raise InputError('Shard %s names not ascending' % shard.get('name'))
        check_equal(shard.get('names_sha256'), object_sha(names), 'Shard names SHA %s' % shard['name'])
        members = shard.get('members')
        if not isinstance(members, list) or [item[0] for item in members] != names:
            raise InputError('Shard %s members' % shard.get('name'))
        check_equal(shard.get('members_sha256'), object_sha(members), 'Shard members SHA %s' % shard['name'])
        paths = shard.get('paths')
        if not isinstance(paths, list) or len(paths) != len(names):
            raise InputError('Shard %s paths' % shard.get('name'))
        for name, path in zip(names, paths):
            _basename_guard(name, 'Shard member')
            if Path(path).name != name:
                raise InputError('Shard path does not end in its member name: %s' % path)
            if name in seen:
                raise InputError('Duplicate member across shards: ' + name)
            seen.add(name)
            ordered.append(name)
    check_equal(len(ordered), plan.get('expect_count'), 'Plan total count')
    check_equal(ordered, sorted(ordered), 'Plan global name order')
    check_equal(plan.get('names_sha256'), object_sha(ordered), 'Plan names SHA')
    check_equal(plan.get('paths_sha256'),
                object_sha([path for shard in shards for path in shard['paths']]), 'Plan paths SHA')
    return plan
