"""Stage D/E contract: the external-initialization branch, its schemas, states and gates.

Plan: docs/coordination/达标候选交付与F1继续提升执行计划_20261007.md §7. Two strict schemas
(external2000/5 epochs and official1100/20 epochs), external data separated by namespace with
same-name collisions refused, states RUNNING -> TRAINED -> SCORED -> VERIFIED where a failed
scoring never leaves a reusable VERIFIED, and the shared external initialization may contain
only deduplicated external data (never official labels). The old 1100/864 CONTRACT, the old
prepared validator and the old cache reader are reused as they are, never relaxed.

Nothing here starts paid work: the GPU stages refuse to run until a confirmed range and an
execution seal exist (exit 4), exactly like the delivery's A-stage stop condition.
"""
import shutil
from pathlib import Path

# The delivery module owns the strict JSON/hash/exit-code primitives; this scope reuses them.
from scripts.f1_candidate_delivery_20261007.common import (  # noqa: F401 - re-exported on purpose
    CONTRACT as OFFICIAL_CONTRACT, EXIT_BUDGET, EXIT_ENVIRONMENT, EXIT_INPUT, EXIT_OK, FROZEN,
    BudgetFailure, DeliveryError, EnvironmentFailure, InputError, IsolationError, NumericFailure,
    TrainingFailure, check_sha, environment, guarded, now_utc, object_sha, read, require, sha, write)

SCOPE = 'external_visual_adaptation_20261007'
EXTERNAL_NAMESPACE = 'external2000'
OFFICIAL_NAMESPACE = 'official1100'
NAMESPACES = (OFFICIAL_NAMESPACE, EXTERNAL_NAMESPACE)

# Dataset gate: only D-Fire may feed this branch; DFS/Indoor/OpenFire and author test never do.
EXTERNAL_DATASET = 'd-fire'
FORBIDDEN_DATASETS = ('dfs', 'indoor', 'openfire', 'author_test', 'test')
AUTHOR_CATEGORIES = {0: 'smoke', 1: 'fire'}
BACKGROUND_AUTHOR_CATEGORY = None      # background members carry no author box class
VISUAL_CATEGORIES = ('fire', 'smoke', 'background')
ALLOWLIST_COUNTS = {'fire': 1000, 'smoke': 500, 'background': 500}
ALLOWLIST_TOTAL = 2000

CONTRACT = {
    'scope': SCOPE,
    'seed': OFFICIAL_CONTRACT['seed'],
    'microbatch': OFFICIAL_CONTRACT['microbatch'],
    'views': OFFICIAL_CONTRACT['views'],
    'image_size': OFFICIAL_CONTRACT['image_size'],
    'roi_loss_weight': OFFICIAL_CONTRACT['roi_loss_weight'],
    'last_blocks': OFFICIAL_CONTRACT['last_blocks'],
    'head_lr': OFFICIAL_CONTRACT['head_lr'],
    'backbone_lr': OFFICIAL_CONTRACT['backbone_lr'],
    'weight_decay': OFFICIAL_CONTRACT['weight_decay'],
    'warmup_fraction': OFFICIAL_CONTRACT['warmup_fraction'],
    'autocast': OFFICIAL_CONTRACT['autocast'],
    'tf32': OFFICIAL_CONTRACT['tf32'],
    'attention': OFFICIAL_CONTRACT['attention'],
    'siglip_revision': OFFICIAL_CONTRACT['siglip_revision'],
    'external_epochs': 5,
    'external_members': ALLOWLIST_TOTAL,
    'external_image_passes': 10000,          # 2000 x 5, frozen by the plan
    'external_updates': 1250,                # ceil(2000/8) x 5
    'official_epochs': OFFICIAL_CONTRACT['epochs'],
    'official_members': 1100,
    'official_image_passes': 22000,
    'official_updates': 2760,
    'roi_positive_classes': [1],             # class 1 = fire; smoke boxes are never fire ROI
    'roi_class_note': 'only author class 1 (fire) boxes provide the ROI positive loss; '
                      'class 0 (smoke) boxes are never used as fire ROI',
    'temporary_head': 'discarded after the external initialization; every official task rebuilds '
                      'the head from the frozen seed and must reproduce the frozen head initial SHA',
    'external_init_data': 'deduplicated external data only; official labels never pretrain the '
                          'shared initialization',
    'search_policy': 'no search over external epochs, member count, class ratio or learning rate',
}
PHASES = ('RUNNING', 'TRAINED', 'SCORED', 'VERIFIED')
TOLERANCES = {'logit': 1e-4, 'loss': 1e-5, 'parameter': 1e-6, 'speedup_min': 1.20}
TASKS = ('PRETRAIN_EXTERNAL2000', 'OFFICIAL_VISUAL_VEXTERNAL')
EXTERNAL_TASK = TASKS[0]
OFFICIAL_TASK = TASKS[1]

# Capacity: the external prefix payload is 21 x 576 x 768 x float32 per image (plan §9).
PREFIX_BYTES_PER_IMAGE = 21 * 576 * 768 * 4
EXTERNAL_PREFIX_BYTES = ALLOWLIST_TOTAL * PREFIX_BYTES_PER_IMAGE      # 74_317_824_000
MIN_NEW_FREE_BYTES = 90 * 1000 ** 3                                   # plan: >= 90 GB before building
DISK_HEADROOM_BYTES = 15 * 1000 ** 3


class CapacityFailure(BudgetFailure):
    """Capacity/authorization stop; the plan's exit code 4."""
    exit_code = EXIT_BUDGET


class AuthorizationFailure(BudgetFailure):
    """A paid stage without a confirmed range and seal; the plan's exit code 4."""
    exit_code = EXIT_BUDGET


class SchemaFailure(InputError):
    """A schema that would silently relax the frozen contracts; the plan's exit code 2."""
    exit_code = EXIT_INPUT


def updates(members, epochs):
    import math
    return math.ceil(members / CONTRACT['microbatch']) * epochs


def namespace_members(names, namespace):
    """Names are namespaced; a name from another namespace can never enter a member table."""
    if namespace not in NAMESPACES:
        raise InputError('Unknown namespace: ' + str(namespace))
    return {f'{namespace}/{name}' for name in names}


def refuse_collisions(external_names, official_names):
    """External and official members must never share a name (plan §7)."""
    collision = sorted(set(external_names) & set(official_names))
    if collision:
        raise IsolationError('Namespace member collision: ' + ','.join(collision[:5]))
    return True


def dataset_gate(dataset):
    if str(dataset).lower() in FORBIDDEN_DATASETS:
        raise IsolationError('Dataset outside this branch: ' + str(dataset))
    if str(dataset).lower() != EXTERNAL_DATASET:
        raise IsolationError('Only ' + EXTERNAL_DATASET + ' may feed the external branch')
    return EXTERNAL_DATASET


def disk_admission(path, *, required_bytes=MIN_NEW_FREE_BYTES, headroom_bytes=DISK_HEADROOM_BYTES):
    """df byte values, never GB/GiB conversions; refuse before a large prefix is built."""
    usage = shutil.disk_usage(str(path))
    report = {'path': str(Path(path).resolve()), 'total_bytes': usage.total, 'used_bytes': usage.used,
              'free_bytes': usage.free, 'required_new_bytes': int(required_bytes),
              'headroom_bytes': int(headroom_bytes), 'prefix_bytes': EXTERNAL_PREFIX_BYTES,
              'sufficient': usage.free >= int(required_bytes)}
    if not report['sufficient']:
        raise CapacityFailure('External prefix needs at least %d new free bytes, found %d'
                              % (int(required_bytes), usage.free))
    return report


def transitions(state, destination):
    if destination not in PHASES:
        raise InputError('Unknown phase')
    current = state['phase']
    if current not in PHASES or PHASES.index(destination) != PHASES.index(current) + 1:
        raise InputError('Invalid transition: ' + current + ' -> ' + destination)
    return {**state, 'phase': destination}


def load_resume(out, state_path, binding, task_id):
    """A RUNNING or SCORED-incomplete site is preserved; a failed scoring is never VERIFIED."""
    state = read(state_path)
    if state.get('binding') != binding or state.get('task') != task_id:
        raise InputError('Resume identity changed')
    if state.get('phase') in ('RUNNING', 'SCORED'):
        raise TrainingFailure('Incomplete site preserved (' + state['phase'] + '). '
                              'Start a NEW attempt; never reuse an unfinished or unverified fit.')
    for name, expected in state.get('artifacts', {}).items():
        if sha(Path(out) / name) != expected:
            raise InputError('Resume artifact damaged: ' + name)
    return state


def require_sealed_execution(seal_path, budget_range=None):
    """GPU stages need a sealed execution and a human-confirmed range; otherwise exit 4."""
    from scripts.f1_candidate_delivery_20261007.common import budget_range_admission
    if seal_path is None or not Path(seal_path).is_file():
        raise AuthorizationFailure('External GPU stages require an execution seal')
    seal = read(seal_path)
    if seal.get('scope') not in (SCOPE + '_execution', OFFICIAL_CONTRACT['scope'] + '_execution'):
        raise AuthorizationFailure('Execution seal scope')
    if seal.get('pass') is not True or seal.get('formal_training_started') is not False:
        raise AuthorizationFailure('Execution seal not clean')
    return {'seal': seal, 'budget': budget_range_admission(budget_range)}


def head_initial_sha(tensors):
    """SHA of the frozen head initialization: seed alone is not evidence (plan §7)."""
    if not tensors:
        raise InputError('Empty head initialization')
    payload = {name: sha_bytes(value) for name, value in sorted(tensors.items())}
    return object_sha(payload), payload


def sha_bytes(value):
    import hashlib
    if isinstance(value, (bytes, bytearray)):
        return hashlib.sha256(bytes(value)).hexdigest()
    import numpy
    array = numpy.ascontiguousarray(numpy.asarray(value))
    return hashlib.sha256(array.tobytes()).hexdigest()
