"""External v2 contract: frozen training recipe, 15-task table, namespaces, gates and states.

Plan: docs/coordination/达标候选交付与F1继续提升执行计划_20261009.md. One new training
intervention only: initialize the visual last two blocks from a single D-Fire-2000
external run, then train the official recipe unchanged. Data splits, official members,
head initialization, loss, views, learning rates, epochs, seed and threshold rule stay
identical to the frozen rev2 recipe; the fusion reuses the already-fixed YN role scores.

The delivery module owns the strict JSON/hash/exit-code primitives; this scope reuses them
without modification. Nothing here starts paid work: GPU stages need a confirmed range and
an execution seal (exit 4), exactly like the delivery's A-stage stop condition.
"""
import math
import shutil
from pathlib import Path

# The delivery module owns the strict JSON/hash/exit-code primitives; this scope reuses them.
from scripts.f1_candidate_delivery_20261007.common import (  # noqa: F401 - re-exported on purpose
    CONTRACT as OFFICIAL_CONTRACT, EXIT_BUDGET, EXIT_ENVIRONMENT, EXIT_INPUT, EXIT_OK,
    BudgetFailure, DeliveryError, EnvironmentFailure, InputError, IsolationError, NumericFailure,
    TrainingFailure, check_sha, environment, guarded, now_utc, object_sha, read, require, sha, write)

SCOPE = 'external_visual_adaptation_v2_20261009'
PLAN_DOCUMENT = 'docs/coordination/达标候选交付与F1继续提升执行计划_20261009.md'

OFFICIAL_NAMESPACE = 'official1100'
EXTERNAL_NAMESPACE = 'external2000'
NAMESPACES = (OFFICIAL_NAMESPACE, EXTERNAL_NAMESPACE)

# Dataset gate: only D-Fire may feed this branch; DFS/Indoor/OpenFire and author test never do.
EXTERNAL_DATASET = 'd-fire'
FORBIDDEN_DATASETS = ('dfs', 'indoor', 'openfire', 'author_test', 'test')
AUTHOR_CATEGORIES = {0: 'smoke', 1: 'fire'}
VISUAL_CATEGORIES = ('fire', 'smoke', 'background')
ALLOWLIST_COUNTS = {'fire': 1000, 'smoke': 500, 'background': 500}
ALLOWLIST_TOTAL = 2000
ALLOWLIST_FIRE_WITH_SMOKE_BOXES = 847       # plan §3: fire images keep their author smoke boxes
ALLOWLIST_FIRE_BOXES = 2139                 # plan §3: total author class-1 boxes
ALLOWLIST_SMOKE_BOXES = 1566                # plan §3: total author class-0 boxes
ROI_POSITIVE_CLASSES = [1]                  # class 1 = fire; class 0 smoke is never a fire ROI

CONTRACT = {
    'scope': SCOPE,
    'seed': 20261006, 'microbatch': 8, 'views': 21, 'image_size': 384,
    'roi_loss_weight': .25, 'last_blocks': 2, 'head_lr': .001, 'backbone_lr': .00001,
    'weight_decay': .01, 'warmup_fraction': .05, 'autocast': 'bfloat16', 'tf32': False,
    'attention': 'eager', 'siglip_revision': 'f775b65a79762255128c981547af89addcfe0f88',
    'external_epochs': 5, 'external_members': ALLOWLIST_TOTAL,
    'external_image_passes': 10000, 'external_updates': 1250,
    'official_epochs': 20, 'official_members': 1100,
    'official_all_updates': 2760, 'official_all_image_passes': 22000,
    'locked_python': '3.11.', 'locked_torch': '2.11.0+cu128', 'locked_transformers': '4.57.6',
    'locked_cuda': '12.8', 'locked_ultralytics': '8.4.78', 'locked_opencv': '4.13.0.92',
    'yn_seeds': [20260721, 20260722, 20260723], 'yn_epochs': 50,
    'gate_f1_min': .894130,
    'candidates': {
        'V_external': 'external-initialized visual max-view sigmoid with its own nested threshold',
        'F_external': '0.5 * YN_3seed_mean + 0.5 * V_external probability, same nested rule',
    },
    'fixed_outputs_note': 'both outputs are fixed before any formal training; results may not '
                          'swap the main V hypothesis or add a new combination afterwards',
    'replacement_best_v_official_f1': 0.9232571763327475,
    'replacement_best_v_official_recall': 0.9120370370370371,
    'replacement_order': 'full F1, then Recall, then same-machine measured inference time',
    'research_reference_f1': 0.928257,       # research target only, never a temporary gate
    'external_init_data': 'deduplicated external D-Fire-2000 members only; official labels '
                          'never pretrain the shared initialization',
    'temporary_head': 'discarded after the external initialization; every official task loads the '
                      'byte-identical reference head built from the base model and frozen seed',
    'search_policy': 'no search over external member count, ratio, epochs, learning rate, seed, '
                     'model subset, fusion weight or views',
    'gpu_limit_yuan': 200, 'warning_yuan': 170, 'production_reserve_yuan': 20,
}

# The pilot gate (plan §8) is computed on V_external outer 2 against the authoritative
# V_official reference numbers from the statistics receipt (full precision, not rounded).
PILOT_GATE = {
    'outer': 2,
    'v_official_f1': 0.9107142857142857,
    'v_official_roc_auc': 0.9381233319286416,
    'v_official_confusion': {'tp': 306, 'fp': 27, 'fn': 33, 'tn': 120},
    'continue': 'V_external strictly improves F1 or ROC-AUC on outer 2',
    'stop': 'neither improves -> STOP_EXTERNAL_AFTER_PILOT; no G, no H, keep existing candidates',
}

PHASES = ('RUNNING', 'TRAINED', 'SCORED', 'VERIFIED')
TOLERANCES = {'logit': 1e-4, 'loss': 1e-5, 'parameter': 1e-6, 'speedup_min': 1.20}

EXTERNAL_TASK = 'PRETRAIN_EXTERNAL2000'
PRODUCTION_TASK = 'ALL_official1100'
PILOT_TASKS = ('D02', 'D12', 'D23', 'D24', 'E2')
REST_TASKS = ('D01', 'D03', 'D04', 'D13', 'D14', 'D34', 'E0', 'E1', 'E3', 'E4')

# The frozen 15-task table (plan §5): excluded folds, expected train membership and updates.
# Every value is re-derived from the official prepared manifest and compared, never trusted.
TASK_TABLE = {
    'D01': {'excluded': [0, 1], 'n_train': 1010, 'held': 90, 'updates': 2540},
    'D02': {'excluded': [0, 2], 'n_train': 606, 'held': 494, 'updates': 1520},
    'D03': {'excluded': [0, 3], 'n_train': 905, 'held': 195, 'updates': 2280},
    'D04': {'excluded': [0, 4], 'n_train': 755, 'held': 345, 'updates': 1900},
    'D12': {'excluded': [1, 2], 'n_train': 532, 'held': 568, 'updates': 1340},
    'D13': {'excluded': [1, 3], 'n_train': 831, 'held': 269, 'updates': 2080},
    'D14': {'excluded': [1, 4], 'n_train': 681, 'held': 419, 'updates': 1720},
    'D23': {'excluded': [2, 3], 'n_train': 427, 'held': 673, 'updates': 1080},
    'D24': {'excluded': [2, 4], 'n_train': 277, 'held': 823, 'updates': 700},
    'D34': {'excluded': [3, 4], 'n_train': 576, 'held': 524, 'updates': 1440},
    'E0': {'excluded': [0], 'n_train': 1092, 'held': 8, 'updates': 2740},
    'E1': {'excluded': [1], 'n_train': 1018, 'held': 82, 'updates': 2560},
    'E2': {'excluded': [2], 'n_train': 614, 'held': 486, 'updates': 1540},
    'E3': {'excluded': [3], 'n_train': 913, 'held': 187, 'updates': 2300},
    'E4': {'excluded': [4], 'n_train': 763, 'held': 337, 'updates': 1920},
}

# Capacity: the external prefix payload is 21 x 576 x 768 x float32 per image (plan §7.2).
PREFIX_BYTES_PER_IMAGE = 21 * 576 * 768 * 4
EXTERNAL_PREFIX_BYTES = ALLOWLIST_TOTAL * PREFIX_BYTES_PER_IMAGE      # 74_317_824_000
MIN_NEW_FREE_BYTES = 90 * 1000 ** 3                                   # plan: >= 90 GB before building
DISK_HEADROOM_BYTES = 15 * 1000 ** 3

# Cache policies this branch's prefix-only reader accepts: its own and the frozen rev2 one.
CACHE_POLICY_V2 = 'prefix_only_selection_batch8_gradient_original_rgb_batch1'
CACHE_COMPATIBLE_POLICIES = (CACHE_POLICY_V2, 'selection_prefix_batch8_gradient_original_rgb_batch1')


class CapacityFailure(BudgetFailure):
    """Capacity/authorization stop; the plan's exit code 4."""
    exit_code = EXIT_BUDGET


class AuthorizationFailure(BudgetFailure):
    """A paid stage without a confirmed range and seal; the plan's exit code 4."""
    exit_code = EXIT_BUDGET


class SchemaFailure(InputError):
    """A schema that would silently relax the frozen contracts; the plan's exit code 2."""
    exit_code = EXIT_INPUT


def updates(members, epochs=None):
    """ceil(members / 8) * epochs; the official per-task counts are table-verified."""
    return math.ceil(int(members) / CONTRACT['microbatch']) * (CONTRACT['official_epochs'] if epochs is None else int(epochs))


def schedule_factor(step, total):
    """Linear warmup over the first 5% of updates, then cosine; identical to the frozen recipe."""
    warmup = max(1, math.ceil(total * CONTRACT['warmup_fraction']))
    return (step + 1) / warmup if step < warmup else .5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def task_members(records, excluded):
    """Frozen member order: the prepared record order filtered by the excluded folds."""
    excluded = set(int(fold) for fold in excluded)
    if len(excluded) not in (1, 2) or not excluded <= set(range(5)):
        raise InputError('Invalid exclusion: ' + str(sorted(excluded)))
    return [record['file_name'] for record in records if int(record['fold']) not in excluded]


def held_members(records, excluded):
    excluded = set(int(fold) for fold in excluded)
    return [record['file_name'] for record in records if int(record['fold']) in excluded]


def role_map():
    """Official role assignment: Dij serves two directed inner roles, Eo one outer role."""
    mapping = {}
    for task in sorted(TASK_TABLE):
        excluded = TASK_TABLE[task]['excluded']
        if len(excluded) == 1:
            mapping[task] = [(f'outer_o{excluded[0]}', excluded[0])]
        else:
            first, second = sorted(excluded)
            mapping[task] = [(f'inner_o{second}_i{first}', first),
                             (f'inner_o{first}_i{second}', second)]
    return mapping


def pilot_roles():
    """The directed roles the five pilot fits must score for the outer-2 gate."""
    roles = role_map()
    return sorted(role for task in PILOT_TASKS for role, _ in roles[task])


def outer_inner_roles(outer):
    return [f'inner_o{outer}_i{inner}' for inner in range(5) if inner != outer]


def namespace_members(names, namespace):
    if namespace not in NAMESPACES:
        raise InputError('Unknown namespace: ' + str(namespace))
    return {f'{namespace}/{name}' for name in names}


def refuse_collisions(external_names, official_names):
    """External and official members must never share a name; casefold collision check (plan §4.1)."""
    external_folded = {str(name).casefold() for name in external_names}
    official_folded = {str(name).casefold() for name in official_names}
    collision = sorted(external_folded & official_folded)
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
    """Resume rules: RUNNING restarts in a new directory; TRAINED re-scores; SCORED re-accepts.

    A TRAINED site with valid artifacts retries only the failed scoring (never retrains); a
    SCORED site whose acceptance failed redoes the check as a new acceptance sub-attempt and
    is never marked VERIFIED; only artifact-verified VERIFIED sites are skipped.
    """
    state = read(state_path)
    if state.get('binding') != binding or state.get('task') != task_id:
        raise InputError('Resume identity changed')
    if state.get('phase') == 'RUNNING':
        raise TrainingFailure('Incomplete site preserved (RUNNING). '
                              'Start a NEW attempt; never reuse an unfinished formal fit.')
    for name, expected in state.get('artifacts', {}).items():
        if sha(Path(out) / name) != expected:
            raise InputError('Resume artifact damaged: ' + name)
    return state


def acceptance_transition(state, result):
    """Only a passing acceptance advances SCORED to VERIFIED; the caller preserves the site."""
    if result.get('pass') is not True:
        return state
    return transitions(state, 'VERIFIED')


def pilot_gate_decision(f1, roc_auc):
    """The pre-fixed outer-2 gate: strictly better F1 or ROC-AUC continues, otherwise STOP."""
    improved_f1 = f1 is not None and f1 > PILOT_GATE['v_official_f1']
    improved_auc = roc_auc is not None and roc_auc > PILOT_GATE['v_official_roc_auc']
    return {'improved_f1': bool(improved_f1), 'improved_roc_auc': bool(improved_auc),
            'decision': 'PILOT_CONTINUE_ELIGIBLE' if (improved_f1 or improved_auc)
                        else 'STOP_EXTERNAL_AFTER_PILOT'}


def replacement_decision(f1, recall):
    old_f1 = CONTRACT['replacement_best_v_official_f1']
    old_recall = CONTRACT['replacement_best_v_official_recall']
    better = f1 is not None and (f1 > old_f1 or (f1 == old_f1 and recall > old_recall))
    return {'beats_v_official': bool(better), 'needs_runtime_comparison':
        f1 == old_f1 and recall == old_recall,
        'reference_f1': old_f1, 'reference_recall': old_recall}


def budget_admission(ledger_path, forecast_hours, hourly_gpu_cny, *, kind, scope_authorized, now=None):
    """Non-mutating guard over the shared ledger; a forecast never authorizes an experiment.

    The ledger mechanics (sessions, Decimal money, one active session) come from the existing
    budget module; the admission envelope is this plan's (no legacy research deadline).
    """
    from importlib import import_module
    module = import_module('scripts.metric_advancement_execution_20261007.budget')
    if kind not in ('research', 'production', 'engineering'):
        raise InputError('Unknown paid stage: ' + str(kind))
    hours, price = module.money(forecast_hours), module.money(hourly_gpu_cny)
    if hours == 0 or price == 0:
        raise InputError('A paid stage needs positive measured duration and price')
    ledger = module.load_json(ledger_path)
    module.validate_ledger(ledger)
    current = module.spent(ledger, now) + module.money(ledger.get('historical_gpu_cny', 0))
    forecast = hours * price
    cap = module.GPU_LIMIT if kind == 'production' else module.GPU_LIMIT - module.PRODUCTION_RESERVE
    problems = []
    if scope_authorized is not True:
        problems.append('PENDING_SCOPE_AUTHORIZATION')
    if current + forecast > cap:
        problems.append('GPU_BUDGET_OR_PRODUCTION_RESERVE')
    report = {'allowed': not problems, 'problems': problems, 'spent_gpu_cny': str(current),
              'forecast_gpu_cny': str(forecast), 'cap_gpu_cny': str(cap),
              'remaining_gpu_cny': str(module.GPU_LIMIT - current), 'kind': kind}
    if not report['allowed']:
        raise BudgetFailure('Budget guard refused: ' + ','.join(problems))
    return report


def new_ledger(path, historical_gpu_cny='33'):
    """A fresh v2 ledger with the same frozen envelope; the closed legacy ledger is untouched."""
    from importlib import import_module
    module = import_module('scripts.metric_advancement_execution_20261007.budget')
    payload = {'schema_version': 1, 'plan_date': '2026-10-09',
               'gpu_limit_cny': '200', 'warning_cny': '170',
               'production_reserve_cny': '20', 'storage_accounting': 'separate',
               'historical_30_cny_scope': 'completed; excluded from this ledger',
               'historical_32_38_cny_scope': 'closed 20261007 ledger kept as-is; not rewritten here',
               'historical_gpu_cny': str(module.money(historical_gpu_cny)),
               'sessions': [], 'storage_quotes': [], 'stage_estimates': [],
               'execution_state': 'LOCAL_PREPARATION_CLOUD_REQUIRED'}
    module.write_json(path, payload, create=True)
    return payload


def require_sealed_execution(seal_path, binding=None):
    """GPU stages need a sealed execution and a human-confirmed range; otherwise exit 4."""
    if seal_path is None or not Path(seal_path).is_file():
        raise AuthorizationFailure('External v2 GPU stages require an execution seal')
    seal = read(seal_path)
    if seal.get('scope') != SCOPE + '_execution':
        raise AuthorizationFailure('Execution seal scope')
    if seal.get('pass') is not True or seal.get('formal_training_started') is not False:
        raise AuthorizationFailure('Execution seal not clean')
    if binding is not None:
        for key, expected in binding.items():
            if seal.get(key) != expected:
                raise AuthorizationFailure('Execution seal binding mismatch: ' + key)
    return seal


def sha_bytes(value):
    import hashlib
    if isinstance(value, (bytes, bytearray)):
        return hashlib.sha256(bytes(value)).hexdigest()
    import numpy
    array = numpy.ascontiguousarray(numpy.asarray(value))
    return hashlib.sha256(array.tobytes()).hexdigest()


def head_initial_sha(tensors):
    """SHA of the frozen head initialization: seed alone is not evidence (plan §4.3)."""
    if not tensors:
        raise InputError('Empty head initialization')
    payload = {name: sha_bytes(value) for name, value in sorted(tensors.items())}
    return object_sha(payload), payload


def summarize(document):
    """A compact, hash-stable summary for receipts and handover records."""
    return {'scope': document.get('scope'), 'keys': sorted(document),
            'sha256': object_sha({key: document[key] for key in sorted(document)})}


def package_sources(project=None):
    """Every source file this branch executes, by repo-relative path and SHA."""
    root = Path(project).resolve() if project else Path(__file__).resolve().parents[2]
    here = Path(__file__).resolve().parent
    sources = sorted(here.glob('*.py'))
    from .pack import DEPENDENCY_MEMBERS
    sources += [root / name for name in DEPENDENCY_MEMBERS]
    sources += [root / 'configs/external_visual_adaptation_v2_20261009/protocol.json']
    sources += [root / 'scripts/external_visual_adaptation_v2_20261009/RUNBOOK_20261009.md']
    return {str(path.relative_to(root)).replace('\\', '/'): sha(path) for path in sorted(sources)}


def shared_binding(prepared, weights, *, cache_root=None, seal=None, reference_head=None,
                   external_encoder=None, project=None):
    """The immutable parent binding every fit, seal and acceptance re-derives."""
    measured = environment()
    # A measurement timestamp describes a receipt, never the identity of a resumable fit.
    measured.pop('recorded_at_utc', None)
    binding = {
        'prepared_sha256': sha(Path(prepared) / 'data_manifest.json'),
        'weights_sha256': sha(Path(weights) / 'model.safetensors'),
        'config_sha256': sha(Path(weights) / 'config.json'),
        'cache_manifest_sha256': sha(Path(cache_root) / 'manifest.json') if cache_root else None,
        'reference_head_sha256': sha(reference_head) if reference_head else None,
        'external_encoder_sha256': sha(external_encoder) if external_encoder else None,
        'execution_seal_sha256': sha(seal) if seal else None,
        'execution_seal_path': str(Path(seal).resolve()) if seal else None,
        'source_sha256': package_sources(project), 'environment': measured,
        'contract': CONTRACT,
    }
    return binding
