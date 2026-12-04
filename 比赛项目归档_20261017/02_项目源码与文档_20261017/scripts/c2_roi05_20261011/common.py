"""C2 contract: the sealed v2 contract with exactly one intervention.

Intervention (plan section 6): the official-stage ROI auxiliary loss weight changes from
0.25 to 0.50. Everything else is the sealed v2 value: external initialization (reused,
never re-run), official members/labels, head initialization, seed, epochs, effective batch,
learning rates, optimizer, frozen layers, precision, TF32, 21 views and max pooling.

The C2 contract is built at import time as a copy of the sealed v2 contract with the single
key overridden; `single_intervention_diff()` returns the exact key-level difference, which
the engineering battery asserts. The v2 module is imported, never modified.
"""
import hashlib
import json
from pathlib import Path

from scripts.external_visual_adaptation_v2_20261009 import common as v2c
from scripts.external_visual_adaptation_v2_20261009.common import (  # noqa: F401 - re-exported
    ALLOWLIST_FIRE_BOXES, ALLOWLIST_FIRE_WITH_SMOKE_BOXES, ALLOWLIST_SMOKE_BOXES,
    ALLOWLIST_TOTAL, AUTHOR_CATEGORIES, AuthorizationFailure, BudgetFailure, CONTRACT as BASE_CONTRACT,
    DeliveryError, EnvironmentFailure, EXTERNAL_DATASET, EXTERNAL_NAMESPACE, EXTERNAL_TASK,
    FORBIDDEN_DATASETS, InputError, IsolationError, NAMESPACES, NumericFailure, OFFICIAL_NAMESPACE,
    PHASES, PILOT_GATE, PILOT_TASKS, PRODUCTION_TASK, REST_TASKS, ROI_POSITIVE_CLASSES,
    TASK_TABLE, TOLERANCES, TrainingFailure, VISUAL_CATEGORIES, budget_admission, check_sha,
    environment, guarded, now_utc, object_sha, read, require,
    schedule_factor, transitions, updates, write,
)

SCOPE = 'c2_roi05_20261011'
# The C2 intervention is defined by section 6 of the 2026-10-11 plan, not by the sealed
# 2026-10-09 v2 plan; the C2 seal binds the document that actually authorizes it.
PLAN_DOCUMENT = 'docs/coordination/V_external交付后F1持续推进计划_20261011.md'

CONTRACT = dict(BASE_CONTRACT)
CONTRACT['scope'] = SCOPE
CONTRACT['roi_loss_weight'] = 0.50
CONTRACT['c2'] = {
    'intervention': 'official-stage ROI auxiliary loss weight 0.25 -> 0.50',
    'base_scope': BASE_CONTRACT['scope'],
    'base_contract_sha256': object_sha(BASE_CONTRACT),
    'base_roi_loss_weight': BASE_CONTRACT['roi_loss_weight'],
}

# The anchor protocol: with the weight set back to the base value the C2 training path must
# reproduce the sealed v2 fit step-for-step; the pilot fits use 0.50.
ANCHOR_STEPS = 20
ANCHOR_TASK = 'D02'
PILOT_GATE_F1 = 0.912850812407681   # V_external outer-2 F1 (plan section 6)

# The frozen input identities from the C2 protocol. The seal compares the engineering
# receipt against these locks in addition to the seal-time files, so a receipt produced
# with another initialization, cache, head, dataset or anchor CSV is refused.
_PROTOCOL_LOCK_ALIASES = {
    'weights_sha256': 'weights_sha256',
    'config_sha256': 'config_sha256',
    'official_prepared_sha256': 'official_prepared_copy_sha256',
    'official_cache_manifest_sha256': 'official_cache_manifest_sha256',
    'external_encoder_sha256': 'external_encoder_sha256',
    'reference_head_sha256': 'reference_head_file_sha256',
    'v2_steps_csv_sha256': 'v2_anchor_csv_sha256',
}


def protocol_document(project=None):
    root = Path(project).resolve() if project else Path(__file__).resolve().parents[2]
    return read(root / 'configs' / SCOPE / 'protocol.json')


def inputs_lock(project=None):
    """The frozen input SHAs the seal compares the engineering receipt against."""
    document = protocol_document(project).get('inputs_lock') or {}
    return {key: document.get(alias) for key, alias in sorted(_PROTOCOL_LOCK_ALIASES.items())}


def single_intervention_diff():
    """The exact key-level difference between the C2 contract and the sealed v2 contract."""
    diff = {}
    for key in sorted(set(CONTRACT) | set(BASE_CONTRACT)):
        left, right = BASE_CONTRACT.get(key), CONTRACT.get(key)
        if left != right:
            diff[key] = {'base': left, 'c2': right}
    return diff


def package_sources(project=None):
    """Every source file the C2 path executes: the sealed v2 sources plus this module."""
    root = Path(project).resolve() if project else Path(__file__).resolve().parents[2]
    here = Path(__file__).resolve().parent
    sources = sorted(here.glob('*.py'))
    base = v2c.package_sources(project)
    listing = {str(path.relative_to(root)).replace('\\', '/'): sha(path) for path in sorted(sources)}
    listing.update(base)
    listing[str(Path('configs') / SCOPE / 'protocol.json').replace('\\', '/')] = \
        sha(root / 'configs' / SCOPE / 'protocol.json')
    listing[str(Path('scripts') / SCOPE / 'RUNBOOK_20261011.md').replace('\\', '/')] = \
        sha(root / 'scripts' / SCOPE / 'RUNBOOK_20261011.md')
    return dict(sorted(listing.items()))


def shared_binding(prepared, weights, *, cache_root=None, seal=None, reference_head=None,
                   external_encoder=None, project=None):
    """The immutable parent binding every C2 fit, seal and acceptance re-derives."""
    measured = environment()
    measured.pop('recorded_at_utc', None)
    return {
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


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def require_sealed_execution(seal_path, binding=None):
    """C2 GPU stages need a C2-scoped sealed execution; otherwise exit 4 (same rule as v2)."""
    if seal_path is None or not Path(seal_path).is_file():
        raise AuthorizationFailure('C2 GPU stages require an execution seal')
    seal = read(seal_path)
    if seal.get('scope') != SCOPE + '_execution':
        raise AuthorizationFailure('Execution seal scope')
    if seal.get('pass') is not True or seal.get('formal_training_started') is not False:
        raise AuthorizationFailure('Execution seal not clean')
    if seal.get('roi_loss_weight') != CONTRACT['roi_loss_weight']:
        raise AuthorizationFailure('Execution seal ROI weight differs from the C2 contract')
    if binding is not None:
        for key, expected in binding.items():
            if seal.get(key) != expected:
                raise AuthorizationFailure('Execution seal binding mismatch: ' + key)
    return seal
