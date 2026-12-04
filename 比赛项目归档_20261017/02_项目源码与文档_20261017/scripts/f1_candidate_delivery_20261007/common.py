"""Frozen production contract, one-shot artifacts, exit codes and portable bindings.

Stage A of 达标候选交付与F1继续提升执行计划_20261007.md. This module never imports the
rev2 evaluator or the old KEEP_N3 export interface; qualification comes from the
independent statistics receipt only. Torch and the recipe modules import lazily.
"""
import hashlib
import json
import math
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

SCOPE = 'f1_candidate_delivery_20261007'
EXIT_OK, EXIT_INPUT, EXIT_ENVIRONMENT, EXIT_BUDGET = 0, 2, 3, 4

CONTRACT = {
    'scope': SCOPE,
    'seed': 20261006, 'epochs': 20, 'microbatch': 8, 'roi_loss_weight': .25,
    'head_lr': .001, 'backbone_lr': .00001, 'weight_decay': .01, 'warmup_fraction': .05,
    'last_blocks': 2, 'autocast': 'bfloat16', 'tf32': False, 'attention': 'eager',
    'image_size': 384, 'views': 21,
    'locked_python': '3.11.', 'locked_torch': '2.11.0+cu128', 'locked_transformers': '4.57.6',
    'locked_cuda': '12.8', 'locked_ultralytics': '8.4.78', 'locked_opencv': '4.13.0.92',
    'siglip_revision': 'f775b65a79762255128c981547af89addcfe0f88',
    'yn_seeds': [20260721, 20260722, 20260723], 'yn_epochs': 50,
    'gate_f1_min': .894130,
    'candidates': {
        'F_official': '0.5 * YN_3seed_mean + 0.5 * adapted_visual_probability',
        'V_official': 'adapted_visual_probability with an independent threshold',
    },
    'gpu_limit_yuan': 200, 'warning_yuan': 170, 'production_reserve_yuan': 20,
}
TASKS = ('FINAL_VISUAL', 'FINAL_YN_seed20260721', 'FINAL_YN_seed20260722', 'FINAL_YN_seed20260723')
VISUAL_TASK = 'FINAL_VISUAL'
YN_TASKS = TASKS[1:]
PHASES = ('RUNNING', 'TRAINED', 'VERIFIED')

# Frozen qualification and basis hashes (independent review attempt2, 2026-10-07).
FROZEN = {
    'statistics_receipt_sha256': 'fc89229f43b348249b1d45fe06df9abff3dc20c2ff6859475165e4ac6e4ff841',
    'predictions_csv_sha256': '5318eded54ce5e0dc20aabfe314969ed25e1d9127ba2426f38e3ccebcdf4a792',
    'eval_json_sha256': 'fa608b29da7665a9df74786f957e4f21c29cdb3c8c730b311e7ac8f3adc14523',
    'role_scores_sha256': 'e06bad7b72bdd67429eff46a3e7f0a9829cb11b381319bc8996cb7cbd7815ea8',
    'acceptance_eval_sha256': 'c27350fe1d72bb79007128a16258b9f67185f08d8924cfe883548f2c38d13e6c',
    'statistics_summary_sha256': '001902d19dbc36dc4f57899e4c774ce74e9508de4ebff1c60069e5c975cac979',
    'review_code_sha256': '25f3eeefc95b025a122bf564b17cf31c23bb62a93407a2a2ee9425e31d77ffe2',
    'independent_thresholds_sha256': '80794e29a19c64607eac3e66b431d7f4c664b60eb1585d8da3f43cb41e0f23dc',
    'official_folds_csv_sha256': '30b9510b4b0f81cf6a1bcdbf41cdc71374090a78d6965c4cbc24c0c7e6b3a55d',
    'yolo11n_sha256': '0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1',
}
GATE_F1 = CONTRACT['gate_f1_min']
REVIEW_ATTEMPT2 = Path('F:/AI/fire_project/reviews/rev2_full_review_20261007/attempt2/statistics')
# The five-Eo source-OOF evidence the review consumed (paths from its own input_hashes).
REVIEW_EVAL = Path('F:/AI/fire_project/runs/local_visual_adaptation_rev2_20261007_cloud_20261007/eval_full')
PREDICTIONS_CSV = REVIEW_EVAL / 'predictions_20261007.csv'
ROLE_SCORES = REVIEW_EVAL / 'role_scores_20261007.json'


def review_inputs(statistics_dir, predictions_csv=None, role_scores=None):
    """Resolve and verify every frozen review input; the pool files are located by SHA, not trust.

    The pool files may be staged next to the statistics receipt, so a Linux execution host
    never has to reproduce a Windows absolute path; an explicit override always wins.
    """
    statistics_dir = Path(statistics_dir)

    def resolve(override, staged_name, absolute_default):
        if override:
            return Path(override)
        staged = statistics_dir / staged_name
        return staged if staged.is_file() else absolute_default

    paths = {
        'statistics_receipt': statistics_dir / 'statistics_receipt_20261007.json',
        'independent_thresholds': statistics_dir / 'independent_thresholds_20261007.json',
        'predictions_csv': resolve(predictions_csv, 'predictions_20261007.csv', PREDICTIONS_CSV),
        'role_scores': resolve(role_scores, 'role_scores_20261007.json', ROLE_SCORES),
    }
    for key in ('statistics_receipt', 'independent_thresholds', 'predictions_csv', 'role_scores'):
        if not paths[key].is_file():
            raise InputError('Missing frozen review input: ' + key + ' (' + str(paths[key]) + ')')
    for key, name in (('statistics_receipt', 'statistics_receipt_sha256'), ('independent_thresholds', 'independent_thresholds_sha256'),
                      ('predictions_csv', 'predictions_csv_sha256'), ('role_scores', 'role_scores_sha256')):
        check_sha(paths[key], FROZEN[name], 'Review input ' + key)
    return paths

# The verified no-grad cache contract the production visual fit reuses (rev2 cloud cache).
CACHE_POLICY = 'selection_prefix_batch8_gradient_original_rgb_batch1'
CACHE_SHAPES = {'prefix': (21, 576, 768), 'select_features': (21, 768),
                'single_features': (21, 768), 'roi_features': (-1, 768)}


class DeliveryError(Exception):
    """Base class; the CLI maps subclasses to the four frozen exit codes."""

    exit_code = EXIT_INPUT


class InputError(DeliveryError):
    exit_code = EXIT_INPUT


class IsolationError(DeliveryError):
    exit_code = EXIT_INPUT


class EnvironmentFailure(DeliveryError):
    exit_code = EXIT_ENVIRONMENT


class NumericFailure(DeliveryError):
    exit_code = EXIT_ENVIRONMENT


class TrainingFailure(DeliveryError):
    exit_code = EXIT_ENVIRONMENT


class BudgetFailure(DeliveryError):
    exit_code = EXIT_BUDGET


def now_utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def object_sha(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise InputError('Duplicate JSON key: ' + str(key))
        result[key] = value
    return result


def _reject_constant(value):
    raise InputError('Non-finite JSON constant: ' + str(value))


def read(path):
    """Strict JSON read: duplicate keys and NaN/Infinity are refused, never merged."""
    try:
        text = Path(path).read_text(encoding='utf-8-sig')
    except OSError as exc:
        raise InputError('Cannot read: ' + str(path)) from exc
    try:
        return json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
    except InputError:
        raise
    except (ValueError, TypeError) as exc:
        raise InputError('Invalid JSON in ' + str(path) + ': ' + str(exc)) from exc


def write(path, value, *, replace=False):
    """One-shot artifacts; atomic replacement only for owned phase state.

    Text artifacts are written with LF on every platform, so a hash bound on one host
    stays valid on another (the cloud execution host re-verifies locally made receipts).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    if not replace:
        with path.open('x', encoding='utf-8', newline='') as handle:
            handle.write(payload)
        return
    temp = path.with_name(path.name + '.next')
    with temp.open('x', encoding='utf-8', newline='') as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def guarded(path):
    """Protected areas are refused before any read or write."""
    parts = {part.lower() for part in Path(path).parts}
    if parts & {'blind', 'lockbox', 'private', '.git'}:
        raise IsolationError('Protected path refused: ' + str(path))
    return Path(path)


def check_sha(path, expected, what):
    actual = sha(path)
    if actual != expected:
        raise InputError(f'{what} SHA mismatch: {actual} != {expected} ({path})')
    return actual


def require(condition, message):
    if not condition:
        raise InputError(message)


def _module_sources(directory, names):
    root = Path(__file__).resolve().parents[2]
    return {str((root / directory / name).resolve()): sha(root / directory / name) for name in names}


def sources(project=None):
    """Every source that shapes the production artifacts, bound by SHA.

    The visual recipe and the P3 detector worker are consumed as frozen dependencies; the
    old rev2 execution seal, evaluator and KEEP_N3 export interface are never imported.
    """
    root = Path(project).resolve() if project else Path(__file__).resolve().parents[2]
    here = Path(__file__).resolve().parent
    result = {str(path.resolve()): sha(path) for path in sorted(here.glob('*.py'))}
    result.update(_module_sources('scripts/local_visual_adaptation_20261006', ('__init__.py', 'data.py', 'model.py')))
    result.update(_module_sources('scripts/local_visual_adaptation_rev2_20261007', ('__init__.py', 'common.py', 'model.py')))
    result.update(_module_sources('scripts/metric_advancement_20261002', ('__init__.py', 'protocol.py', 'detector_worker.py')))
    extra = [
        'configs/f1_candidate_delivery_20261007/protocol.json',
        'configs/f1_candidate_delivery_20261007/requirements.txt',
        'docs/coordination/官方框监督局部视觉微调协议_20261006.md',
        'docs/coordination/官方框监督局部视觉微调协议_工程修订1_20261007.md',
        'docs/coordination/达标候选交付与F1继续提升执行计划_20261007.md',
        'docs/coordination/reports/metric_advancement/rev2全量结果独立复审与候选资格核定_20261007.md',
    ]
    for name in extra:
        path = root / name
        if path.is_file():
            result[str(path.resolve())] = sha(path)
    return result


def source_binding(project=None):
    return {'sources': sources(project), 'contract': CONTRACT}


def environment(scope='local'):
    """Measured environment. `execution` scope enforces the frozen GPU lock; local records."""
    import importlib.metadata
    import torch
    recorded = {
        'scope': scope, 'python': platform.python_version(), 'executable': sys.executable,
        'platform': platform.platform(), 'torch': torch.__version__,
        'transformers': importlib.metadata.version('transformers'),
        'cuda': torch.version.cuda, 'cuda_available': bool(torch.cuda.is_available()),
        'bf16_supported': bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
        'matmul_tf32': bool(torch.backends.cuda.matmul.allow_tf32),
        'cudnn_tf32': bool(torch.backends.cudnn.allow_tf32),
        'recorded_at_utc': now_utc(),
    }
    if scope == 'execution':
        problems = []
        if not str(recorded['python']).startswith(CONTRACT['locked_python']):
            problems.append('python')
        if recorded['torch'] != CONTRACT['locked_torch']:
            problems.append('torch')
        if recorded['transformers'] != CONTRACT['locked_transformers']:
            problems.append('transformers')
        if recorded['cuda'] != CONTRACT['locked_cuda']:
            problems.append('cuda')
        if not recorded['cuda_available']:
            problems.append('cuda_available')
        if not recorded['bf16_supported']:
            problems.append('bf16')
        if problems:
            raise EnvironmentFailure('Execution environment mismatch: ' + ','.join(problems))
        recorded['gpu'] = torch.cuda.get_device_name(0)
        recorded['gpu_total_bytes'] = torch.cuda.get_device_properties(0).total_memory
    return recorded


def vision_backbone_contract(weights):
    """The frozen SigLIP2 base-patch16-384 tower, pinned by its config and tensor shapes.

    The checkpoint config is nested (`vision_config`), so the architecture is read from both
    the config and the safetensors header rather than from a top-level `hidden_size` key.
    """
    weights = Path(weights)
    config = json.loads((weights / 'config.json').read_text(encoding='utf-8'))
    vision = config.get('vision_config') or {}
    if vision.get('model_type') != 'siglip_vision_model' or int(vision.get('image_size', 0)) != CONTRACT['image_size']:
        raise InputError('Vision config is not the frozen siglip vision tower at 384')
    with (weights / 'model.safetensors').open('rb') as handle:
        length = int.from_bytes(handle.read(8), 'little')
        header = json.loads(handle.read(length))
    shape = (header.get('vision_model.embeddings.patch_embedding.weight') or {}).get('shape')
    if not shape or [int(value) for value in shape] != [768, 3, 16, 16]:
        raise InputError('Vision patch embedding is not the 768-d 16-px backbone')
    positions = (header.get('vision_model.embeddings.position_embedding.weight') or {}).get('shape')
    if not positions or [int(value) for value in positions] != [576, 768]:
        raise InputError('Vision position embedding is not the 24x24/768 grid')
    return {'model_type': config.get('model_type'), 'vision_model_type': vision.get('model_type'),
            'image_size': int(vision['image_size']), 'siglip_revision': CONTRACT['siglip_revision'],
            'patch_embedding_shape': [int(value) for value in shape],
            'position_embedding_shape': [int(value) for value in positions]}


def validate_production_prepared(prepared):
    """The production prepared manifest: 1100 images once, four ALL-membership tasks."""
    prepared = Path(prepared)
    manifest = read(prepared / 'data_manifest.json')
    if manifest.get('scope') != SCOPE + '_prepared' or manifest.get('formal_training_started') is not False:
        raise InputError('Production prepared scope/claim')
    records = manifest['records']
    names = [record['file_name'] for record in records]
    if len(records) != 1100 or len(set(names)) != 1100:
        raise InputError('Official membership coverage')
    if sum(record['label'] for record in records) != 864:
        raise InputError('Official label counts')
    if sum(len(record['views']) for record in records) != 1100 * CONTRACT['views']:
        raise InputError('Fixed 21-view contract')
    if sum(len(record['rois']) for record in records) != manifest.get('official_rois'):
        raise InputError('Official ROI count')
    tasks = {task['task']: task for task in manifest['tasks']}
    if sorted(tasks) != sorted(TASKS):
        raise InputError('Production task table')
    for task_id, task in tasks.items():
        if task.get('excluded_folds') != [] or task.get('train_members') != names or task.get('n_train') != 1100:
            raise InputError('ALL-membership task contract: ' + task_id)
    if tasks[VISUAL_TASK].get('n_train_rois') != manifest.get('official_rois'):
        raise InputError('Visual task ROI membership')
    for seed in CONTRACT['yn_seeds']:
        if tasks[f'FINAL_YN_seed{seed}'].get('seed') != seed:
            raise InputError('YN task seed binding')
    for path, expected in manifest['dependencies'].items():
        if sha(path) != expected:
            raise InputError('Prepared dependency changed: ' + path)
    return manifest


def transitions(state, destination):
    if destination not in PHASES:
        raise InputError('Unknown phase')
    current = state['phase']
    if current not in PHASES or PHASES.index(destination) != PHASES.index(current) + 1:
        raise InputError('Invalid transition: ' + current + ' -> ' + destination)
    return {**state, 'phase': destination}


def updates(n_train):
    return math.ceil(n_train / CONTRACT['microbatch']) * CONTRACT['epochs']


def schedule_factor(step, total):
    warmup = max(1, math.ceil(total * CONTRACT['warmup_fraction']))
    return (step + 1) / warmup if step < warmup else .5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def load_resume(out, state_path, binding, task_id):
    """Never reuse RUNNING; verify every owned artifact hash before continuing."""
    state = read(state_path)
    if state['binding'] != binding or state['task'] != task_id:
        raise InputError('Resume identity changed')
    if state['phase'] == 'RUNNING':
        raise TrainingFailure('Incomplete training preserved. Start a NEW attempt, never silently rerun or reuse.')
    for name, expected in state['artifacts'].items():
        if sha(Path(out) / name) != expected:
            raise InputError('Resume artifact damaged: ' + name)
    return state


def validate_verification(receipt_path):
    receipt = read(receipt_path)
    if receipt.get('scope') != SCOPE + '_verification' or receipt.get('pass') is not True:
        raise InputError('Local verification receipt required (run verify first)')
    return receipt


def budget_range_admission(range_path, ledger_path=None, *, now=None):
    """Stage B admission: a human-confirmed range inside the frozen global envelope."""
    if range_path is None:
        raise BudgetFailure('No confirmed production budget range supplied; seal needs the new paid scope')
    confirm = read(range_path)
    if confirm.get('scope') != SCOPE or confirm.get('human_confirmed') is not True:
        raise BudgetFailure('A new human-confirmed production range is required')
    cap = confirm.get('gpu_cap_yuan')
    if isinstance(cap, bool) or not isinstance(cap, (int, float)) or not math.isfinite(cap):
        raise BudgetFailure('GPU fee cap must be a finite non-boolean number')
    if cap <= 0 or cap > CONTRACT['gpu_limit_yuan']:
        raise BudgetFailure('GPU fee cap outside the confirmed 200 yuan envelope')
    if not confirm.get('forecast_hours') or not confirm.get('hourly_gpu_cny'):
        raise BudgetFailure('Forecast hours and actual hourly price must both be supplied')
    if ledger_path:
        from importlib import import_module
        module = import_module('scripts.metric_advancement_execution_20261007.budget')
        ledger = module.load_json(ledger_path)
        module.validate_ledger(ledger)
        current = module.spent(ledger, now)
        ceiling = min(module.WARNING, module.GPU_LIMIT - module.PRODUCTION_RESERVE)
        # The ledger works in Decimal; convert through the module's own helper so the
        # comparison never mixes Decimal with float (which raises instead of refusing).
        forecast = module.money(confirm['forecast_hours']) * module.money(confirm['hourly_gpu_cny'])
        if current + forecast > ceiling:
            raise BudgetFailure('Global budget guard refused: forecast crosses the warning envelope')
        return {**confirm, 'ledger_spent_gpu_cny': str(current), 'ledger_ceiling_cny': str(ceiling)}
    return dict(confirm)


def summary_line(value):
    return json.dumps(value, ensure_ascii=False)
