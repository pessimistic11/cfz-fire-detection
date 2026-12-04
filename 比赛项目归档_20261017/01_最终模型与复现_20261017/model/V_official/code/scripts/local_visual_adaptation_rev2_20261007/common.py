"""Immutable input bindings, locked runtime checks and explicit phase transitions."""
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path

from scripts.local_visual_adaptation_20261006.data import (
    load_image, preprocess, sha, task_members, views, roi, train_rois,
)

CONTRACT = {
    'scope': 'local_visual_adaptation_rev2_20261007_30_fits',
    'seed': 20261006, 'epochs': 20, 'image_batch': 4, 'accumulation': 2,
    'microbatch': 8, 'roi_loss_weight': .25, 'head_lr': .001,
    'backbone_lr': .00001, 'weight_decay': .01, 'warmup_fraction': .05,
    'last_blocks': 2, 'autocast': 'bfloat16', 'tf32': False,
    'attention': 'eager', 'image_size': 384,
    'cache_policy': 'selection_prefix_batch8_gradient_original_rgb_batch1',
    'candidate': 'equal_mean_YN_and_adapted_visual', 'gate_f1': .894130,
    'locked_python': '3.11.', 'locked_torch': '2.11.0+cu128',
    'locked_transformers': '4.57.6', 'locked_cuda': '12.8',
    'max_selection_logit_diff': 1e-4, 'max_paired_parameter_diff': 1e-6,
    'max_paired_loss_diff': 1e-5,
    'gpu_limit_yuan': 200, 'warning_yuan': 170, 'production_reserve_yuan': 20,
}
PHASES = ('RUNNING', 'TRAINED', 'SCORED', 'VERIFIED')
PILOT_TASKS = ('D02', 'D12', 'D23', 'D24', 'E2')
DEFAULT_LEDGER = 'F:/AI/fire_project/runs/metric_advancement_execution_20261007/attempt1/gpu_budget.json'
BUDGET_MODULE = 'scripts.metric_advancement_execution_20261007.budget'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value, *, replace=False):
    """Exclusive artifacts; atomic replacement is restricted to owned phase state."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    if not replace:
        with path.open('x', encoding='utf-8') as handle:
            handle.write(payload)
        return
    temp = path.with_name(path.name + '.next')
    with temp.open('x', encoding='utf-8') as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def object_sha(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def package_sources():
    here = Path(__file__).parent
    sources = list(here.glob('*.py'))
    old = here.parent / 'local_visual_adaptation_20261006'
    sources += [old / name for name in ('__init__.py', 'data.py', 'model.py')]
    return {str(path.resolve()): sha(path) for path in sorted(sources)}


def environment():
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA BF16 required; no silent precision fallback')
    driver = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
        text=True,
    ).strip()
    return {
        'python': platform.python_version(), 'executable': sys.executable,
        'platform': platform.platform(), 'gpu': torch.cuda.get_device_name(),
        'gpu_total_bytes': torch.cuda.get_device_properties(0).total_memory,
        'driver': driver, 'torch_cuda': torch.version.cuda,
        'packages': {key: importlib.metadata.version(key) for key in (
            'torch', 'torchvision', 'transformers', 'numpy', 'Pillow', 'safetensors',
        )},
    }


def encoder_block(name):
    marker = 'encoder.layers.'
    if marker not in name:
        return None
    return int(name.split(marker)[1].split('.')[0])


def runtime_lock(model):
    """Measured execution mode; recording it is not proof, validate_runtime_lock is."""
    import torch
    config = model.vision.config
    return {
        'python': platform.python_version(),
        'torch': torch.__version__, 'transformers': importlib.metadata.version('transformers'),
        'cuda': torch.version.cuda, 'bf16_supported': bool(torch.cuda.is_bf16_supported()),
        'matmul_tf32': bool(torch.backends.cuda.matmul.allow_tf32),
        'cudnn_tf32': bool(torch.backends.cudnn.allow_tf32),
        'attention': str(getattr(config, '_attn_implementation', None)),
        'attention_dropout': float(getattr(config, 'attention_dropout', float('nan'))),
        'eval_mode': not model.training,
        'parameters': sorted(name for name, _ in model.named_parameters()),
        'trainable': sorted(name for name, value in model.named_parameters() if value.requires_grad),
    }


def validate_runtime_lock(lock, arm):
    """Acceptance-fixed execution contract; a mismatch stops instead of degrading."""
    if arm not in ('frozen', 'adapted'):
        raise ValueError('Unknown arm')
    problems = []
    if not str(lock.get('python', '')).startswith(CONTRACT['locked_python']):
        problems.append('python')
    if lock.get('torch') != CONTRACT['locked_torch']:
        problems.append('torch')
    if lock.get('transformers') != CONTRACT['locked_transformers']:
        problems.append('transformers')
    if lock.get('cuda') != CONTRACT['locked_cuda']:
        problems.append('cuda')
    if lock.get('bf16_supported') is not True:
        problems.append('bf16')
    if lock.get('matmul_tf32') is not False or lock.get('cudnn_tf32') is not False:
        problems.append('tf32')
    if lock.get('attention') != CONTRACT['attention']:
        problems.append('attention')
    if lock.get('attention_dropout') != 0.0:
        problems.append('attention_dropout')
    if lock.get('eval_mode') is not True:
        problems.append('eval_mode')
    parameters = set(lock.get('parameters', []))
    layers = sorted({block for block in map(encoder_block, parameters) if block is not None})
    head = {name for name in parameters if name.startswith('head.')}
    if sorted(head) != ['head.bias', 'head.weight'] or len(layers) != 12:
        problems.append('model_structure')
    if layers and layers[-2:] != [10, 11]:
        problems.append('last_blocks')
    expected = head if arm == 'frozen' else head | {name for name in parameters if encoder_block(name) in (10, 11)}
    if set(lock.get('trainable', [])) != expected:
        problems.append('trainable_parameters')
    if problems:
        raise ValueError('Runtime lock mismatch: ' + ','.join(sorted(set(problems))))
    return lock


def validate_prepared(prepared):
    manifest = read(Path(prepared) / 'data_manifest.json')
    for path, expected in manifest['dependencies'].items():
        if sha(path) != expected:
            raise ValueError('Prepared dependency changed: ' + path)
    records = manifest['records']
    names = [record['file_name'] for record in records]
    if len(records) != 1100 or len(set(names)) != 1100:
        raise ValueError('Official membership coverage')
    if sum(record['label'] for record in records) != 864:
        raise ValueError('Official label counts')
    for task in manifest['tasks']:
        expected = task_members(records, task['excluded_folds'])
        if task['train_members'] != expected or task['n_train'] != len(expected):
            raise ValueError('Task membership mismatch')
    return manifest


def transitions(state, destination):
    if destination not in PHASES:
        raise ValueError('Unknown phase')
    current = state['phase']
    if current not in PHASES or PHASES.index(destination) != PHASES.index(current) + 1:
        raise ValueError('Invalid transition: ' + current + ' -> ' + destination)
    return {**state, 'phase': destination}


def updates(n_train):
    return math.ceil(n_train / 8) * CONTRACT['epochs']


def schedule_factor(step, total):
    warmup = max(1, math.ceil(total * CONTRACT['warmup_fraction']))
    return (step + 1) / warmup if step < warmup else .5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def acceptance_transition(state, result):
    """Only a passing acceptance advances SCORED to VERIFIED; the caller preserves the site."""
    if result.get('pass') is not True:
        return state
    return transitions(state, 'VERIFIED')


def load_resume(out, state_path, binding, task_id, arm):
    """Resume rules as pure logic: never reuse RUNNING, verify every owned artifact hash."""
    state = read(state_path)
    if state['binding'] != binding or state['task'] != task_id or state['arm'] != arm:
        raise ValueError('Resume identity changed')
    if state['phase'] == 'RUNNING':
        raise RuntimeError('Incomplete training preserved. Start a NEW attempt, never silently rerun or reuse.')
    for name, expected in state['artifacts'].items():
        if sha(Path(out) / name) != expected:
            raise ValueError('Resume artifact damaged: ' + name)
    return state


def budget_admission(ledger_path, forecast_hours, hourly_gpu_cny, *, kind='research', now=None):
    """Global ledger guard: refuses unpaid/over-cap stages and never mutates the ledger."""
    from importlib import import_module
    module = import_module(BUDGET_MODULE)
    ledger = module.load_json(ledger_path)
    state = module.admit_stage(ledger, forecast_hours, hourly_gpu_cny,
                               kind=kind, scope_authorized=True, now=now)
    if not state['allowed']:
        raise ValueError('Global budget guard refused: ' + ','.join(state['problems']))
    return state


def run_budget_state(ledger_path, *, now=None):
    """Periodic in-run guard; stop before the warning envelope and preserve the site."""
    from importlib import import_module
    module = import_module(BUDGET_MODULE)
    ledger = module.load_json(ledger_path)
    module.validate_ledger(ledger)
    current = module.spent(ledger, now)
    ceiling = min(module.WARNING, module.GPU_LIMIT - module.PRODUCTION_RESERVE)
    if current >= ceiling:
        return {'stop': True, 'reason': 'BUDGET_WARNING_ENVELOPE_REACHED',
                'spent_gpu_cny': str(current), 'ceiling_cny': str(ceiling)}
    return {'stop': False, 'spent_gpu_cny': str(current),
            'remaining_to_ceiling_cny': str(ceiling - current), 'ceiling_cny': str(ceiling)}


def authorize(receipt, task, arm, *, ledger=None, forecast_hours=None, hourly_gpu_cny=None, now=None):
    """Contract check plus the global ledger; a cap field alone is never cost control."""
    if receipt.get('scope') != CONTRACT['scope'] or receipt.get('human_confirmed') is not True:
        raise ValueError('A new human-confirmed rev2 paid scope is required')
    cap = receipt.get('gpu_cap_yuan')
    if isinstance(cap, bool) or not isinstance(cap, (int, float)) or not math.isfinite(cap):
        raise ValueError('GPU fee cap must be a finite non-boolean number')
    if cap <= 0 or cap > CONTRACT['gpu_limit_yuan']:
        raise ValueError('GPU fee cap outside confirmed 200 yuan limit')
    allowed = receipt.get('tasks', list(PILOT_TASKS))
    if task not in allowed or arm not in ('frozen', 'adapted'):
        raise ValueError('Task outside authorized range')
    if ledger is None:
        raise ValueError('Global budget ledger required; a cap field alone is not a guard')
    from importlib import import_module
    module = import_module(BUDGET_MODULE)
    module.validate_ledger(module.load_json(ledger))
    if forecast_hours is None and hourly_gpu_cny is None:
        return {'checked': 'ledger_contract', 'spent_gpu_cny': str(module.spent(module.load_json(ledger), now))}
    if forecast_hours is None or hourly_gpu_cny is None:
        raise ValueError('Forecast duration and actual hourly price must be supplied together')
    return budget_admission(ledger, forecast_hours, hourly_gpu_cny, now=now)


def safe_member(root, relative):
    value = Path(relative)
    if value.is_absolute() or '..' in value.parts:
        raise ValueError('Unsafe cache member')
    result = (Path(root) / value).resolve()
    if not result.is_relative_to(Path(root).resolve()):
        raise ValueError('Cache member escapes root')
    return result


def shared_binding(prepared, weights, cache, seal, initial=None):
    return {
        'prepared_sha256': sha(Path(prepared) / 'data_manifest.json'),
        'weights_sha256': sha(Path(weights) / 'model.safetensors'),
        'config_sha256': sha(Path(weights) / 'config.json'),
        'initial_sha256': sha(initial) if initial else None,
        'cache_manifest_sha256': sha(Path(cache) / 'manifest.json'),
        'execution_seal_sha256': sha(seal),
        'execution_seal_path': str(Path(seal).resolve()),
        'source_sha256': package_sources(), 'environment': environment(),
        'contract': CONTRACT,
    }
