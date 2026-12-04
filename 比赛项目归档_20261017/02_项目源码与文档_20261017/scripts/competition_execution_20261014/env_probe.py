"""Environment probe executed by the *target* interpreter in its own subprocess.

`verify`/`run`/`resume` launch this module with the same `--python` that will call the
frozen C1 entry, so the recorded facts describe the interpreter that will actually run
the branches. The receipt hashes a deterministic `core` fact set (`environment_sha256`);
timestamps and optional CUDA-context facts live outside the hash. `--gpu-mode full`
additionally asks torch for BF16 support and device properties (this briefly initialises
CUDA); `driver-only` is the no-CUDA-context variant for restricted windows.
"""
import argparse
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path

SCHEMA = 'competition_execution_20261014_environment'


def _version(distribution):
    try:
        return importlib.metadata.version(distribution)
    except Exception:
        return None


def _nvidia_smi():
    fields = 'name,driver_version,memory.total,compute_cap'
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=' + fields, '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=30)
    except Exception:
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    rows = []
    for line in out.stdout.strip().splitlines():
        parts = [part.strip() for part in line.split(',')]
        if len(parts) != 4:
            continue
        rows.append({'name': parts[0], 'driver_version': parts[1], 'memory_total_mib': parts[2],
                     'compute_cap': parts[3]})
    return rows or None


def collect(gpu_mode):
    core = {
        'interpreter': sys.executable,
        'python_version': sys.version,
        'python_version_short': platform.python_version(),
        'platform': platform.platform(),
        'os': {'system': platform.system(), 'release': platform.release(),
               'version': platform.version()},
        'machine': platform.machine(),
        'processor': platform.processor(),
        'packages': {'torch': None, 'cuda': None, 'cudnn': None, 'transformers': None,
                     'Pillow': _version('Pillow'), 'numpy': _version('numpy'),
                     'ultralytics': _version('ultralytics'), 'opencv-python': _version('opencv-python')},
        'torch_importable': False,
        'cuda_available': False,
        'tf32_defaults': {'matmul_tf32': None, 'cudnn_tf32': None},
        'gpu_nvidia_smi': _nvidia_smi(),
    }
    extra = {'gpu_mode': gpu_mode, 'bf16_supported': None, 'device': None, 'notes': []}
    try:
        import torch
    except Exception as exc:  # pragma: no cover - environment dependent
        extra['notes'].append('torch import failed: %s: %s' % (type(exc).__name__, exc))
        return core, extra
    core['torch_importable'] = True
    core['packages']['torch'] = torch.__version__
    core['packages']['cuda'] = torch.version.cuda
    try:
        core['packages']['cudnn'] = torch.backends.cudnn.version()
    except Exception:
        core['packages']['cudnn'] = None
    core['packages']['transformers'] = _version('transformers')
    core['tf32_defaults'] = {'matmul_tf32': bool(torch.backends.cuda.matmul.allow_tf32),
                             'cudnn_tf32': bool(torch.backends.cudnn.allow_tf32)}
    core['cuda_available'] = bool(torch.cuda.is_available())
    if gpu_mode == 'full' and core['cuda_available']:
        try:
            extra['bf16_supported'] = bool(torch.cuda.is_bf16_supported())
            props = torch.cuda.get_device_properties(0)
            extra['device'] = {'name': props.name, 'capability': list(props.major_minor),
                               'total_memory_bytes': int(props.total_memory)}
        except Exception as exc:
            extra['notes'].append('CUDA context probe failed: %s: %s' % (type(exc).__name__, exc))
    elif gpu_mode == 'driver-only':
        extra['notes'].append('driver-only mode: BF16 support and device properties not queried '
                              '(no CUDA context created)')
    return core, extra


def main(argv=None):
    parser = argparse.ArgumentParser(prog='competition_execution_20261014.env_probe')
    parser.add_argument('--out', required=True)
    parser.add_argument('--gpu-mode', choices=['full', 'driver-only'], default='full')
    args = parser.parse_args(argv)
    from .common import now_utc, object_sha
    core, extra = collect(args.gpu_mode)
    receipt = {'schema_version': 1, 'scope': SCHEMA, 'created_at_utc': now_utc(),
               'environment_sha256': object_sha(core), 'core': core, 'extra': extra}
    Path(args.out).write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False)
                              + '\n', encoding='utf-8', newline='')
    print(json.dumps({'ENVIRONMENT': receipt['environment_sha256'],
                      'python': core['python_version_short'],
                      'torch': core['packages']['torch'], 'cuda_available': core['cuda_available'],
                      'gpu': (core['gpu_nvidia_smi'] or [{}])[0].get('name')}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
