"""Create the new execution seal only after engineering and complete cache verification."""
import argparse
from pathlib import Path
import numpy as np
from .common import CONTRACT, read, write, sha, shared_binding, validate_prepared, safe_member
from .cache import CacheReader


def seal(prepared, weights, cache, engineering, out, initial=None):
    out = Path(out)
    if out.exists():
        raise FileExistsError('Preserve prior execution seal')
    validate_prepared(prepared)
    proof = read(engineering)
    if proof.get('pass') is not True or proof.get('formal_fits') != 0:
        raise ValueError('Engineering proof required')
    reader = CacheReader(cache, prepared, weights, initial, complete=True)
    # Complete cache must be independently read once before spending on formal fits.
    for item in reader.manifest['items']:
        for info in item['files'].values():
            path = safe_member(cache, info['path'])
            if sha(path) != info['sha256'] or path.stat().st_size != info['bytes']:
                raise ValueError('Cache seal hash/size')
            value = np.load(path, mmap_mode='r', allow_pickle=False)
            if list(value.shape) != info['shape'] or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError('Cache seal tensor contract')
    # The execution seal binds itself only in downstream fit state, avoiding self hashes.
    binding = {key: value for key, value in shared_binding(prepared, weights, cache, engineering, initial).items() if key not in ('execution_seal_sha256', 'execution_seal_path')}
    for key in ('prepared_sha256', 'weights_sha256', 'config_sha256', 'initial_sha256', 'source_sha256', 'environment', 'contract'):
        if proof['binding'][key] != binding[key]:
            raise ValueError('Engineering inputs changed before full-cache sealing')
    write(out, {**binding, 'scope': 'rev2_cloud_execution', 'pass': True, 'engineering_sha256': sha(engineering), 'complete_official_cache': True, 'cache_member_files': sum(len(item['files']) for item in reader.manifest['items']), 'formal_training_started': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('prepared', 'weights', 'cache', 'engineering', 'out'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--initial-model')
    args = parser.parse_args()
    seal(args.prepared, args.weights, args.cache, args.engineering, args.out, args.initial_model)
