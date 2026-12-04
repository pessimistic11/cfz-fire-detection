"""D4: the prefix-only cache adapter — external build plus read-only official reuse.

The no-grad selection route reads the ten-layer prefix from a cache; selected-view
gradients and ROI always recompute from original RGB. The v2 reader requires exactly one
kind (`prefix`): the external cache is built new with only that kind, and the official rev2
cache is opened read-only through the same prefix-only path — this branch never requires
`frozen_features`/`roi_features`/`single_features` to exist for the external side and never
relaxes the old reader. Every open re-verifies member hashes, ROI ids, file sizes/SHAs and,
under `verify_all`, the tensor contract; a new receipt is issued and old manifests/seals are
never modified.
"""
import time
from pathlib import Path

import numpy as np

from .common import (CACHE_COMPATIBLE_POLICIES, CONTRACT, InputError, IsolationError,
                     NumericFailure, PREFIX_BYTES_PER_IMAGE, SCOPE, read, sha, write)
from .data import PREFIX_RECEIPT_SCOPE

EXTERNAL_CACHE_VERSION = 'external_v2_20261009'
LEGACY_CACHE_VERSION = 'rev2_20261007'
PREFIX_SHAPE = (CONTRACT['views'], 576, 768)


def _tensor_contract(value, what):
    if value.dtype != np.float32:
        raise NumericFailure('Cache dtype contract: ' + what)
    if list(value.shape) != list(PREFIX_SHAPE):
        raise NumericFailure('Cache shape contract: %s %s' % (what, value.shape))
    if not np.isfinite(value).all():
        raise NumericFailure('Cache contains non-finite values: ' + what)


class PrefixCache:
    """Prefix-only read semantics; every item was hash-verified when the cache was opened."""

    def __init__(self, root, items, manifest, namespace):
        self.root = Path(root)
        self.items = items
        self.manifest = manifest
        self.namespace = namespace
        self.last_selection_timing = {}

    def prefix(self, record):
        info = self.items[record['file_name']]['files']['prefix']
        return np.load(self.root / info['path'], mmap_mode='r', allow_pickle=False)

    def selection(self, model, record):
        """No-grad 8+8+5 view selection; the trainable tail runs live on the cached prefix."""
        import torch
        from scripts.local_visual_adaptation_20261006.model import autocast
        value = self.prefix(record)
        started = time.perf_counter()
        logits = []
        with torch.no_grad(), autocast():
            for begin in range(0, CONTRACT['views'], 8):
                x = torch.from_numpy(np.array(value[begin:begin + 8], copy=True)).cuda()
                logits.append(model.prefix_logits(x))
            z = torch.cat(logits).float().cpu()
        if not torch.isfinite(z).all():
            raise NumericFailure('Nonfinite selection score: ' + record['file_name'])
        self.last_selection_timing = {'selection_seconds': time.perf_counter() - started,
                                      'selection_chunks': '8+8+5'}
        return int(z.argmax()), z


def open_prefix_cache(cache_root, prepared, weights, records, *, namespace, initial_sha256=None,
                      allowlist_members=None, official_names=None, verify_all=True, limit=None,
                      verify_members=None):
    """Verify the cache against `records` under the prefix-only contract; return (reader, receipt)."""
    cache_root, prepared, weights = Path(cache_root), Path(prepared), Path(weights)
    manifest = read(cache_root / 'manifest.json')
    version = manifest.get('version')
    if version not in (EXTERNAL_CACHE_VERSION, LEGACY_CACHE_VERSION):
        raise InputError('Cache version contract: ' + str(version))
    if manifest.get('policy') not in CACHE_COMPATIBLE_POLICIES:
        raise InputError('Cache policy contract: ' + str(manifest.get('policy')))
    expected_weights = sha(weights / 'model.safetensors')
    expected_config = sha(weights / 'config.json')
    if manifest.get('weights_sha256') != expected_weights or manifest.get('config_sha256') != expected_config:
        raise InputError('Cache base weights/config binding')
    if manifest.get('initial_sha256') != initial_sha256:
        raise InputError('Cache warm-initialization binding')
    prepared_sha = sha(prepared / 'data_manifest.json')
    if manifest.get('prepared_sha256') != prepared_sha:
        raise InputError('Cache is not bound to the given prepared manifest')
    names = [record['file_name'] for record in records]
    if len(set(names)) != len(names):
        raise InputError('Duplicate member in the cache request')
    if namespace == 'external2000' and allowlist_members is not None:
        outside = sorted(set(names) - set(allowlist_members))
        if outside:
            raise IsolationError('Cache request holds members outside the allowlist: ' + ','.join(outside[:5]))
    if official_names is not None:
        from .common import refuse_collisions
        refuse_collisions(names, official_names) if namespace == 'external2000' else refuse_collisions(official_names, names)
    items = {item['file_name']: item for item in manifest['items']}
    by_name = {record['file_name']: record for record in records}
    if len(items) != len(manifest['items']) or sorted(items) != sorted(by_name):
        raise InputError('Cache membership is not exactly the requested records')
    verified_files, verified_bytes = 0, 0
    if verify_members is not None and not set(verify_members) <= set(by_name):
        raise InputError('Cache verification subset has unknown members')
    member_hashes_verified = 0
    for name in sorted(items):
        item, record = items[name], by_name[name]
        if item.get('image_sha256') != record['sha256']:
            raise InputError('Cache image dependency changed: ' + name)
        if item.get('roi_ids') != [row['annotation_id'] for row in record['rois']]:
            raise InputError('Cache ROI coordinate dependency changed: ' + name)
        files = item.get('files') or {}
        if 'prefix' not in files:
            raise InputError('Prefix-only contract: missing prefix for ' + name)
        if verify_members is not None and name not in verify_members:
            continue
        info = files['prefix']
        path = cache_root / info['path']
        if not path.is_file() or path.stat().st_size != info['bytes'] or sha(path) != info['sha256']:
            raise InputError('Cache file hash/size: ' + name + '/prefix')
        member_hashes_verified += 1
        if info.get('shape') is not None and list(info['shape']) != list(PREFIX_SHAPE):
            raise InputError('Cache declared shape: ' + name)
        if verify_all and (limit is None or verified_files < limit):
            value = np.load(path, mmap_mode='r', allow_pickle=False)
            _tensor_contract(value, name + '/prefix')
            verified_files += 1
            verified_bytes += int(info['bytes'])
    receipt = {'schema_version': 1, 'scope': PREFIX_RECEIPT_SCOPE, 'namespace': namespace, 'pass': True,
               'cache_root': str(cache_root.resolve()), 'cache_version': version,
               'old_manifest_sha256': sha(cache_root / 'manifest.json'),
               'prepared_sha256': prepared_sha, 'weights_sha256': expected_weights,
               'config_sha256': expected_config, 'initial_sha256': initial_sha256,
               'prefix_parameter_sha256': manifest.get('prefix_parameter_sha256'),
               'policy': manifest.get('policy'), 'items': len(items), 'prefix_only': True,
               'tensor_files_verified': verified_files, 'tensor_bytes_verified': verified_bytes,
               'verify_all': bool(verify_all), 'tensor_shapes': {'prefix': list(PREFIX_SHAPE)},
               'member_hashes_verified': member_hashes_verified,
               'verification_subset_only': verify_members is not None,
               'roi_access_policy': manifest.get('roi_access_policy'),
               'last_layers_reused': False, 'frozen_features_reused': False,
               'roi_features_reused': False, 'original_rgb_gradients': True, 'original_rgb_roi': True,
               'provenance_only_not_reverified': {
                   'source_sha256': manifest.get('source_sha256'),
                   'environment': manifest.get('environment'),
                   'note': 'old code/environment provenance of the producing run; this branch binds '
                           'its own sources and environment separately'}}
    return PrefixCache(cache_root, items, manifest, namespace), receipt


def prefix_payload_bytes(members, *, views=21, patch_grid=576, hidden=768, dtype_bytes=4):
    """The plan's capacity arithmetic, recomputed rather than quoted."""
    return int(members) * int(views) * int(patch_grid) * int(hidden) * int(dtype_bytes)


def extract_prefix(records, images_root, weights, out, *, namespace, initial_sha256=None,
                   prepared_sha256=None, batch_views=8):
    """Build a new prefix-only cache: 21 views per image, no-grad, float32 on disk.

    The extraction runs the live ten-layer prefix; only the prefix kind is written, so the
    external side never pretends to carry legacy frozen-feature/ROI tensors.
    """
    import torch
    import numpy as np
    from scripts.local_visual_adaptation_20261006.data import load_image, preprocess
    from scripts.local_visual_adaptation_20261006.model import set_seed
    from .model import build_model
    out = Path(out)
    if out.exists():
        raise InputError('Preserve the existing prefix attempt: ' + str(out))
    records = sorted(records, key=lambda record: record['file_name'])
    out.mkdir(parents=True)
    set_seed(CONTRACT['seed'])
    model = build_model(weights).cuda()
    model.eval()
    prefix_id = model.prefix_identity()
    items = []
    for record in records:
        image_path = Path(images_root) / record['file_name']
        if sha(image_path) != record['sha256']:
            raise InputError('Image changed during prefix extraction: ' + record['file_name'])
        image = load_image(image_path)
        pixels = torch.from_numpy(np.stack([preprocess(image, box) for box in record['views']]))
        chunks = []
        with torch.no_grad():
            from scripts.local_visual_adaptation_20261006.model import autocast
            with autocast():
                for begin in range(0, CONTRACT['views'], batch_views):
                    hidden = model.prefix(pixels[begin:begin + batch_views].cuda())
                    chunks.append(hidden.float().cpu())
        value = torch.cat(chunks).numpy()
        if value.dtype != np.float32 or list(value.shape) != list(PREFIX_SHAPE) or not np.isfinite(value).all():
            raise NumericFailure('Extracted prefix tensor contract: ' + record['file_name'])
        filename = f'{record["file_name"]}.prefix.npy'
        path = out / filename
        np.save(path, value)
        items.append({'file_name': record['file_name'], 'image_sha256': record['sha256'],
                      'roi_ids': [row['annotation_id'] for row in record['rois']],
                      'files': {'prefix': {'path': filename, 'sha256': sha(path),
                                           'shape': list(PREFIX_SHAPE), 'dtype': 'float32',
                                           'bytes': path.stat().st_size}}})
    del model
    torch.cuda.empty_cache()
    manifest = {'version': EXTERNAL_CACHE_VERSION, 'namespace': namespace,
                'policy': 'prefix_only_selection_batch8_gradient_original_rgb_batch1',
                'prepared_sha256': prepared_sha256, 'weights_sha256': sha(Path(weights) / 'model.safetensors'),
                'config_sha256': sha(Path(weights) / 'config.json'),
                'initial_sha256': initial_sha256, 'prefix_parameter_sha256': prefix_id,
                'roi_access_policy': 'ROI tensors are never cached in this branch; ROI is recomputed '
                                     'from original RGB for positive training members only',
                'items': items}
    write(out / 'manifest.json', manifest)
    return {'items': len(items), 'prefix_parameter_sha256': prefix_id,
            'payload_bytes': prefix_payload_bytes(len(items)), 'manifest_sha256': sha(out / 'manifest.json')}
