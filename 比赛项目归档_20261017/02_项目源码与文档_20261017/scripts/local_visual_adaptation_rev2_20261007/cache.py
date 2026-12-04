"""Prefix selection and separate BF16-shape frozen-feature caches.

Torch and the hybrid model import lazily inside the compute helpers so the manifest
and reader contracts stay testable on a CPU-only interpreter.
"""
import argparse
import time
from pathlib import Path
import numpy as np
from .common import CONTRACT, read, write, sha, validate_prepared, safe_member, load_image, preprocess, package_sources, environment


def extract(project, weights, prepared, out, names=None, initial=None):
    import torch
    from .model import HybridClassifier, autocast, set_seed
    manifest = validate_prepared(prepared)
    out = Path(out)
    if out.exists():
        raise FileExistsError('Preserve cache attempt')
    wanted = {record['file_name'] for record in manifest['records']} if names is None else set(names)
    rows = [record for record in manifest['records'] if record['file_name'] in wanted]
    if len(rows) != len(wanted) or not rows:
        raise ValueError('Explicit cache membership mismatch')
    out.mkdir(parents=True)
    set_seed(CONTRACT['seed'])
    model = HybridClassifier(str(weights), 'frozen', initial).cuda()
    prefix_id = model.prefix_identity()
    items = []
    for number, record in enumerate(rows):
        image_path = Path(project) / 'train/images' / record['file_name']
        if sha(image_path) != record['sha256']:
            raise ValueError('Image changed')
        image = load_image(image_path)
        pixels = torch.from_numpy(np.stack([preprocess(image, box) for box in record['views']]))
        chunks, select, single, roi_features = [], [], [], []
        with torch.no_grad(), autocast():
            for begin in range(0, 21, 8):
                x = pixels[begin:begin + 8].cuda()
                hidden = model.prefix(x)
                chunks.append(hidden.cpu())
                # Compute full-RGB feature for frozen arm, preserving original batch shape.
                select.append(model.normalized_rgb(x).cpu())
            for view in range(21):
                single.append(model.normalized_rgb(pixels[view:view + 1].cuda()).cpu())
            for region in record['rois']:
                x = torch.from_numpy(preprocess(image, region['crop'])).unsqueeze(0).cuda()
                roi_features.append(model.normalized_rgb(x).cpu())
        arrays = {
            'prefix': torch.cat(chunks).numpy(),
            'select_features': torch.cat(select).numpy(),
            'single_features': torch.cat(single).numpy(),
            'roi_features': torch.cat(roi_features).numpy() if roi_features else np.empty((0, 768), dtype=np.float32),
        }
        expected = {'prefix': (21, 576, 768), 'select_features': (21, 768), 'single_features': (21, 768), 'roi_features': (len(record['rois']), 768)}
        files = {}
        for kind, value in arrays.items():
            if value.dtype != np.float32 or value.shape != expected[kind] or not np.isfinite(value).all():
                raise ValueError('Cache tensor contract: ' + kind)
            filename = f'{record["file_name"]}.{kind}.npy'
            path = out / filename
            np.save(path, value, allow_pickle=False)
            files[kind] = {'path': filename, 'sha256': sha(path), 'shape': list(value.shape), 'dtype': 'float32', 'bytes': path.stat().st_size}
        items.append({'file_name': record['file_name'], 'image_sha256': record['sha256'], 'roi_ids': [r['annotation_id'] for r in record['rois']], 'files': files})
        if number % 10 == 0:
            print('cache', number + 1, '/', len(rows), flush=True)
    write(out / 'manifest.json', {
        'version': 'rev2_20261007', 'policy': CONTRACT['cache_policy'],
        **cache_binding(prepared, weights, initial),
        'prefix_parameter_sha256': prefix_id, 'items': items, 'complete_official': len(rows) == 1100,
        'roi_access_policy': 'ROI features are retrieved only for positive training members',
    })


CACHE_BINDING_KEYS = ('prepared_sha256', 'weights_sha256', 'config_sha256',
                      'initial_sha256', 'source_sha256', 'environment')


def cache_binding(prepared, weights, initial=None):
    return {
        'prepared_sha256': sha(Path(prepared) / 'data_manifest.json'),
        'weights_sha256': sha(Path(weights) / 'model.safetensors'),
        'config_sha256': sha(Path(weights) / 'config.json'),
        'initial_sha256': sha(initial) if initial else None,
        'source_sha256': package_sources(), 'environment': environment(),
    }


def validate_cache_binding(manifest, expected):
    for key in CACHE_BINDING_KEYS:
        if manifest.get(key) != expected[key]:
            raise ValueError('Cache parent/source/environment mismatch: ' + key)
    return manifest


class CacheReader:
    def __init__(self, root, prepared, weights, initial=None, complete=False, expected=None):
        self.root = Path(root)
        self.manifest = read(self.root / 'manifest.json')
        if expected is None:
            expected = cache_binding(prepared, weights, initial)
        validate_cache_binding(self.manifest, expected)
        self.items = {item['file_name']: item for item in self.manifest['items']}
        if len(self.items) != len(self.manifest['items']) or (complete and len(self.items) != 1100):
            raise ValueError('Cache membership coverage')
        self.verified = set()

    def array(self, record, kind):
        item = self.items[record['file_name']]
        if item['image_sha256'] != record['sha256'] or item['roi_ids'] != [r['annotation_id'] for r in record['rois']]:
            raise ValueError('Cache coordinate/image dependency')
        info = item['files'][kind]
        path = safe_member(self.root, info['path'])
        key = (record['file_name'], kind)
        if key not in self.verified:
            if sha(path) != info['sha256'] or path.stat().st_size != info['bytes']:
                raise ValueError('Corrupt cache')
            self.verified.add(key)
        value = np.load(path, mmap_mode='r', allow_pickle=False)
        if value.dtype != np.float32 or list(value.shape) != info['shape'] or not np.isfinite(value).all():
            raise ValueError('Invalid cached tensor')
        return value

    def selection(self, model, record, arm):
        import torch
        from .model import autocast
        kind = 'prefix' if arm == 'adapted' else 'select_features'
        started = time.perf_counter()
        value = self.array(record, kind)
        loaded = time.perf_counter()
        with torch.no_grad(), autocast():
            logits = []
            for begin in range(0, 21, 8):
                x = torch.from_numpy(np.array(value[begin:begin + 8], copy=True)).cuda()
                logits.append(model.prefix_logits(x) if arm == 'adapted' else model.feature_logits(x))
            z = torch.cat(logits).float().cpu()
        self.last_selection_timing = {'read_validate_seconds': loaded - started, 'selection_compute_transfer_seconds': time.perf_counter() - loaded}
        if not torch.isfinite(z).all():
            raise ValueError('Nonfinite selection score')
        return int(z.argmax()), z

    def training_feature(self, record, view, members):
        if record['file_name'] not in members:
            raise ValueError('Held-out feature cannot supply gradients')
        import torch
        return torch.from_numpy(np.array(self.array(record, 'single_features')[view:view + 1], copy=True)).cuda()

    def training_roi(self, record, index, members):
        if record['file_name'] not in members or record['label'] != 1:
            raise ValueError('ROI outside positive training membership')
        import torch
        return torch.from_numpy(np.array(self.array(record, 'roi_features')[index:index + 1], copy=True)).cuda()


def main():
    parser = argparse.ArgumentParser()
    for key in ('project', 'weights', 'prepared', 'out'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--names', help='JSON list of an explicit engineering subset; absent means official1100')
    parser.add_argument('--initial-model')
    args = parser.parse_args()
    extract(args.project, args.weights, args.prepared, args.out, read(args.names) if args.names else None, args.initial_model)


if __name__ == '__main__':
    main()
