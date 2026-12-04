"""D5 predict: the real complete inference path for the v2 candidate packages.

The entry point accepts images, a frozen package and an output directory only. The visual
score is the external-initialized max-view sigmoid; the candidate score is the frozen
formula (`V_external` = visual, `F_external` = 0.5 * YN_3seed_mean + 0.5 * V_external) with
the candidate's own threshold. The three YN seeds run through the frozen detector recipe;
the submission validator refuses missing/extra/duplicate names, bools, floats, strings and
out-of-range integers. No adjustable `batch` parameter exists: each image is scored
independently and list order only changes I/O order, so single-image and list runs share
one code path.
"""
import csv
import json
from pathlib import Path

from .common import CONTRACT, InputError, TrainingFailure, object_sha, read, sha, write

PACK_CONFIG_KEYS = ('candidate', 'formula', 'threshold', 'threshold_repr', 'visual_recipe',
                    'FINAL_YN_seeds', 'yn_inference', 'environment_lock', 'fits', 'offline')


def validate_submission(document, expected_names):
    """The official `{file_name: int 0/1}` contract; every wrong shape is refused."""
    if not isinstance(document, dict):
        raise InputError('Submission must be an object')
    expected, actual = set(expected_names), set(document)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        raise InputError('Submission membership: missing=%s extra=%s' % (missing[:3], extra[:3]))
    for name, value in document.items():
        if type(value) is not int:
            raise InputError('Submission value must be a plain integer: ' + name)
        if value not in (0, 1):
            raise InputError('Submission value outside {0,1}: ' + name)


def load_pack(pack_dir):
    """Load and hash-verify the pack manifest; every member SHA is re-checked."""
    pack_dir = Path(pack_dir)
    manifest = read(pack_dir / 'pack_manifest_20261009.json')
    if manifest.get('scope') != 'external_visual_adaptation_v2_20261009_pack':
        raise InputError('Pack scope')
    for relative, info in manifest['members'].items():
        path = pack_dir / relative
        if not path.is_file() or sha(path) != info['sha256']:
            raise InputError('Pack member changed: ' + relative)
    if object_sha({'members': manifest['members'], 'config': manifest['config']}) != manifest['pack_sha256']:
        raise InputError('Pack SHA mismatch')
    return manifest


def load_visual(pack_dir, device='cuda'):
    """Rebuild the candidate visual model from the package's own weights and checkpoint."""
    import torch
    from .model import build_model
    pack_dir = Path(pack_dir)
    config = load_pack(pack_dir)['config']
    model = build_model(pack_dir / 'vision_weights').cuda() if device == 'cuda' else build_model(pack_dir / 'vision_weights')
    state = torch.load(pack_dir / 'models/FINAL_VISUAL/last.pt', weights_only=True, map_location='cpu')
    model.load_state_dict(state, strict=True)
    model.eval()
    if config.get('visual_prefix_sha256') and model.prefix_identity() != config['visual_prefix_sha256']:
        raise InputError('Pack visual prefix identity')
    return model


def load_image(path):
    from scripts.local_visual_adaptation_20261006.data import load_image as load
    return load(path)


def views_for(image):
    from scripts.local_visual_adaptation_20261006.data import views
    return views(image.size[0], image.size[1])


def score_visual(model, image, views):
    """21 fixed views in 8+8+5 chunks; the first maximum, then sigmoid."""
    import numpy as np
    import torch
    from scripts.local_visual_adaptation_20261006.data import preprocess
    from scripts.local_visual_adaptation_20261006.model import autocast
    chunks = []
    with torch.no_grad(), autocast():
        for start in range(0, CONTRACT['views'], 8):
            x = torch.from_numpy(np.stack([preprocess(image, box)
                                           for box in views[start:start + 8]])).cuda()
            chunks.append(model(x))
        z = torch.cat(chunks).float().cpu()
    if not torch.isfinite(z).all():
        raise InputError('Nonfinite view logits')
    maximum = int(z.argmax())
    return {'score': float(torch.sigmoid(z[maximum])), 'max_index': maximum,
            'view_logits': z.tolist()}


def yn_three_seed_mean(pack_dir, images, out, *, device=0):
    """The frozen detector recipe on the three production seeds; float64 mean over seeds."""
    from scripts.f1_candidate_delivery_20261007 import detector
    pack_dir, out = Path(pack_dir), Path(out)
    manifest = load_pack(pack_dir)
    seeds = manifest['config']['FINAL_YN_seeds']
    if len(seeds) != 3:
        raise InputError('F_external needs the three production YN seeds')
    per_seed = []
    for seed in seeds:
        scores, _ = detector.score_images(out / f'yn_seed{seed}', pack_dir / f'models/FINAL_YN_seed{seed}/last.pt',
                                          images, device=device, task_id=f'predict_seed{seed}')
        per_seed.append(scores)
    names = [Path(image).name for image in images]
    return {name: sum(per_seed[index][name] for index in range(3)) / 3 for name in names}


def run(pack_dir, images, out, *, device='cuda', yn_device=0, limits=None):
    """Full candidate inference: visual + three-seed YN fusion + the candidate threshold.

    `limits` is a test-only hook `{'visual_seconds': ..}` used by the acceptance battery to
    inject a forced failure; it is not part of the normal call surface.
    """
    from scripts.local_visual_adaptation_20261006.model import set_seed
    set_seed(CONTRACT['seed'])
    if device != 'cuda':
        from .common import EnvironmentFailure
        raise EnvironmentFailure('This frozen inference recipe requires CUDA/BF16')
    pack_dir, out = Path(pack_dir), Path(out)
    manifest = load_pack(pack_dir)
    config = manifest['config']
    for key in PACK_CONFIG_KEYS:
        if key not in config:
            raise InputError('Pack config misses: ' + key)
    images = [Path(image) for image in images]
    names = [image.name for image in images]
    if not names or len(set(names)) != len(names):
        raise InputError('Predict needs distinct image names')
    for image in images:
        if not image.is_file():
            raise InputError('Missing image: ' + str(image))
    if out.exists():
        raise InputError('Preserve the existing prediction attempt: ' + str(out))
    out.mkdir(parents=True)
    model = load_visual(pack_dir, device=device)
    from .model import runtime_lock, validate_runtime_lock
    lock = runtime_lock(model)
    validate_runtime_lock(lock)
    visual_rows = []
    for image_path in images:
        image = load_image(image_path)
        scored = score_visual(model, image, views_for(image))
        visual_rows.append({'file_name': image_path.name, **scored})
    del model
    if device == 'cuda':
        import torch
        torch.cuda.empty_cache()
    candidate = config['candidate']
    threshold = float(config['threshold'])
    yn_scores = None
    if candidate == 'F_external':
        yn_scores = yn_three_seed_mean(pack_dir, images, out, device=yn_device)
    elif candidate != 'V_external':
        raise InputError('Unknown candidate: ' + str(candidate))
    predictions = []
    for row in visual_rows:
        name = row['file_name']
        if candidate == 'V_external':
            score = row['score']
        else:
            score = 0.5 * yn_scores[name] + 0.5 * row['score']
        predictions.append({'file_name': name, 'visual_score': row['score'],
                            'yn_3seed_mean': yn_scores[name] if yn_scores else None,
                            'candidate': candidate, 'score': score, 'threshold': threshold,
                            'label': int(score >= threshold), 'max_index': row['max_index'],
                            'view_logits': row['view_logits']})
    document = {row['file_name']: row['label'] for row in predictions}
    validate_submission(document, names)
    write(out / 'submission_20261009.json', document)
    with (out / 'predictions_20261009.csv').open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['file_name', 'visual_score', 'yn_3seed_mean',
                                                    'candidate', 'score', 'threshold', 'label'])
        writer.writeheader()
        for row in predictions:
            writer.writerow({key: row[key] for key in writer.fieldnames})
    write(out / 'predict_receipt_20261009.json',
          {'schema_version': 1, 'scope': 'external_visual_adaptation_v2_20261009_predict',
           'pass': True, 'candidate': candidate, 'threshold': threshold,
           'images': len(images), 'labels': sum(row['label'] for row in predictions),
           'pack_sha256': manifest['pack_sha256'], 'pack_manifest_sha256': sha(pack_dir / 'pack_manifest_20261009.json'),
           'runtime_lock': lock,
           'submission_sha256': sha(out / 'submission_20261009.json'),
           'yn_three_seed_mean': candidate == 'F_external',
           'batch_parameter': None,
           'batch_note': 'no adjustable batch parameter exists; every image is scored independently '
                         'and list order only changes I/O order'})
    return {'pass': True, 'candidate': candidate, 'images': len(images),
            'labels': sum(row['label'] for row in predictions), 'threshold': threshold}


def build_pack(*, out, vision_weights, visual_last, yn_lasts, config, code_root, project):
    """Build the self-contained candidate package: weights, models, code, manifest, SHAs."""
    out = Path(out)
    if out.exists():
        raise InputError('Preserve the existing pack: ' + str(out))
    out.mkdir(parents=True)

    def copy(source, target):
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        with Path(source).open('rb') as reader, target.open('xb') as writer:
            for block in iter(lambda: reader.read(1048576), b''):
                writer.write(block)
        if sha(target) != sha(source):
            raise InputError('Pack copy mismatch: ' + str(target))

    copy(Path(vision_weights) / 'config.json', out / 'vision_weights/config.json')
    copy(Path(vision_weights) / 'model.safetensors', out / 'vision_weights/model.safetensors')
    copy(visual_last, out / 'models/FINAL_VISUAL/last.pt')
    for seed, path in sorted(yn_lasts.items()):
        copy(path, out / f'models/FINAL_YN_seed{seed}/last.pt')
    members = sorted(Path(__file__).parent.glob('*.py'))
    from .pack import DEPENDENCY_MEMBERS
    members += [Path(project) / name for name in DEPENDENCY_MEMBERS]
    for source in members:
        relative = Path(source).resolve().relative_to(Path(project).resolve())
        copy(source, out / 'code' / relative)
    write(out / 'pack_config.json', config)
    files = {}
    for path in sorted(out.rglob('*')):
        if path.is_file() and path.name != 'pack_manifest_20261009.json':
            files[path.relative_to(out).as_posix()] = {'sha256': sha(path), 'bytes': path.stat().st_size}
    manifest = {'schema_version': 1, 'scope': 'external_visual_adaptation_v2_20261009_pack',
                'members': files, 'config': config,
                'pack_sha256': object_sha({'members': files, 'config': config}),
                'built_at_utc': None}
    write(out / 'pack_manifest_20261009.json', manifest)
    return manifest
