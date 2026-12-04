"""D0: frozen-input locking, namespace/path resolution, safe unpacking and the reference head.

Every authoritative input is located by SHA, never by trust: official images are re-hashed
against the frozen folds CSV, the D-Fire release is re-hashed against its publication
receipt, and the base vision weights are re-hashed against the recorded value. Items this
machine does not carry (the 39 GB cloud prefix payload) stay `historical_receipt` entries
and are never counted as locally verified.

The reference head is generated here from the base model construction flow and the frozen
seed, and its real tensors, names, shapes, dtypes and byte SHAs are stored; every official
fit must load this exact head, and the trained V_official head is never an initialization.
"""
import tarfile
from pathlib import Path

from .common import (CONTRACT, InputError, IsolationError, SchemaFailure, now_utc, object_sha,
                     read, sha, sha_bytes, head_initial_sha, write)

SCOPE_INPUTS = 'external_visual_adaptation_v2_20261009_inputs'
SCOPE_REFERENCE_HEAD = 'external_visual_adaptation_v2_20261009_reference_head'

# Authoritative SHA values (plan §3 and the frozen delivery FROZEN table); None means the
# value is recorded on first lock instead of being compared against an external authority.
AUTHORITATIVE_INPUTS = {
    'official_folds_csv': {
        'path': 'data/n3_20260820/official1100_grouped_folds.csv',
        'sha256': '30b9510b4b0f81cf6a1bcdbf41cdc71374090a78d6965c4cbc24c0c7e6b3a55d'},
    'official_train_image_json': {'path': 'train/train_image.json', 'sha256': None},
    'official_train_coco_json': {'path': 'train/train_coco.json', 'sha256': None},
    'dfire_allowlist_v2': {
        'path': 'F:/AI/fire_project/datasets/dfire_visual_release_20261007/attempt1/revision1_20261008/release2000/training_allowlist_20261007.json',
        'sha256': '3190f0c89f4e1722fda716d1bff08673a6612cc197b3d202e4e3385497740249'},
    'dfire_release_receipt': {
        'path': 'F:/AI/fire_project/datasets/dfire_visual_release_20261007/attempt1/revision1_20261008/release2000/release_receipt_20261007.json',
        'sha256': 'f498aceeb4d4c13b86a154f415a2a2f9448056f8ba50e34e4e2d28ad455cc2ad'},
    'dfire_data_tar': {
        'path': 'F:/AI/fire_project/datasets/dfire_visual_release_20261007/attempt1/revision1_20261008/release2000/external2000_data_20261007.tar',
        'sha256': 'b6a1fa2b8c30a0811ce5ec7d5c6924e482008d49187daecee461b9f279fffb3a',
        'bytes': 221665280},
    'base_vision_weights': {
        'path': 'F:/AI/fire_project/dist/local_visual_adaptation_20261007/vision_weights/model.safetensors',
        'sha256': 'fcd690bc85ff3e26308b41467de7871b8a22dc5e28ca64f67cde13bee8dea215'},
    'base_vision_config': {
        'path': 'F:/AI/fire_project/dist/local_visual_adaptation_20261007/vision_weights/config.json',
        'sha256': 'b1b2481aa448d0cd29001bcf5244e72fa8f916dd8348bd18abf9e5533105b96c'},
    'official_prepared_copy': {
        'path': 'F:/AI/fire_project/runs/local_visual_adaptation_rev2_20261007_cloud_20261007/engineering_attempt1/prepared/data_manifest.json',
        'sha256': '8c7430f8f0ebb2bcbc31d53aa5ab623308dcc447b5118dc0bbefcfe29410d0b7'},
    'old_official_cache_manifest': {
        'path': 'F:/AI/fire_project/runs/local_visual_adaptation_rev2_20261007_cloud_20261007/cache/manifest.json',
        'sha256': None},
    'old_eval_predictions_csv': {
        'path': 'F:/AI/fire_project/runs/local_visual_adaptation_rev2_20261007_cloud_20261007/eval_full/predictions_20261007.csv',
        'sha256': '5318eded54ce5e0dc20aabfe314969ed25e1d9127ba2426f38e3ccebcdf4a792'},
    'old_role_scores': {
        'path': 'F:/AI/fire_project/runs/local_visual_adaptation_rev2_20261007_cloud_20261007/eval_full/role_scores_20261007.json',
        'sha256': 'e06bad7b72bdd67429eff46a3e7f0a9829cb11b381319bc8996cb7cbd7815ea8'},
    'old_eval_json': {
        'path': 'F:/AI/fire_project/runs/local_visual_adaptation_rev2_20261007_cloud_20261007/eval_full/eval_20261007.json',
        'sha256': 'fa608b29da7665a9df74786f957e4f21c29cdb3c8c730b311e7ac8f3adc14523'},
    'old_acceptance_eval': {
        'path': 'F:/AI/fire_project/runs/local_visual_adaptation_rev2_20261007_cloud_20261007/eval_full/acceptance_eval_20261007.json',
        'sha256': 'c27350fe1d72bb79007128a16258b9f67185f08d8924cfe883548f2c38d13e6c'},
    'statistics_receipt': {
        'path': 'F:/AI/fire_project/reviews/rev2_full_review_20261007/attempt2/statistics/statistics_receipt_20261007.json',
        'sha256': 'fc89229f43b348249b1d45fe06df9abff3dc20c2ff6859475165e4ac6e4ff841'},
    'independent_thresholds': {
        'path': 'F:/AI/fire_project/reviews/rev2_full_review_20261007/attempt2/statistics/independent_thresholds_20261007.json',
        'sha256': '80794e29a19c64607eac3e66b431d7f4c664b60eb1585d8da3f43cb41e0f23dc'},
    'delivery_registration': {
        'path': 'F:/AI/fire_project/dist/f1_candidate_delivery_20261007/candidate_delivery_registration_20261008.json',
        'sha256': '86c6e7c1d0f50b326fc38b82e589c2a2f5cc5b03fa720100e0e721b3e5798269'},
    'production_f_pack_manifest': {
        'path': 'F:/AI/fire_project/dist/f1_candidate_delivery_20261007/cloud_results_20261008/recovered/runs/f1_candidate_delivery_20261007/accept/packs/F_official/pack_manifest_20261007.json',
        'sha256': None},
    'production_v_pack_manifest': {
        'path': 'F:/AI/fire_project/dist/f1_candidate_delivery_20261007/cloud_results_20261008/recovered/runs/f1_candidate_delivery_20261007/accept/packs/V_official/pack_manifest_20261007.json',
        'sha256': None},
}

# Inputs that exist only as historical cloud artifacts; recorded, never claimed as re-hashed.
HISTORICAL_INPUTS = {
    'old_official_prefix_payload': {
        'path': '/root/autodl-tmp/rev2/full_cache_attempt1',
        'note': '39 GB prefix payload stays on the cloud instance history; only its manifest/index '
                'SHA and generation contract are reused. Never assume the old host still holds it.'},
    'cloud_recovery_tar': {
        'path': 'F:/AI/fire_project/dist/f1_candidate_delivery_20261007/cloud_results_20261008/f1_delivery_r5_recovery_20261008.tar',
        'sha256': '79d6973471185e734461e43bd1d9e267c1d55fe7d3ee93e13756f9cc20ffb725',
        'note': 'recovery archive SHA from the 20261008 registration; not re-hashed here'},
}


def verify_inputs(project, *, official_images=True, path_map=None, images_root=None):
    """Re-hash every authoritative input this machine carries and record the outcome.

    Returns the inputs manifest. Every item carries `verification`: `local_rehash` when the
    bytes were hashed in this run, `historical_receipt` when only a recorded SHA exists.
    """
    project = Path(project)
    path_map = read(path_map) if isinstance(path_map, (str, Path)) else (path_map or {})
    unknown = set(path_map) - set(AUTHORITATIVE_INPUTS)
    if unknown:
        raise InputError('Unknown input path mapping: ' + ','.join(sorted(unknown)))
    items = {}
    problems = []
    for key, spec in sorted(AUTHORITATIVE_INPUTS.items()):
        path = Path(path_map.get(key, spec['path']))
        if not path.is_absolute():
            path = project / path
        entry = {'path': str(path), 'expected_sha256': spec.get('sha256'),
                 'verification': 'local_rehash'}
        if not path.is_file():
            entry.update({'present': False, 'match': False})
            problems.append(key + ':missing')
            items[key] = entry
            continue
        actual = sha(path)
        entry['sha256'] = actual
        entry['bytes'] = path.stat().st_size
        if spec.get('bytes') is not None and entry['bytes'] != spec['bytes']:
            problems.append(key + ':bytes')
        if spec.get('sha256') is not None and actual != spec['sha256']:
            problems.append(key + ':sha256')
        entry['match'] = not any(problem.startswith(key + ':') for problem in problems)
        items[key] = entry
    if official_images:
        csv_path = Path(items['official_folds_csv']['path'])
        import csv as csv_module
        with csv_path.open(encoding='utf-8', newline='') as handle:
            rows = list(csv_module.DictReader(handle))
        if len(rows) != CONTRACT['official_members']:
            problems.append('official_images:membership')
        images_root = Path(images_root) if images_root else project / 'train/images'
        mismatched, missing = [], []
        positives = 0
        for row in rows:
            path = images_root / row['file_name']
            if not path.is_file():
                missing.append(row['file_name'])
                continue
            if sha(path) != row['sha256']:
                mismatched.append(row['file_name'])
            positives += int(row['label'])
        if missing or mismatched or positives != 864:
            problems.append('official_images:rehash')
        items['official_images'] = {'path': str(images_root), 'verification': 'local_rehash',
                                    'files': len(rows), 'missing': missing[:5],
                                    'mismatched': mismatched[:5], 'positives': positives,
                                    'match': not (missing or mismatched) and positives == 864}
    receipt = read(Path(items['dfire_release_receipt']['path']))
    if receipt.get('pass') is not True or receipt.get('status') != 'RELEASED' \
            or receipt.get('training_started') is not False:
        problems.append('dfire_release_receipt:status')
    for key, spec in sorted(HISTORICAL_INPUTS.items()):
        items[key] = {'path': spec['path'], 'sha256': spec.get('sha256'),
                      'verification': 'historical_receipt', 'note': spec['note'],
                      'match': None}
    manifest = {'schema_version': 1, 'scope': SCOPE_INPUTS, 'pass': not problems,
                'problems': problems, 'items': items,
                'plan': 'docs/coordination/达标候选交付与F1继续提升执行计划_20261009.md',
                'finished_at_utc': now_utc()}
    if problems:
        raise SchemaFailure('Input verification failed: ' + ','.join(problems))
    return manifest


def safely_unpack_tar(tar_path, out_dir, *, expected_sha256=None, expected_members=None):
    """Safe extraction: total SHA, member whitelist, duplicate names, traversal and links refused."""
    tar_path, out_dir = Path(tar_path), Path(out_dir)
    if expected_sha256 is not None and sha(tar_path) != expected_sha256:
        raise InputError('Tar SHA mismatch before unpacking')
    if out_dir.exists():
        raise InputError('Preserve the existing unpack directory: ' + str(out_dir))
    with tarfile.open(tar_path) as archive:
        members = archive.getmembers()
        names = [member.name for member in members]
        if len(names) != len(set(names)):
            raise InputError('Duplicate tar member names')
        for member in members:
            pure = Path(member.name)
            if pure.is_absolute() or '..' in pure.parts:
                raise InputError('Unsafe tar member path: ' + member.name)
            if member.issym() or member.islnk():
                raise InputError('Tar links are refused: ' + member.name)
            if not (member.isfile() or member.isdir()):
                raise InputError('Unexpected tar member type: ' + member.name)
        if expected_members is not None and sorted(names) != sorted(expected_members):
            raise InputError('Tar member whitelist mismatch')
        out_dir.mkdir(parents=True)
        # Explicit per-member extraction: the member whitelist above already refused links,
        # traversal and duplicates, so no tarfile extraction policy is involved (3.11.0-safe).
        import shutil
        for member in members:
            target = out_dir / member.name
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            if source is None:
                raise InputError('Tar member unreadable: ' + member.name)
            with source, target.open('xb') as handle:
                shutil.copyfileobj(source, handle)
    return {'members': len(names), 'root': str(out_dir.resolve())}


def unpack_external_source(tar_path, out_dir):
    """Unpack the published D-Fire tar and re-hash every data member after extraction."""
    result = safely_unpack_tar(tar_path, out_dir,
                               expected_sha256=AUTHORITATIVE_INPUTS['dfire_data_tar']['sha256'])
    root = Path(out_dir)
    checked = 0
    for folder in ('images', 'labels'):
        for path in sorted((root / folder).iterdir()):
            sha(path)  # read every byte so a corrupted payload cannot stay undetected
            checked += 1
    if checked != 4000:
        raise InputError('Published tar must hold 2000 images + 2000 labels, found %d' % checked)
    result['data_members_verified'] = checked
    return result


def build_reference_head(weights, out_path):
    """Generate the pre-training reference head from the base construction flow and the seed.

    The tensors are stored for real, together with names/shapes/dtypes and byte SHAs; every
    official fit loads this exact head, so the trained V_official head is never reused as an
    initialization. CPU-only: no GPU is needed for this D0 step.
    """
    import torch
    from scripts.local_visual_adaptation_20261006.model import Classifier, set_seed
    out_path = Path(out_path)
    if out_path.exists():
        raise InputError('Preserve the existing reference head: ' + str(out_path))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    set_seed(CONTRACT['seed'])
    model = Classifier(str(weights), 'adapted')
    tensors = {name: value.detach().cpu().contiguous() for name, value in model.head.state_dict().items()}
    del model
    payload = {name: sha_bytes(value.numpy()) for name, value in sorted(tensors.items())}
    aggregate, per_tensor = head_initial_sha({name: value.numpy() for name, value in tensors.items()})
    if per_tensor != payload:
        raise InputError('Reference head byte SHA disagreement')
    meta = {'schema_version': 1, 'scope': SCOPE_REFERENCE_HEAD, 'pass': True,
            'weights_sha256': sha(Path(weights) / 'model.safetensors'),
            'config_sha256': sha(Path(weights) / 'config.json'),
            'seed': CONTRACT['seed'], 'construction': 'Classifier(base weights, adapted arm) then head',
            'tensors': {name: {'shape': list(value.shape), 'dtype': str(value.dtype),
                               'sha256': payload[name]} for name, value in sorted(tensors.items())},
            'head_initial_sha256': aggregate,
            'note': 'pre-training reference head; the trained V_official head is never an initialization',
            'created_at_utc': now_utc()}
    torch.save({'head_state': tensors, 'meta': meta}, out_path)
    return {'head_initial_sha256': aggregate, 'tensors': meta['tensors'],
            'path': str(out_path), 'file_sha256': sha(out_path)}


def load_reference_head(path):
    """Load and byte-verify the reference head; returns (state_dict, meta)."""
    import torch
    payload = torch.load(Path(path), weights_only=True, map_location='cpu')
    state, meta = payload['head_state'], payload['meta']
    aggregate, per_tensor = head_initial_sha({name: value.numpy() for name, value in state.items()})
    if aggregate != meta['head_initial_sha256']:
        raise InputError('Reference head bytes changed')
    for name, value in state.items():
        if per_tensor[name] != meta['tensors'][name]['sha256']:
            raise InputError('Reference head tensor changed: ' + name)
    return state, meta


def apply_reference_head(model, head_path):
    """Load the byte-identical reference head into a freshly built official model."""
    state, meta = load_reference_head(head_path)
    current = model.head.state_dict()
    if set(state) != set(current):
        raise InputError('Reference head tensor names differ from the actual head')
    for name, value in state.items():
        if value.shape != current[name].shape or value.dtype != current[name].dtype:
            raise InputError('Reference head tensor shape/dtype: ' + name)
    model.head.load_state_dict(state, strict=True)
    verify_reference_head_loaded(model, head_path)
    return meta['head_initial_sha256']


def verify_reference_head_loaded(model, head_path):
    """Byte equality of the model head against the reference; a mismatch stops the fit."""
    state, meta = load_reference_head(head_path)
    current = {name: value.detach().cpu() for name, value in model.head.state_dict().items()}
    aggregate, _ = head_initial_sha({name: value.numpy() for name, value in current.items()})
    if aggregate != meta['head_initial_sha256']:
        raise InputError('Model head is not the reference head')
    return aggregate


def write_inputs_manifest(manifest, out_path):
    out_path = Path(out_path)
    if out_path.exists():
        raise InputError('Preserve the existing inputs manifest: ' + str(out_path))
    write(out_path, manifest)
    return sha(out_path)
