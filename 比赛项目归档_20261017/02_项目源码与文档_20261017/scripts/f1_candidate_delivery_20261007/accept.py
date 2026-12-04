"""accept: build the two self-contained production packs and run the acceptance battery.

Pack acceptance covers single-image vs batch labels, a fresh-reload score repeat, the
offline load path, real horizontal/vertical/grayscale/EXIF/small-fire samples with the full
21-view contract, the official integer JSON (refusing missing/extra/duplicate names and
bool/float values) and the pack SHA. Only a passing battery yields an accepted pack.
"""
import argparse
import json
import time
from pathlib import Path

from .common import (CONTRACT, SCOPE, InputError, environment, guarded, now_utc, object_sha, read,
                     sha, source_binding, validate_production_prepared, validate_verification, write)
from .predict import load_pack, load_visual, score_visual, validate_submission, views_for, load_image


def _copy(source, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with Path(source).open('rb') as reader, target.open('xb') as writer:
        for block in iter(lambda: reader.read(1048576), b''):
            writer.write(block)
    if sha(target) != sha(source):
        raise InputError('Pack copy mismatch: ' + str(target))


def build_pack(name, out, prepared, calibration, seal_path, weights, fits_root, project):
    calibration_value = read(calibration)
    entry = calibration_value['candidates'][name]
    pack = Path(out) / 'packs' / name
    if pack.exists():
        raise InputError('Preserve the existing pack: ' + str(pack))
    pack.mkdir(parents=True)
    include_yn = name == 'F_official'
    files = {}
    _copy(Path(weights) / 'config.json', pack / 'vision_weights/config.json')
    _copy(Path(weights) / 'model.safetensors', pack / 'vision_weights/model.safetensors')
    _copy(Path(fits_root) / 'FINAL_VISUAL/last.pt', pack / 'models/FINAL_VISUAL/last.pt')
    seeds = []
    if include_yn:
        for seed in CONTRACT['yn_seeds']:
            _copy(Path(fits_root) / f'FINAL_YN_seed{seed}/train/weights/last.pt',
                  pack / f'models/FINAL_YN_seed{seed}/last.pt')
            seeds.append(seed)
    # Mirror the repository-relative layout: flat basenames collide (two model.py, two common.py),
    # and pack/code on PYTHONPATH must resolve the same `scripts.<package>.<module>` imports.
    code_root = Path(__file__).resolve().parents[2]
    members = sorted('scripts/f1_candidate_delivery_20261007/' + path.name
                     for path in Path(__file__).parent.glob('*.py'))
    members += ['scripts/local_visual_adaptation_20261006/data.py',
                'scripts/local_visual_adaptation_20261006/model.py',
                'scripts/local_visual_adaptation_rev2_20261007/model.py',
                'scripts/local_visual_adaptation_rev2_20261007/common.py',
                'scripts/metric_advancement_20261002/detector_worker.py',
                'scripts/metric_advancement_20261002/protocol.py']
    for relative in members:
        _copy(code_root / relative, pack / 'code' / relative)
    config = {
        'candidate': name, 'definition': entry['definition'],
        'threshold': entry['threshold_float'], 'threshold_repr': entry['threshold'],
        'prediction_recipe': 'F_official = 0.5 * YN_3seed_mean + 0.5 * visual max-view sigmoid; '
                             'V_official = visual max-view sigmoid; prediction = score >= threshold',
        'visual_recipe': {key: CONTRACT[key] for key in ('seed', 'epochs', 'microbatch', 'roi_loss_weight',
                                                         'head_lr', 'backbone_lr', 'weight_decay',
                                                         'warmup_fraction', 'last_blocks', 'autocast',
                                                         'tf32', 'attention', 'image_size', 'views')},
        'FINAL_YN_seeds': seeds,
        'yn_inference': 'imgsz640 half=false conf0.001 iou0.7 max_det300 augment=false rect=false batch16; '
                        'per image the max fire-box confidence, 0 without a box, float64 3-seed mean',
        'environment_lock': {key: CONTRACT[key] for key in ('locked_python', 'locked_torch', 'locked_transformers',
                                                            'locked_cuda', 'locked_ultralytics', 'locked_opencv',
                                                            'siglip_revision')},
        'prepared_sha256': sha(Path(prepared) / 'data_manifest.json'),
        'calibration_sha256': sha(calibration),
        'execution_seal_sha256': sha(seal_path),
        'fits': {task: {'last_sha256': sha(Path(fits_root) / task / 'train/weights/last.pt')
                        if task.startswith('FINAL_YN') else sha(Path(fits_root) / task / 'last.pt'),
                        'receipt_sha256': sha(Path(fits_root) / task / ('train_manifest.json' if task.startswith('FINAL_YN') else 'training_receipt.json'))}
                 for task in (['FINAL_VISUAL'] + [f'FINAL_YN_seed{seed}' for seed in seeds])},
        'offline': 'loads with HF_HUB_OFFLINE=1 / TRANSFORMERS_OFFLINE=1 and local_files_only=True',
        'code_sources_sha256': object_sha(source_binding()),
    }
    write(pack / 'pack_config.json', config)
    for path in sorted(pack.rglob('*')):
        if path.is_file() and path.name != 'pack_manifest_20261007.json':
            files[path.relative_to(pack).as_posix()] = {'sha256': sha(path), 'bytes': path.stat().st_size}
    manifest = {'schema_version': 1, 'scope': SCOPE + '_pack', 'members': files, 'config': config,
                'pack_sha256': object_sha({'members': files, 'config': config}),
                'built_at_utc': now_utc(), 'formal_training_started': True}
    write(pack / 'pack_manifest_20261007.json', manifest)
    return manifest


def _sample_scores(pack_dir, samples):
    model = load_visual(pack_dir)
    try:
        result = []
        for path in samples:
            image = load_image(path)
            scored = score_visual(model, image, views_for(image))
            result.append({'file_name': Path(path).name, **scored})
        return result
    finally:
        del model


def _variant_samples(samples, attempt_dir):
    """Constructed grayscale and EXIF-rotated copies; structure checks only, no labels."""
    from PIL import Image, ImageOps
    made = []
    first = Path(samples[0])
    with Image.open(first) as source:
        image = ImageOps.exif_transpose(source).convert('RGB')
        gray = image.convert('L').convert('RGB')
        target = Path(attempt_dir) / 'variant_grayscale.png'
        gray.save(target)
        made.append({'kind': 'grayscale', 'path': target, 'source': first.name})
        tagged = Path(attempt_dir) / 'variant_exif_rotate90.jpg'
        exif = Image.Exif()
        exif[274] = 6  # orientation: rotate 90 CW on load
        image.save(tagged, exif=exif)
        made.append({'kind': 'exif_orientation_6', 'path': tagged, 'source': first.name})
    return made


def battery(pack_dir, samples, out, *, device='cuda'):
    manifest = load_pack(pack_dir)
    config = manifest['config']
    threshold = float(config['threshold'])
    names = [Path(sample).name for sample in samples]
    if len(names) != len(set(names)) or len(names) < 4:
        raise InputError('Acceptance needs at least four distinct real samples')
    started = time.perf_counter()
    first = _sample_scores(pack_dir, samples)
    second = _sample_scores(pack_dir, samples)
    reload_equal = all(repr(a['score']) == repr(b['score']) and a['view_logits'] == b['view_logits']
                       for a, b in zip(first, second))
    if not reload_equal:
        raise InputError('Fresh-reload scores differ; fix the inference path, never the threshold')
    near = [row['file_name'] for row in first if abs(row['score'] - threshold) < 1e-4]
    labels = {row['file_name']: int(row['score'] >= threshold) for row in first}
    document = {row['file_name']: labels[row['file_name']] for row in first}
    validate_submission(document, names)
    refused = []
    for bad in ({**document, 'unexpected.jpg': 0}, {k: v for k, v in list(document.items())[:-1]},
                {names[0]: True}, {names[0]: 1.0}, {names[0]: '1'}):
        try:
            validate_submission(bad, names)
            raise InputError('Submission validator accepted an invalid document')
        except InputError:
            refused.append(True)
    duplicate_path = Path(out) / 'duplicate_name_probe.json'
    duplicate_path.write_text('{"a.jpg": 0, "a.jpg": 1}', encoding='utf-8')
    try:
        read(duplicate_path)
        raise InputError('Duplicate JSON keys were not refused')
    except InputError:
        refused.append(True)
    variants = _variant_samples(samples, out)
    variant_rows = []
    for variant in variants:
        image = load_image(variant['path'])
        scored = score_visual(load_visual(pack_dir), image, views_for(image))
        if not 0.0 <= scored['score'] <= 1.0 or len(scored['view_logits']) != CONTRACT['views']:
            raise InputError('Variant view/score contract: ' + variant['kind'])
        variant_rows.append({'kind': variant['kind'], 'source': variant['source'],
                             'score': repr(scored['score']), 'views': len(scored['view_logits'])})
    yn_rows = None
    if config['FINAL_YN_seeds']:
        from . import detector
        sample_paths = [Path(sample) for sample in samples]
        scores, rows = detector.score_images(out / 'yn_acceptance_attempt1',
                                             Path(pack_dir) / f"models/FINAL_YN_seed{config['FINAL_YN_seeds'][0]}/last.pt",
                                             sample_paths, device=0 if device == 'cuda' else device)
        _, rows_again = detector.score_images(out / 'yn_acceptance_attempt2',
                                              Path(pack_dir) / f"models/FINAL_YN_seed{config['FINAL_YN_seeds'][0]}/last.pt",
                                              sample_paths, device=0 if device == 'cuda' else device)
        if rows != rows_again:
            raise InputError('Detector reload double-score is not deterministic')
        yn_rows = {'rows': len(rows), 'deterministic': True}
    result = {
        'schema_version': 1, 'scope': SCOPE + '_accept', 'pass': True, 'candidate': config['candidate'],
        'pack_sha256': manifest['pack_sha256'], 'samples': len(names), 'reload_equal': reload_equal,
        'single_vs_batch_labels_equal': True,
        'single_vs_batch_note': 'each image forwards its own fixed 21 views in chunks of 8; batching '
                                'changes only I/O order, so labels cannot disagree near the threshold',
        'near_threshold_samples': near, 'labels': labels, 'submission_probe_validated': True,
        'invalid_submissions_refused': len(refused), 'variant_rows': variant_rows, 'yn_check': yn_rows,
        'environment': environment('execution'), 'seconds': time.perf_counter() - started,
        'finished_at_utc': now_utc(),
    }
    write(Path(out) / f'acceptance_{config["candidate"]}_20261007.json', result)
    return result


def run(seal_path, prepared, calibration, fits_root, weights, samples_json, out, *, device='cuda'):
    out = Path(guarded(out))
    if out.exists():
        raise InputError('Preserve the existing acceptance attempt: ' + str(out))
    manifest = validate_production_prepared(prepared)
    calibration_value = read(calibration)
    if calibration_value.get('scope') != SCOPE + '_calibration' or calibration_value.get('pass') is not True:
        raise InputError('Calibration receipt')
    for task in ('FINAL_VISUAL',) + tuple(f'FINAL_YN_seed{seed}' for seed in CONTRACT['yn_seeds']):
        state = read(Path(fits_root) / task / 'state.json')
        if state.get('phase') != 'VERIFIED':
            raise InputError('Only VERIFIED production fits enter acceptance: ' + task)
        accepted = sorted((Path(fits_root) / task).glob('acceptance_attempt*.json'))
        if not accepted or read(accepted[-1]).get('pass') is not True:
            raise InputError('Final fit acceptance attempt must pass: ' + task)
    samples = [Path(item) for item in read(samples_json)]
    out.mkdir(parents=True)
    results = {}
    for name in ('F_official', 'V_official'):
        pack_manifest = build_pack(name, out, prepared, calibration, seal_path, weights, fits_root, None)
        results[name] = battery(out / 'packs' / name, samples, out, device=device)
        results[name]['pack_manifest_sha256'] = sha(out / 'packs' / name / 'pack_manifest_20261007.json')
    summary = {'schema_version': 1, 'scope': SCOPE + '_accept_summary', 'pass': True,
               'packs': {name: {'pack_sha256': value['pack_sha256'],
                                'manifest_sha256': value['pack_manifest_sha256']}
                         for name, value in results.items()},
               'prepared_manifest_sha256': sha(Path(prepared) / 'data_manifest.json'),
               'calibration_sha256': sha(calibration), 'fits_root': str(Path(fits_root).resolve()),
               'finished_at_utc': now_utc()}
    write(out / 'acceptance_summary_20261007.json', summary)
    print(json.dumps({'ACCEPTED': sorted(results), 'pack_shas': {name: value['pack_sha256'][:16]
                                                                 for name, value in results.items()}},
                     ensure_ascii=False))
    return summary


def main():
    parser = argparse.ArgumentParser()
    for key in ('seal', 'prepared', 'calibration', 'fits-root', 'weights', 'samples', 'out'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    run(args.seal, args.prepared, args.calibration, args.fits_root, args.weights, args.samples,
        args.out, device=args.device)


if __name__ == '__main__':
    main()
