"""Conditional final fit -> source-OOF threshold -> offline pack -> real acceptance."""
import csv
import os
import subprocess
import sys
from pathlib import Path

from .common import (CONTRACT, PRODUCTION_TASK, InputError, AuthorizationFailure,
                     NumericFailure, read, sha, write)
from .lifecycle import accepted_evaluation


def validate_production_gate(directory, candidate):
    report, bindings = accepted_evaluation(directory, pilot=False)
    if report.get('covered_images') != 1100 or report.get('evaluated_outers') != list(range(5)):
        raise InputError('Production requires full five-source coverage')
    if candidate not in ('V_external', 'F_external'):
        raise InputError('Production needs the R3-approved candidate')
    result = report['overall'][candidate]['metrics']
    if result['f1'] < CONTRACT['gate_f1_min'] or report['replacement_check'][candidate]['beats_v_official'] is not True:
        raise AuthorizationFailure('Candidate has not beaten the current best; no final fit')
    return report, bindings


def source_oof_threshold(prepared, fits, role_scores, candidate):
    from .evaluate import fit_scores, select_threshold
    from .accept import _scan_independent
    records = read(Path(prepared) / 'data_manifest.json')['records']
    labels = {row['file_name']: row['label'] for row in records}
    from .evaluate import load_role_scores
    yn = load_role_scores(role_scores)['yn']
    scores = {}
    for fold in range(5):
        held = fit_scores(Path(fits) / ('E' + str(fold)))
        expected = {row['file_name'] for row in records if row['fold'] == fold}
        if set(held) != expected:
            raise InputError('Production source OOF membership changed')
        for name, value in held.items():
            scores[name] = value if candidate == 'V_external' else (value + yn[f'outer_o{fold}'][name]) / 2
    names = sorted(scores)
    chosen = select_threshold([scores[name] for name in names], [labels[name] for name in names])
    independent = _scan_independent([scores[name] for name in names], [labels[name] for name in names])
    if chosen != independent or len(names) != 1100:
        raise InputError('Independent production calibration mismatch')
    return {'candidate': candidate, 'threshold': chosen['threshold'], 'selection': chosen,
            'members': 1100, 'source': 'five Eo source OOF; not a new generalization score',
            'scores': scores}


def accept_pack(pack, images, out):
    from . import predict, accept
    out = Path(out)
    if out.exists():
        raise InputError('Preserve pack acceptance attempt')
    out.mkdir(parents=True)
    def rows(directory):
        with (directory / 'predictions_20261009.csv').open(encoding='utf8', newline='') as handle:
            return {row['file_name']: (float(row['score']), int(row['label'])) for row in csv.DictReader(handle)}
    predict.run(pack, images, out / 'list')
    baseline = rows(out / 'list')
    predict.run(pack, images, out / 'reload')
    if rows(out / 'reload') != baseline:
        raise NumericFailure('Reload changed real candidate scores/labels')
    for index, image in enumerate(images):
        directory = out / f'single_{index}'
        predict.run(pack, [image], directory)
        if rows(directory)[Path(image).name] != baseline[Path(image).name]:
            raise NumericFailure('Single/list real candidate scores or labels differ')
    probes = accept.submission_probes(predict.validate_submission, list(baseline), out)
    write(out / 'images.json', [str(Path(image).resolve()) for image in images])
    environment = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                       PYTHONPATH=str((Path(pack) / 'code').resolve()))
    work = out / 'standalone_cwd'
    work.mkdir()
    completed = subprocess.run([sys.executable, '-m', 'scripts.external_visual_adaptation_v2_20261009',
        'predict', '--pack', str(Path(pack).resolve()), '--images', str((out / 'images.json').resolve()),
        '--out', str((out / 'standalone').resolve())], cwd=work, env=environment,
        capture_output=True, text=True, encoding='utf8', timeout=1800)
    write(out / 'standalone_process.json', {'returncode': completed.returncode,
        'stdout': completed.stdout, 'stderr': completed.stderr})
    if completed.returncode or rows(out / 'standalone') != baseline:
        raise NumericFailure('Package-only offline inference failed or changed predictions')
    receipt = {'pass': True, 'images': len(images), 'real_formula': predict.load_pack(pack)['config']['formula'],
        'single_list_scores_equal': True, 'reload_scores_equal': True,
        'package_only_offline_equal': True, 'invalid_json': probes,
        'submission_sha256': sha(out / 'list' / 'submission_20261009.json'), 'pending_review': 'R4'}
    write(out / 'pack_acceptance_20261009.json', receipt)
    return receipt


def finalize(args, state):
    from .predict import build_pack
    from .engineering import engineering_sample
    validate_production_gate(args.evaluation, args.candidate)
    if state['phase'] != 'VERIFIED' or state['task'] != PRODUCTION_TASK:
        raise InputError('Final visual fit is not VERIFIED')
    if not args.pack_out:
        raise InputError('Conditional production needs a new pack-out directory')
    fits = Path(args.out).parent
    calibration = source_oof_threshold(args.prepared, fits, args.role_scores, args.candidate)
    yn_lasts = {}
    if args.candidate == 'F_external':
        if not args.yn_pack:
            raise InputError('F_external requires the existing accepted full-data YN pack')
        manifest = read(Path(args.yn_pack) / 'pack_manifest_20261007.json')
        expected = {20260721:'574fb528331906c29bac428e07863ff6cdd3117dadb28f63ae5939bdf6e19840',
                    20260722:'c4a4f587fcfaf7871b8798c34e2823e24cf5de8c444f7afb55e3c2b812abf3ec',
                    20260723:'03483e5ed11e25250a0c08277b78e34de034974aeb229c24ca96e6d9d9548326'}
        for seed, digest in expected.items():
            path = Path(args.yn_pack) / f'models/FINAL_YN_seed{seed}/last.pt'
            if sha(path) != digest:
                raise InputError('Production YN differs from the accepted all-data weight')
            yn_lasts[seed] = path
    config = {'candidate': args.candidate,
        'formula': 'V_external' if args.candidate == 'V_external' else '0.5 * YN_3seed_mean + 0.5 * V_external',
        'threshold': calibration['threshold'], 'threshold_repr': repr(calibration['threshold']),
        'visual_recipe': CONTRACT, 'FINAL_YN_seeds': sorted(yn_lasts),
        'yn_inference': 'frozen P3 max fire confidence; three seeds float64 mean',
        'environment_lock': {key:value for key,value in CONTRACT.items() if key.startswith('locked_')},
        'fits': {PRODUCTION_TASK: sha(Path(args.out) / 'last.pt')}, 'offline': True,
        'external_encoder_sha256': sha(args.external_encoder), 'status': 'PENDING_R4',
        'visual_prefix_sha256': read(Path(args.out) / 'training_receipt.json')['prefix_parameter_sha256']}
    pack = build_pack(out=args.pack_out, vision_weights=args.weights,
        visual_last=Path(args.out) / 'last.pt', yn_lasts=yn_lasts, config=config,
        code_root=args.project, project=args.project)
    write(Path(args.pack_out).parent / (Path(args.pack_out).name + '_calibration_20261009.json'), calibration)
    records = read(Path(args.prepared) / 'data_manifest.json')['records']
    if args.accept_images:
        images = read(args.accept_images)
    else:
        chosen = engineering_sample(records)
        # Include the closest source-OOF scores to the frozen production threshold.
        closest = sorted(calibration['scores'], key=lambda name:
            (abs(calibration['scores'][name] - calibration['threshold']), name))[:8]
        names = list(dict.fromkeys([row['file_name'] for row in chosen] + closest))
        images = [str(Path(args.images_root) / name) for name in names]
    accept_pack(args.pack_out, images, Path(args.pack_out).parent / (Path(args.pack_out).name + '_acceptance'))
    return pack
