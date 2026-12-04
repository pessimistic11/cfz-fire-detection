"""Exercise the unchanged real predict entry on official training examples locally.

This is an engineering replay, never an accuracy evaluation or new calibration.
The old sealed package/code/threshold are read-only. Failure leaves its attempt.
"""
import argparse
import csv
import gc
import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path
from .audit import DIST, PROJECT, RUN, read, sha, write


def scores(path):
    with (path / 'detailed_scores.csv').open(encoding='utf8', newline='') as stream:
        return {r['file_name']: r for r in csv.DictReader(stream)}


def run(out):
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    import torch
    from scripts.f1_candidate_delivery_20261007 import predict
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    # Reproduce the recorded production inference context; workers set their own
    # TF32 flags. Do not confuse this with the flags after training set_seed().
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    env = {'python': sys.version, 'executable': sys.executable, 'torch': torch.__version__,
           'transformers': importlib.metadata.version('transformers'),
           'ultralytics': importlib.metadata.version('ultralytics'),
           'opencv': importlib.metadata.version('opencv-python'),
           'gpu': torch.cuda.get_device_name(0), 'cuda': torch.version.cuda,
           'matmul_tf32': False, 'cudnn_tf32': True}
    assert env['torch'] == '2.11.0+cu128' and env['transformers'] == '4.57.6'
    assert env['ultralytics'] == '8.4.78' and env['opencv'] == '4.13.0.92'
    names = list(read(RUN / 'accept/acceptance_F_official_20261007.json')['labels'])
    images = [PROJECT / 'train/images' / name for name in names]
    inputs = {str(p): sha(p) for p in images}
    started = time.perf_counter()
    result = {'environment': env, 'inputs': inputs, 'image_set': 'six prior acceptance examples from official training only',
              'cloud_connected': False, 'paid_gpu_yuan': 0, 'training_started': False, 'candidates': {}}
    write(out / 'started_20261009.json', result)
    try:
        for candidate in ('F_official', 'V_official'):
            pack = RUN / 'accept/packs' / candidate
            manifest = predict.load_pack(pack)
            batches = []
            for n in (1, 2):
                target = out / candidate / f'batch_reload{n}'
                predict.run(pack, images, target, batch=16)
                batches.append((read(target / 'submission.json'), scores(target)))
                gc.collect()
                torch.cuda.empty_cache()
            assert batches[0] == batches[1], 'Complete reloaded prediction differs'
            maximum_delta = 0.0
            singles_equal = True
            for index, image in enumerate(images):
                target = out / candidate / f'single_{index:02d}'
                predict.run(pack, [image], target, batch=1)
                single = scores(target)[image.name]
                batch = batches[0][1][image.name]
                delta = abs(float(single['candidate_score']) - float(batch['candidate_score']))
                maximum_delta = max(maximum_delta, delta)
                singles_equal &= int(single['prediction']) == int(batch['prediction'])
                gc.collect()
                torch.cuda.empty_cache()
            assert singles_equal, 'True single/list prediction labels differ; preserve failure and frozen threshold'
            for row in batches[0][1].values():
                expected = float(row['visual_score'])
                if candidate == 'F_official':
                    expected = (expected + float(row['yn_score'])) / 2
                assert float(row['candidate_score']) == expected
                assert int(row['prediction']) == int(expected >= float(manifest['config']['threshold']))
            result['candidates'][candidate] = {'pass': True, 'pack_sha256': manifest['pack_sha256'],
                'samples': len(images), 'complete_predict_reload_equal': True, 'single_list_labels_equal': singles_equal,
                'maximum_single_list_score_delta': maximum_delta, 'three_yn_plus_visual_formula_checked': candidate == 'F_official',
                'near_threshold_samples': [name for name, row in batches[0][1].items()
                    if abs(float(row['candidate_score']) - float(row['threshold'])) < 1e-4],
                'batch_option_note': 'unchanged predict --batch is receipt metadata; list length exercises actual detector chunks; visual chunks remain 8+8+5'}
            write(out / f'{candidate}_replay_20261009.json', result['candidates'][candidate])
        result['status'] = 'LOCAL_COMPLETE_PREDICT_REPLAY_PASSED'
        result['seconds'] = time.perf_counter() - started
        write(out / 'replay_receipt_20261009.json', result)
    except BaseException as exc:
        write(out / 'failed_20261009.json', {'error': repr(exc), 'partial': result,
             'seconds': time.perf_counter() - started, 'policy': 'preserve attempt; no batch/precision/threshold change'})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    run(parser.parse_args().out)
