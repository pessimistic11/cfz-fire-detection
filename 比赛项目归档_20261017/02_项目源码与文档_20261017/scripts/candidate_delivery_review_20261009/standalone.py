"""Replay frozen pack code from outside the repository; independent refusal probes."""
import argparse
import os
import subprocess
import sys
from pathlib import Path
from .audit import PROJECT, RUN, read, sha, write


def run(out, reference):
    from scripts.f1_candidate_delivery_20261007 import predict, common
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    names = list(read(RUN / 'accept/acceptance_F_official_20261007.json')['labels'])
    images = [str(PROJECT / 'train/images' / name) for name in names]
    images_path = out / 'image_request_20261009.json'
    write(images_path, images)
    wd = out / 'isolated_working'
    wd.mkdir()
    environment = dict(os.environ)
    environment['HF_HUB_OFFLINE'] = '1'
    environment['TRANSFORMERS_OFFLINE'] = '1'
    results = {}
    for candidate in ('F_official', 'V_official'):
        pack = RUN / 'accept/packs' / candidate
        environment['PYTHONPATH'] = str(pack / 'code')
        code = ('from pathlib import Path; import scripts.f1_candidate_delivery_20261007.predict as p; '
                'print(Path(p.__file__).resolve()); assert Path(p.__file__).resolve().is_relative_to(Path(' + repr(str(pack / 'code')) + ').resolve())')
        probe = subprocess.run([sys.executable, '-c', code], cwd=wd, env=environment,
                               check=True, capture_output=True, text=True)
        target = out / candidate
        with (out / f'{candidate}_standalone_20261009.log').open('x', encoding='utf8') as log:
            status = subprocess.run([sys.executable, '-m', 'scripts.f1_candidate_delivery_20261007.predict',
                 '--pack', str(pack), '--images', str(images_path), '--out', str(target), '--batch', '16'],
                 cwd=wd, env=environment, stdout=log, stderr=subprocess.STDOUT).returncode
        assert status == 0, f'Standalone prediction failed: {candidate}; preserve the log'
        document = read(target / 'submission.json')
        assert document == read(Path(reference) / candidate / 'batch_reload1/submission.json')
        predict.validate_submission(document, names)
        bad_documents = {'missing': dict(list(document.items())[1:]), 'extra': dict(document, extra_jpg=0)}
        for key, value in (('bool', True), ('float', 1.0), ('string', '1'), ('out_of_range', 2)):
            modified = dict(document)
            modified[names[0]] = value
            bad_documents[key] = modified
        refused = []
        for key, bad in bad_documents.items():
            try:
                predict.validate_submission(bad, names)
            except common.InputError:
                refused.append(key)
            else:
                raise AssertionError('Invalid submission was accepted: ' + key)
        duplicate = out / f'{candidate}_duplicate_probe_20261009.json'
        duplicate.write_text('{"a.jpg":0,"a.jpg":1}', encoding='utf8')
        try:
            common.read(duplicate)
        except common.InputError:
            refused.append('duplicate_serialized_key')
        else:
            raise AssertionError('Duplicate serialized JSON keys accepted')
        results[candidate] = {'pass': True, 'actual_module': probe.stdout.strip(),
              'pack_sha256': predict.load_pack(pack)['pack_sha256'],
              'samples': len(names), 'standalone_labels_equal': True,
              'independently_refused': refused, 'predict_run_receipt_sha256': sha(target / 'run_receipt.json')}
    write(out / 'standalone_receipt_20261009.json', {'status': 'OFFLINE_PACK_CODE_STANDALONE_REPLAY_PASSED',
            'candidates': results, 'training_started': False, 'cloud_connected': False, 'paid_gpu_yuan': 0,
            'limits': 'Six official training examples; offline flags force local weights. Package dependencies remain installed runtime requirements. No official test data or near-threshold sample coverage claimed.'})
    print('OFFLINE_PACK_CODE_STANDALONE_REPLAY_PASSED')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--reference', required=True)
    a = p.parse_args()
    run(a.out, a.reference)
