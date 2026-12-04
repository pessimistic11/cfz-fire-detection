"""Local C1 engineering replay on the original 31 TRAINING images only."""
from pathlib import Path
import csv
import json
import os
import subprocess
import sys
import time

from scripts.competition_submission_20261014.toolkit_20261014 import read, sha, write, verify_package

PROJECT = Path(__file__).resolve().parents[2]
PACKAGE = Path('F:/AI/fire_project/dist/c1_combined_delivery_20261011/package_attempt3/c1_combined_20261011')
PYTHON = Path('F:/AI/fire_yolo/Scripts/python.exe')
REFERENCE = Path('F:/AI/fire_project/dist/c1_combined_delivery_20261011/acceptance_20261011/runs_attempt2/c1_list')
OUT = Path('F:/AI/fire_project/runs/competition_local_anchor_20261014/attempt1_20261014')


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    verify_package(PACKAGE)
    frozen = read(PACKAGE/'images31_20261011.json')
    paths = []
    for name in frozen['names']:
        p = PROJECT/'train/images'/name
        if sha(p) != frozen['sha256'][name]:
            raise ValueError('Training anchor bytes changed: '+name)
        paths.append(str(p.resolve()))
    write(OUT/'images31_absolute_20261014.json', paths)
    write(OUT/'pre_replay_binding_20261014.json', {'candidate': 'C1', 'training_images_only': True,
          'test_images_read': False, 'anchor_spec_sha256': sha(PACKAGE/'images31_20261011.json'),
          'combined_manifest_sha256': sha(PACKAGE/'combined_manifest_20261011.json'),
          'reference_csv_sha256': sha(REFERENCE/'predictions_20261011.csv'),
          'script_sha256': sha(__file__)})
    env = os.environ.copy()
    env.update(PYTHONPATH=str(PACKAGE/'code'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1')
    args = [str(PYTHON), '-m', 'scripts.c1_combined_delivery_20261011.run_c1', 'run',
            '--package', str(PACKAGE), '--images', str(OUT/'images31_absolute_20261014.json'),
            '--out', str(OUT/'replay')]
    start = time.perf_counter()
    with (OUT/'anchor_replay_20261014.log').open('x', encoding='utf8') as log:
        result = subprocess.run(args, env=env, cwd=str(OUT), stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        write(OUT/'local_anchor_failure_20261014.json', {'pass': False, 'exit_code': result.returncode,
              'formal_test_inference_started': False, 'log': str(OUT/'anchor_replay_20261014.log')})
        return result.returncode
    def table(path):
        with path.open(encoding='utf8', newline='') as f:
            rows = list(csv.DictReader(f))
        if len(rows) != 31 or len({r['file_name'] for r in rows}) != 31:
            raise ValueError('Anchor membership')
        return {r['file_name']: r for r in rows}
    actual, expected = table(OUT/'replay/predictions_20261011.csv'), table(REFERENCE/'predictions_20261011.csv')
    if set(actual) != set(expected):
        raise ValueError('Reference membership')
    differences = []
    for name in frozen['names']:
        a, b = actual[name], expected[name]
        differences.append({'file_name': name, 'c1_score_abs_difference': abs(float(a['c1_score'])-float(b['c1_score'])),
                            'label_changed': a['label'] != b['label'],
                            'old_branch_abs_difference': abs(float(a['old_visual_score'])-float(b['old_visual_score'])),
                            'external_branch_abs_difference': abs(float(a['ext_visual_score'])-float(b['ext_visual_score']))})
    receipt = {'scope': 'competition_local_training_anchor_20261014', 'candidate': 'C1',
               'anchor_images': 31, 'anchor_label_changes': sum(r['label_changed'] for r in differences),
               'max_c1_score_abs_difference': max(r['c1_score_abs_difference'] for r in differences),
               'exact_c1_score_images': sum(r['c1_score_abs_difference'] == 0 for r in differences),
               'wall_seconds': time.perf_counter()-start, 'rows': differences,
               'reference_csv_sha256': sha(REFERENCE/'predictions_20261011.csv'),
               'local_prediction_csv_sha256': sha(OUT/'replay/predictions_20261011.csv'),
               'formal_test_inference_started': False, 'cloud_connected': False,
               'review_decision': 'PENDING_LOCAL_PLATFORM_REVIEW',
               'boundary': '31 training anchors only; does not prove arbitrary-hardware equivalence or test-set accuracy'}
    write(OUT/'local_anchor_comparison_20261014.json', receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k != 'rows'}, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
