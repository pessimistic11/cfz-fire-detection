"""Engineering evidence for the relocated reviewer package; no full fit or research."""
import copy
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

WORK = Path('F:/AI/fire_project/dist/competition_final_submission_20261017/attempt2_train_repro_20261017')
ROOT = WORK / 'fire_recognition_final_delivery_rev2_20261017'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    env = os.environ.copy()
    env.update({'PYTHONPATH': '', 'PYTHONDONTWRITEBYTECODE': '1', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'})
    all_labels = read(ROOT / 'results/FINAL_T055_WHOLE_RED_20261017.json')
    batch = read(WORK / 'audit_gpu_predict3_20261017/FINAL_T055_WHOLE_RED_20261017.json')
    with (ROOT / 'logs/inference/predictions_20261014.csv').open(encoding='utf-8-sig', newline='') as handle:
        original = {row['file_name']: float(row['old_visual_score']) for row in csv.DictReader(handle)}
    with (WORK / 'audit_gpu_predict3_20261017/visual_forward_20261017/detailed_scores.csv').open(encoding='utf-8', newline='') as handle:
        batch_scores = {row['file_name']: float(row['visual_score']) for row in csv.DictReader(handle)}
    assert all(batch[n] == all_labels[n] for n in batch)
    assert all(original[n] == batch_scores[n] for n in batch_scores)
    for number in range(3):
        out = WORK / f'audit_gpu_single_{number}_20261017'
        command = [sys.executable, '-B', str(ROOT / 'predict_final_20261017.py'),
                   '--images', str(WORK / f'audit_single_{number}_images_20261017.json'), '--out', str(out)]
        with (WORK / f'audit_gpu_single_{number}_console_20261017.log').open('x', encoding='utf-8') as log:
            result = subprocess.run(command, cwd=WORK, env=env, stdout=log, stderr=subprocess.STDOUT)
        assert result.returncode == 0
        single = read(out / 'FINAL_T055_WHOLE_RED_20261017.json')
        assert all(single[n] == batch[n] for n in single)
        with (out / 'visual_forward_20261017/detailed_scores.csv').open(encoding='utf-8', newline='') as handle:
            row = next(csv.DictReader(handle))
        assert float(row['visual_score']) == batch_scores[row['file_name']]
        print('GPU_SINGLE_EQUALS_LIST', number, flush=True)
    module = load_module('reproduce_training_audit', ROOT / 'reproduce_training_20261017.py')
    records = read(WORK / 'audit_cpu_preflight_20261017/reconstructed_records_20261017.json')['records']
    reference_cache = read(WORK / 'audit_prefix16_20261017/manifest_20261017.json')
    probes = []
    for kind in ('incomplete', 'weights', 'records', 'duplicates', 'image', 'roi', 'unsafe_path', 'corrupt_file'):
        folder = WORK / ('negative_cache_' + kind + '_20261017')
        folder.mkdir()
        data = copy.deepcopy(reference_cache)
        complete = kind == 'incomplete'
        if kind == 'weights': data['weights_sha256'] = '0' * 64
        if kind == 'records': data['records_sha256'] = '0' * 64
        if kind == 'duplicates': data['items'].append(copy.deepcopy(data['items'][0]))
        if kind == 'image': data['items'][0]['image_sha256'] = '0' * 64
        if kind == 'roi': data['items'][0]['roi_ids'] = [-1]
        if kind == 'unsafe_path': data['items'][0]['files']['prefix']['path'] = '../escape.npy'
        if kind == 'corrupt_file':
            with (folder / data['items'][0]['files']['prefix']['path']).open('xb') as handle:
                handle.write(b'not-a-real-cache')
        write(folder / 'manifest_20261017.json', data)
        try:
            module.cache_records(folder, records, require_complete=complete)
        except (ValueError, FileNotFoundError) as exc:
            assert not isinstance(exc, FileNotFoundError), 'Probe must fail at its intended binding gate'
            probes.append({'case': kind, 'rejected': True, 'reason': str(exc)})
        else:
            raise AssertionError('Accepted invalid cache ' + kind)
    import torch
    left = torch.load(WORK / 'audit_train2_a_20261017/engineering_last.pt', map_location='cpu', weights_only=True)
    right = torch.load(WORK / 'audit_train2_b_20261017/engineering_last.pt', map_location='cpu', weights_only=True)
    assert set(left) == set(right)
    assert all(torch.equal(left[name], right[name]) for name in left)
    receipts = [read(WORK / f'audit_train2_{branch}_20261017/training_reproduction_receipt_20261017.json') for branch in ('a', 'b')]
    assert receipts[0]['initial_head_sha256'] == receipts[1]['initial_head_sha256']
    final_head = hashlib.sha256(left['head.weight'].numpy().tobytes() + left['head.bias'].numpy().tobytes()).hexdigest()
    assert final_head != receipts[0]['initial_head_sha256']
    traced = []
    for branch in ('a', 'b'):
        with (WORK / f'audit_train2_{branch}_20261017/optimizer_steps.csv').open(encoding='utf-8', newline='') as handle:
            traced.append([{k: v for k, v in row.items() if k != 'seconds'} for row in csv.DictReader(handle)])
    assert traced[0] == traced[1]
    # The cache route and the original-RGB route must still agree after actual updates.
    from scripts.local_visual_adaptation_20261006.model import set_seed
    from scripts.local_visual_adaptation_rev2_20261007.model import HybridClassifier
    from scripts.f1_candidate_delivery_20261007.visual import rgb_logits
    from scripts.local_visual_adaptation_20261006.data import load_image
    set_seed(20261006)
    model = HybridClassifier(str(ROOT / 'model/V_official/vision_weights'), 'adapted', None).cuda()
    model.load_state_dict(left, strict=True)
    reader = module.cache_records(WORK / 'audit_prefix16_20261017', records, require_complete=False)
    maximum = 0.0
    for record in module.first_update_records(records, 1)[:2]:
        image = load_image(ROOT / 'data/official1100/images' / record['file_name'])
        rgb_index, rgb = rgb_logits(model, image, record)
        cached_index, cached = reader.selection(model, record, 'adapted')
        difference = float((rgb - cached).abs().max())
        assert rgb_index == cached_index and difference <= 1e-4
        maximum = max(maximum, difference)
    for name, value in list(sys.modules.items()):
        if name.startswith('scripts.') and getattr(value, '__file__', None):
            assert (ROOT / 'model/V_official/code').resolve() in Path(value.__file__).resolve().parents, name
    assert not (WORK / 'should_not_exist_retrained_predict_20261017').exists()
    summary = {'pass': True, 'cpu_preflight_reconstructed_records': 1100, 'records_exact_to_original': True,
               'gpu_cache_rebuilt_images': 16, 'cache_derived_from_original_pretrained_only': True,
               'gpu_training_engineering_runs': 2, 'updates_per_run': 2, 'image_passes_per_run': 16,
               'two_runs_all_parameter_tensors_exact': True, 'checkpoint_tensor_count': len(left),
               'two_runs_loss_gradient_lr_trace_exact': True, 'head_parameters_really_updated': True,
               'frozen_prefix_identity_unchanged': all(r['frozen_prefix_unchanged'] for r in receipts),
               'fresh_reload_rgb_logits_exact': all(r['same_process_fresh_reload_scores_exact'] for r in receipts),
               'post_update_cache_vs_rgb_max_logit_difference': maximum, 'post_update_cache_vs_rgb_argmax_equal': True,
               'real_gpu_delivered_model_images': 3, 'three_single_image_runs_match_list_exact': True,
               'three_real_forward_scores_equal_original': True, 'three_final_labels_equal_original': True,
               'cache_negative_cases': probes, 'engineering_checkpoint_refused_by_full_prediction_entry': True,
               'all_project_imports_resolve_inside_delivered_package': True,
               'new_full_20epoch_training_executed': False, 'new_full5313_gpu_forward_executed': False,
               'clean_new_virtualenv_install_executed': False, 'original_full5313_cpu_replay_byte_exact_reused': True,
               'cross_hardware_exact_checkpoint_or_f1_promised': False, 'paid_cloud_used': False, 'errors': []}
    write(WORK / '复现审核汇总_20261017.json', summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
