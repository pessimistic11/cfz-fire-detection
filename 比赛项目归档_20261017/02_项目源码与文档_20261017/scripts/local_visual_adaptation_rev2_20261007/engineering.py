"""Real multi-source probes, RGB/cache paired updates, and measured cost components."""
import argparse
import math
import subprocess
import sys
import time
from pathlib import Path
import torch
from scripts.local_visual_adaptation_20261006.data import prepare
from .common import (CONTRACT, read, write, sha, shared_binding, validate_prepared,
                     package_sources, environment, runtime_lock, validate_runtime_lock, load_image)
from .model import HybridClassifier, set_seed, validate_gradients
from .cache import extract, CacheReader
from .train import optimizer, update, rgb_logits, checked_image


def probe_records(manifest, count=20):
    if count < 20:
        raise ValueError('At least 20 real multi-source engineering images required')
    selected = []
    for fold in range(5):
        available = [record for record in manifest['records'] if record['fold'] == fold]
        if fold == 0:
            selected.extend(available[:4])
        else:
            selected.extend([record for record in available if record['label'] == 0][:2])
            selected.extend([record for record in available if record['label'] == 1][:2])
    chosen = {record['file_name'] for record in selected}
    selected += [record for record in manifest['records'] if record['file_name'] not in chosen][:max(0, count - len(selected))]
    return selected


def max_parameter_difference(first, second):
    return max(float((value.detach() - second.state_dict()[key]).abs().max()) for key, value in first.state_dict().items())


def run(project, weights, out, probe_count=20, initial=None):
    out = Path(out)
    if out.exists():
        raise FileExistsError('Preserve engineering attempt; use another dated attempt')
    out.mkdir(parents=True)
    started = time.perf_counter()
    prepared = out / 'prepared'
    try:
        check = subprocess.run([sys.executable, '-m', 'pip', 'check'], capture_output=True, text=True)
        write(out / 'pip_check_20261007.json', {'exit_code': check.returncode, 'stdout': check.stdout, 'stderr': check.stderr})
        if check.returncode != 0:
            raise RuntimeError('pip check failed')
        env = environment()
        write(out / 'environment_20261007.json', env)
        write(out / 'source_snapshot_20261007.json', package_sources())
        prepare(Path(project), Path(weights), prepared)
        manifest = validate_prepared(prepared)
        records = probe_records(manifest, probe_count)
        write(out / 'probe_names_20261007.json', [record['file_name'] for record in records])
        cache_root = out / 'cache_probes'
        cache_start = time.perf_counter()
        extract(project, weights, prepared, cache_root, [record['file_name'] for record in records], initial)
        cache_seconds = time.perf_counter() - cache_start
        cache = CacheReader(cache_root, prepared, weights, initial)
        members = {record['file_name'] for record in records}
        # Engineering synthetic membership is explicitly local scope; official formal tasks
        # remain unchanged and no probe weight ever enters a final model.
        receipts = []
        for arm in ('frozen', 'adapted'):
            print('engineering', arm, 'RGB/cache scoring', flush=True)
            set_seed(CONTRACT['seed'])
            torch.cuda.reset_peak_memory_stats()
            model = HybridClassifier(str(weights), arm, initial).cuda()
            arm_lock = runtime_lock(model)
            validate_runtime_lock(arm_lock, arm)
            prefix_initial = model.prefix_identity()
            if prefix_initial != cache.manifest['prefix_parameter_sha256']:
                raise ValueError('Engineering prefix identity')
            max_logit_diff = 0.
            rgb_times = []
            for record in records:
                image = checked_image(project, record)
                begin = time.perf_counter()
                picked, raw = rgb_logits(model, image, record)
                rgb_times.append({'file_name': record['file_name'], 'positive': bool(record['label']), 'seconds': time.perf_counter() - begin})
                other, cached = cache.selection(model, record, arm)
                difference = float((cached - raw).abs().max())
                max_logit_diff = max(max_logit_diff, difference)
                if picked != other or difference > CONTRACT['max_selection_logit_diff']:
                    raise ValueError('Engineering selection route differs')
            # Two effective updates compare the original RGB algorithm with the hybrid.
            reference = HybridClassifier(str(weights), arm, initial).cuda()
            reference.load_state_dict(model.state_dict())
            opt, reference_opt = optimizer(model), optimizer(reference)
            paired = []
            for begin in (0, 8):
                group = records[begin:begin + 8]
                hybrid_loss, _, hybrid_routes = update(model, opt, group, 1, arm, project, cache, members)
                raw_loss, _, raw_routes = update(reference, reference_opt, group, 1, arm, project, cache, members, raw=True)
                difference = max_parameter_difference(model, reference)
                if (hybrid_routes != raw_routes or difference > CONTRACT['max_paired_parameter_diff']
                        or abs(hybrid_loss - raw_loss) > CONTRACT['max_paired_loss_diff']):
                    raise ValueError('Paired RGB/cache optimizer update differs')
                paired.append({'loss_difference': abs(hybrid_loss - raw_loss), 'parameter_max_difference': difference, 'route_equal': True})
            if model.prefix_identity() != prefix_initial:
                raise ValueError('Frozen prefix changed during updates')
            # Test a raw-RGB reload after actual updates, and recheck cached selection.
            checkpoint = out / f'engineering_{arm}_reload.pt'
            torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, checkpoint)
            probe = records[0]
            image = checked_image(project, probe)
            _, before = rgb_logits(model, image, probe)
            reference.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
            _, after = rgb_logits(reference, image, probe)
            if not torch.equal(before, after):
                raise ValueError('Engineering updated RGB reload mismatch')
            post_update_diff = 0.
            for record in records:
                image = checked_image(project, record)
                picked, raw = rgb_logits(model, image, record)
                other, cached = cache.selection(model, record, arm)
                difference = float((raw - cached).abs().max())
                post_update_diff = max(post_update_diff, difference)
                if other != picked or difference > CONTRACT['max_selection_logit_diff']:
                    raise ValueError('Post-update selection route mismatch')
            del reference, reference_opt
            torch.cuda.empty_cache()
            # Time three real-image groups, including positive and negative profiles.
            profiling = []
            timings = []
            for begin in range(0, len(records), 8):
                group = records[begin:begin + 8]
                torch.cuda.synchronize()
                tick = time.perf_counter()
                loss, norm, _ = update(model, opt, group, 2, arm, project, cache, members, profile=profiling)
                torch.cuda.synchronize()
                timings.append({'images': len(group), 'positives': sum(record['label'] for record in group), 'seconds': time.perf_counter() - tick, 'loss': loss, 'grad_norm': norm, 'note': 'Real distinct images; OS page cache may be warm, not a hardware cold-disk guarantee'})
            validate_gradients(model, arm)
            positive = [row for row in profiling if row['positive']]
            negative = [row for row in profiling if not row['positive']]
            component = lambda rows, key: sum(row[key] for row in rows) / len(rows) if rows else None
            receipts.append({'arm': arm, 'probe_count': len(records), 'probe_positives': len(positive), 'probe_negatives': len(negative), 'max_selection_logit_diff': max_logit_diff, 'post_update_selection_logit_diff': post_update_diff, 'peak_memory_bytes': {'allocated': torch.cuda.max_memory_allocated(), 'reserved': torch.cuda.max_memory_reserved()}, 'runtime_lock': arm_lock, 'paired_updates': paired, 'reload_equal': True, 'training_update_groups': timings, 'image_component_timings': profiling, 'positive_mean_gradient_and_roi_seconds': component(positive, 'gradient_and_roi_seconds'), 'negative_mean_gradient_seconds': component(negative, 'gradient_and_roi_seconds'), 'positive_mean_selection_seconds': component(positive, 'selection_compute_transfer_seconds'), 'negative_mean_selection_seconds': component(negative, 'selection_compute_transfer_seconds'), 'rgb_score_times': rgb_times, 'engineered_optimizer_updates': 2 + len(timings), 'engineering_checkpoint_sha256': sha(checkpoint), 'checkpoint_eligible_for_formal': False, 'frozen_prefix_unchanged': model.prefix_identity() == prefix_initial, 'trainable_parameters': validate_gradients(model, arm)})
            del model, opt
            torch.cuda.empty_cache()
        if package_sources() != read(out / 'source_snapshot_20261007.json') or environment() != env:
            raise ValueError('Source/environment changed while engineering ran')
        # A receipt is an engineering proof, never a formal-fit authorization.
        binding = {key: value for key, value in shared_binding(prepared, weights, cache_root, out / 'source_snapshot_20261007.json', initial).items() if key not in ('execution_seal_path', 'execution_seal_sha256')}
        data = {'pass': True, 'scope': 'LOCAL_ENGINEERING_ONLY', 'formal_fits': 0, 'binding': binding, 'probe_count': len(records), 'cache_extract_seconds': cache_seconds, 'cache_bytes': sum(info['bytes'] for item in cache.manifest['items'] for info in item['files'].values()), 'arms': receipts, 'seconds': time.perf_counter() - started, 'notes': ['Distinct multi-source probes verify engineering, not model F1.', 'Full-cache extraction and formal paid tasks are not dispatched.', 'ETA must use formal per-task class counts, cold/hot I/O, RGB independent acceptance and recovery, not the uniform probe label fraction.', 'Peak memory is arm-scoped on this 8GB laptop GPU; a 24GB cloud envelope must re-measure instead of inheriting it.']}
        write(out / 'receipt_20261007.json', data)
        print('REV2_ENGINEERING_PASS', {'seconds': data['seconds'], 'probes': len(records)}, flush=True)
        return data
    except BaseException as exc:
        write(out / 'failure_20261007.json', {'pass': False, 'scope': 'LOCAL_ENGINEERING_ONLY', 'formal_fits': 0,
                                              'stop_code': 'ENGINEERING_STOP', 'error': repr(exc), 'seconds': time.perf_counter() - started})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('project', 'weights', 'out'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--probe-count', type=int, default=20)
    parser.add_argument('--initial-model')
    args = parser.parse_args()
    run(args.project, args.weights, args.out, args.probe_count, args.initial_model)
