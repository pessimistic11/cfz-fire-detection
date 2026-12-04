"""prepare: the production ALL-membership prepared manifest (FINAL_VISUAL + three YN seeds).

Rebuilds the 1100 official records (views, ROIs, image SHAs) from the official sources,
re-derives the P3 YOLO box labels into this attempt and requires byte equality with the
archived P3 label hashes, then writes four excluded=[] tasks. No test image is read.
"""
import argparse
import csv
import json
import math
from pathlib import Path

from .common import (CACHE_SHAPES, CONTRACT, FROZEN, GATE_F1, SCOPE, TASKS, VISUAL_TASK,
                     InputError, check_sha, guarded, now_utc, object_sha, read, require, review_inputs,
                     sha, sources, write)
from scripts.local_visual_adaptation_20261006.data import load_image, roi, task_members, views


def _derive_yolo_line(bbox, width, height):
    """The single P3 derivation policy: intersect-clip, then a normalized txt line."""
    x, y, w, h = (float(value) for value in bbox)
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(width), x + w), min(float(height), y + h)
    overshoot = max(0.0, -x, -y, x + w - float(width), y + h - float(height))
    if x2 <= x1 or y2 <= y1:
        return None, 'degenerate', overshoot
    cx, cy = (x1 + x2) / 2.0 / width, (y1 + y2) / 2.0 / height
    nw, nh = (x2 - x1) / width, (y2 - y1) / height
    policy = 'intersection_clip' if overshoot > 1e-9 else ('epsilon_clip' if overshoot > 0.0 else 'exact')
    return f'0 {cx:.9f} {cy:.9f} {nw:.9f} {nh:.9f}', policy, overshoot


def validate_qualification(receipt_path):
    check_sha(receipt_path, FROZEN['statistics_receipt_sha256'], 'Statistics receipt')
    receipt = read(receipt_path)
    for key in ('pass_', 'gate_pass', 'no_input_changes', 'source_label_coverage_pass',
                'score_and_threshold_recomputation_pass', 'no_training_or_gpu'):
        if receipt.get(key) is not True:
            raise InputError('Qualification receipt not clean: ' + key)
    if receipt.get('scope', '').find('Independent local CPU statistical review') < 0:
        raise InputError('Qualification receipt scope')
    return receipt


def validate_review_inputs(statistics_dir, predictions_csv=None, role_scores=None):
    """Qualification receipt plus the frozen five-Eo pool files, located by SHA."""
    paths = review_inputs(statistics_dir, predictions_csv, role_scores)
    check_sha(paths['statistics_receipt'], FROZEN['statistics_receipt_sha256'], 'Statistics receipt')
    return paths


def build_records(project):
    project = Path(project)
    labels = json.loads((project / 'train/train_image.json').read_text(encoding='utf-8'))
    coco = json.loads((project / 'train/train_coco.json').read_text(encoding='utf-8'))
    with (project / 'data/n3_20260820/official1100_grouped_folds.csv').open(encoding='utf-8') as handle:
        split = list(csv.DictReader(handle))
    check_sha(project / 'data/n3_20260820/official1100_grouped_folds.csv', FROZEN['official_folds_csv_sha256'], 'Official folds CSV')
    image_by_name = {row['file_name']: row for row in coco['images']}
    annotations = {row['id']: [] for row in coco['images']}
    for item in coco['annotations']:
        if item['category_id'] != 0 or item.get('iscrowd', 0):
            raise InputError('Unexpected official annotation contract')
        annotations[item['image_id']].append(item)
    if not (len(split) == len(labels) == len(image_by_name) == 1100 and sum(labels.values()) == 864
            and len(coco['annotations']) == 1445):
        raise InputError('Official source counts')
    records, clipping = [], []
    for row in split:
        name = row['file_name']
        path = project / 'train/images' / name
        if sha(path) != row['sha256']:
            raise InputError('Image SHA: ' + name)
        image = load_image(path)
        width, height = image.size
        meta = image_by_name[name]
        if (width, height) != (meta['width'], meta['height']):
            raise InputError('COCO orientation/dimensions: ' + name)
        boxes = sorted(annotations[meta['id']], key=lambda item: item['id'])
        if bool(boxes) != bool(labels[name]) or int(row['label']) != labels[name]:
            raise InputError('Image label/box mapping: ' + name)
        rois = []
        for item in boxes:
            x, y, w, h = item['bbox']
            xx, yy = max(0, x), max(0, y)
            right, bottom = min(width, x + w), min(height, y + h)
            if w <= 0 or h <= 0 or right <= xx or bottom <= yy:
                raise InputError('Empty official box intersection: ' + name)
            clipped = [xx, yy, right - xx, bottom - yy]
            excess = max(0, -x, -y, x + w - width, y + h - height)
            if excess:
                clipping.append({'file_name': name, 'annotation_id': item['id'], 'original': item['bbox'],
                                 'intersection': clipped, 'excess_pixels': excess,
                                 'kind': 'real' if excess > 1e-9 else 'floating_point'})
            rois.append({'annotation_id': item['id'], 'official_bbox': item['bbox'],
                         'intersection_bbox': clipped, 'crop': roi(clipped, width, height)})
        records.append({'file_name': name, 'label': labels[name], 'fold': int(row['fold']),
                        'source_family': row['source_family'], 'width': width, 'height': height,
                        'sha256': row['sha256'], 'views': views(width, height), 'rois': rois})
    if sum(item['kind'] == 'real' for item in clipping) != 4:
        raise InputError('Real official box overshoot count')
    return records, clipping


def build_yn_labels(prepared_out, records, coco, p3_labels, *, expected_boxes=1445, expected_empty=236):
    """Derive the P3 detector labels in this attempt and require archived byte equality."""
    p3_labels = Path(p3_labels)
    archived = read(p3_labels / 'labels_sha256.json')
    labels_dir = Path(prepared_out) / 'yn_labels'
    labels_dir.mkdir(parents=True, exist_ok=True)
    annotations = {row['id']: [] for row in coco['images']}
    for item in coco['annotations']:
        annotations[item['image_id']].append(item)
    image_by_name = {row['file_name']: row for row in coco['images']}
    label_sha, degenerate, empty, boxes = {}, [], 0, 0
    for record in records:
        lines = []
        for item in sorted(annotations[image_by_name[record['file_name']]['id']], key=lambda row: row['id']):
            line, policy, _ = _derive_yolo_line(item['bbox'], record['width'], record['height'])
            if policy == 'degenerate':
                degenerate.append({'file_name': record['file_name'], 'annotation_id': item['id']})
                continue
            lines.append(line)
            boxes += 1
        if not lines:
            empty += 1
        target = labels_dir / (Path(record['file_name']).stem + '.txt')
        # Bytes, not text mode: the derived labels must stay byte-equal to the archived
        # P3 labels, which were written with LF on the cloud host.
        with target.open('xb') as handle:
            handle.write(('\n'.join(lines) + ('\n' if lines else '')).encode('utf-8'))
        label_sha[target.name] = sha(target)
    if degenerate:
        raise InputError('Degenerate P3 derived boxes: ' + str(degenerate[:3]))
    if sorted(label_sha) != sorted(archived) or any(label_sha[name] != archived[name] for name in archived):
        raise InputError('P3 label byte equality failed; conversion policy changed')
    if boxes != expected_boxes or empty != expected_empty:
        raise InputError('P3 label counts: boxes=%d empty=%d' % (boxes, empty))
    write(Path(prepared_out) / 'yn_labels_sha256.json', label_sha)
    return {'count': len(label_sha), 'boxes': boxes, 'empty_label_files': empty,
            'p3_labels_manifest_sha256': sha(p3_labels / 'labels_sha256.json'),
            'p3_members_manifest_sha256': sha(p3_labels / 'members_sha256.json'),
            'byte_equal_to_p3': True}


def run(project, weights, yolo_initial, p3_labels, statistics_dir, out, reference_prepared=None,
        predictions_csv=None, role_scores=None):
    out = Path(guarded(out))
    if out.exists():
        raise InputError('Preserve the existing production preparation: ' + str(out))
    validate_qualification(Path(statistics_dir) / 'statistics_receipt_20261007.json')
    paths = validate_review_inputs(statistics_dir, predictions_csv, role_scores)
    check_sha(yolo_initial, FROZEN['yolo11n_sha256'], 'yolo11n.pt')
    weights = Path(weights)
    project = Path(project)
    records, clipping = build_records(project)
    if reference_prepared:
        reference = read(Path(reference_prepared) / 'data_manifest.json')
        if json.dumps(reference['records'], sort_keys=True) != json.dumps(records, sort_keys=True):
            raise InputError('Recomputed records differ from the recovered rev2 prepared manifest')
    coco = json.loads((project / 'train/train_coco.json').read_text(encoding='utf-8'))
    out.mkdir(parents=True)
    yn = build_yn_labels(out, records, coco, p3_labels)
    names = [record['file_name'] for record in records]
    rois_total = sum(len(record['rois']) for record in records)
    tasks = [{'task': VISUAL_TASK, 'excluded_folds': [], 'train_members': names, 'n_train': len(names),
              'n_train_rois': rois_total, 'updates': math.ceil(len(names) / CONTRACT['microbatch']) * CONTRACT['epochs']}]
    for seed in CONTRACT['yn_seeds']:
        members = sorted(names)
        tasks.append({'task': f'FINAL_YN_seed{seed}', 'excluded_folds': [], 'train_members': members,
                      'n_train': len(members), 'seed': seed, 'epochs': CONTRACT['yn_epochs']})
    inputs = {
        'official_train_image_json': project / 'train/train_image.json',
        'official_train_coco_json': project / 'train/train_coco.json',
        'official_folds_csv': project / 'data/n3_20260820/official1100_grouped_folds.csv',
        'vision_weights_config': weights / 'config.json',
        'vision_weights_model': weights / 'model.safetensors',
        'yolo11n_pt': Path(yolo_initial),
        'p3_labels_sha256': Path(p3_labels) / 'labels_sha256.json',
        'p3_members_sha256': Path(p3_labels) / 'members_sha256.json',
        'statistics_receipt': paths['statistics_receipt'],
        'predictions_csv': paths['predictions_csv'],
        'role_scores': paths['role_scores'],
        'independent_thresholds': paths['independent_thresholds'],
        'protocol_config': Path('configs/f1_candidate_delivery_20261007/protocol.json'),
    }
    dependencies, logical = {}, {}
    for name, path in inputs.items():
        path = Path(path)
        if not path.is_file():
            raise InputError('Missing production input: ' + str(path))
        dependencies[str(path.resolve())] = sha(path)
        logical[name] = {'path': str(path.resolve()), 'sha256': dependencies[str(path.resolve())],
                         'bytes': path.stat().st_size}
    manifest = {'schema_version': 1, 'scope': SCOPE + '_prepared', 'records': records, 'tasks': tasks,
                'dependencies': dependencies, 'logical_dependencies': logical,
                'views_total': 1100 * CONTRACT['views'], 'official_rois': rois_total,
                'official_box_clipping': clipping, 'yn_labels': yn,
                'qualification': {'statistics_receipt_sha256': FROZEN['statistics_receipt_sha256'],
                                  'statistics_gate_f1_min': GATE_F1, 'official_members': 1100,
                                  'review': 'reports/metric_advancement/rev2全量结果独立复审与候选资格核定_20261007.md'},
                'formal_training_started': False, 'prepared_at_utc': now_utc(),
                'reference_prepared_checked': bool(reference_prepared)}
    write(out / 'data_manifest.json', manifest)
    receipt = {'schema_version': 1, 'scope': SCOPE + '_prepare', 'pass': True, 'out': str(out.resolve()),
               'manifest_sha256': sha(out / 'data_manifest.json'), 'n_records': len(records),
               'n_positive': sum(record['label'] for record in records), 'tasks': [task['task'] for task in tasks],
               'yn_labels': yn, 'logical_dependencies': logical, 'sources_sha256': object_sha(sources()),
               'formal_training_started': False, 'finished_at_utc': now_utc()}
    write(out / 'prepare_receipt_20261007.json', receipt)
    print(json.dumps({'PREPARED': True, 'manifest_sha256': receipt['manifest_sha256'],
                      'tasks': receipt['tasks'], 'yn_byte_equal_to_p3': True}, ensure_ascii=False))
    return receipt


def main():
    parser = argparse.ArgumentParser()
    for key in ('project', 'weights', 'yolo-initial', 'p3-labels', 'statistics-dir', 'out'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--reference-prepared')
    parser.add_argument('--predictions-csv', help='Five-branch predictions CSV (default: frozen review path)')
    parser.add_argument('--role-scores', help='Five-Eo role scores JSON (default: frozen review path)')
    args = parser.parse_args()
    run(args.project, args.weights, args.yolo_initial, args.p3_labels, args.statistics_dir,
        args.out, args.reference_prepared, args.predictions_csv, args.role_scores)


if __name__ == '__main__':
    main()
