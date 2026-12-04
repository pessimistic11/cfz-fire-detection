"""Audit explicitly provided author train files without touching its test split.

Outputs are preparation/review materials, never a released training allowlist.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import time
from importlib.metadata import version
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image
from threadpoolctl import threadpool_limits

from scripts.external_data_audit_20261007.run import (
    IMAGE_SUFFIXES, components, parse_labels, safe_path, sha, verify_sources,
)
from .crop import CropCandidateIndex, crop_hashes, phash_image


PROJECT = Path(__file__).resolve().parents[2]
SOURCES = Path('F:/AI/fire_project/datasets/dfire_audit_20261007/sources/author_source_receipt_20261007.json')
REFERENCES = [
    ('official', PROJECT / 'data/n3_20260820/official1100_grouped_folds.csv', 1100,
     '30b9510b4b0f81cf6a1bcdbf41cdc71374090a78d6965c4cbc24c0c7e6b3a55d'),
    ('dfs_prior_train', PROJECT / 'data/dfs_reliability_20260829/manifests/dfs_negative_train_allowlist.csv', 786,
     'a54df1b220511fe8acf51c1feb4ca817ed8cdafb0b07371f90f4df6611f3d953'),
    ('indoor_v2_prior_train', Path('F:/AI/fire_project/datasets/indoor_v2_20260810/train/manifest.csv'), 3210,
     '026776f41fcae0fa156255dc36c18f3f558da2ce4d930127ae41d3bc5a10c5c0'),
]


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)


def write_csv(path, rows, fields):
    with Path(path).open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def reference_rows(rows, kind, expected_count=None):
    if not rows or expected_count is not None and len(rows) != expected_count:
        raise ValueError('Missing or incomplete reference: ' + kind)
    if len({row['file_name'].casefold() for row in rows}) != len(rows):
        raise ValueError('Duplicate reference members: ' + kind)
    for row in rows:
        if not re.fullmatch('[0-9a-f]{64}', row['sha256']) or not re.fullmatch('[0-9a-fA-F]{16}', row['phash64']):
            raise ValueError('Invalid reference hash: ' + kind)
        if kind != 'official' and row.get('split') != 'train':
            raise ValueError('Only explicitly recorded previous train references may be read')
    return [dict(kind=kind, file_name=row['file_name'], sha256=row['sha256'], phash64=row['phash64']) for row in rows]


def load_references():
    references, registry, official = [], [], []
    for kind, path, count, digest in REFERENCES:
        safe_path(path)
        if sha(path) != digest:
            raise ValueError('Reference registry SHA mismatch: ' + kind)
        with path.open(encoding='utf-8-sig', newline='') as handle:
            rows = list(csv.DictReader(handle))
        references.extend(reference_rows(rows, kind, count))
        registry.append(dict(kind=kind, path=str(path), rows=count, sha256=digest,
                             scope='official_train' if kind == 'official' else 'previous_train_dedup_reference_only'))
        if kind == 'official':
            official = rows
    return references, registry, official


def regular_files(directory):
    safe_path(directory)
    files = []
    for entry in os.scandir(directory):
        attributes = entry.stat(follow_symlinks=False)
        if entry.is_symlink() or getattr(attributes, 'st_file_attributes', 0) & 0x400 or not entry.is_file(follow_symlinks=False):
            raise ValueError('Unexpected directory, junction, or symlink in explicit train leaf')
        files.append(Path(entry.path))
    return sorted(files, key=lambda path: path.name)


def inspect_pair(pair):
    image_path, label_path = pair
    initial = (image_path.stat(), label_path.stat())
    raw = image_path.read_bytes()
    label_raw = label_path.read_bytes()
    row = dict(file_name=image_path.name, image_path=str(image_path), label_path=str(label_path),
               sha256=hashlib.sha256(raw).hexdigest(), label_sha256=hashlib.sha256(label_raw).hexdigest(),
               image_bytes=len(raw), label_bytes=len(label_raw), category='invalid', image_label='',
               n_fire_boxes=0, n_smoke_boxes=0, width=0, height=0, exif_orientation='',
               phash64='', error='', quarantine_reasons='', training_allowed=0)
    crops = []
    reasons = []
    try:
        category, boxes = parse_labels(label_path)
        row.update(category=category, image_label=int(category == 'fire'),
                   n_fire_boxes=sum(box[0] == 1 for box in boxes), n_smoke_boxes=sum(box[0] == 0 for box in boxes))
    except Exception as error:
        reasons.append('annotation_invalid')
        row['error'] = str(error)
    try:
        if not raw or len(raw) > 50 * 1024 * 1024:
            raise ValueError('Empty or oversized image')
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            orientation = image.getexif().get(274, 1)
            row.update(width=image.width, height=image.height, exif_orientation=orientation, phash64=phash_image(image))
            crops = crop_hashes(image)
            if orientation != 1:
                reasons.append('exif_rotated_bbox_unverified')
    except Exception as error:
        reasons.append('decode_invalid')
        row['error'] = ';'.join(filter(None, [row['error'], type(error).__name__ + ':' + str(error)]))
    final = (image_path.stat(), label_path.stat())
    if any((a.st_size, a.st_mtime_ns) != (b.st_size, b.st_mtime_ns) for a, b in zip(initial, final)):
        raise ValueError('Original dataset changed while reading')
    row['quarantine_reasons'] = ';'.join(reasons)
    return row, crops


def canonical_members(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['component_id']].append(row)
    return [min(group, key=lambda row: (row['sha256'], row['file_name'])) for _, group in sorted(grouped.items())]


def official_crop_references(official):
    result = []
    for i, row in enumerate(official, 1):
        name = row['file_name']
        if Path(name).name != name:
            raise ValueError('Official member name path')
        # Explicit official1100 list is the sole permitted route through its known image junction.
        path = PROJECT / 'train/images' / name
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row['sha256']:
            raise ValueError('Official protected image hash mismatch')
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            for item in crop_hashes(image):
                result.append(dict(kind='official', file_name=name, sha256=row['sha256'],
                                   phash64=item['phash64'], view=item['view']))
        if i % 250 == 0:
            print('OFFICIAL_CROP_AUDIT', i, len(official), flush=True)
    return result


def prepare(dataset_root, output, workers=4, human_origin_confirmed=False):
    dataset_root, output = Path(dataset_root), Path(output)
    safe_path(dataset_root)
    safe_path(output)
    if output.exists():
        raise FileExistsError('Keep previous preparation/failed attempts')
    output.mkdir(parents=True)
    started = time.monotonic()
    try:
        write_json(output / 'preparation_environment_20261007.json', dict(
            python_version=sys.version, python_executable=sys.executable,
            packages={name: version(name) for name in ('numpy', 'Pillow', 'threadpoolctl')},
            workers=workers, blas_thread_limit=1, cuda_used=False))
        verify_sources(SOURCES)
        references, registry, official = load_references()
        write_json(output / 'reference_registry_20261007.json', registry)
        write_json(output / 'origin_record_20261007.json', dict(
            source_root=str(dataset_root), author_metadata_receipt_sha256=sha(SOURCES),
            user_confirmed_author_original=bool(human_origin_confirmed),
            author_archive_checksum_verified=False, author_train_membership_checksum_verified=False,
            class_map={'0': 'smoke', '1': 'fire'}, image_label_rule='has at least one class1 fire box',
            evaluation_images_read=0, data_modified=False, training_started=False))
        images = regular_files(dataset_root / 'train/images')
        labels = regular_files(dataset_root / 'train/labels')
        if not images or any(path.suffix.lower() not in IMAGE_SUFFIXES for path in images) or any(path.suffix.lower() != '.txt' for path in labels):
            raise ValueError('Unexpected or empty explicit train leaf')
        by_stem = {path.stem.casefold(): path for path in labels}
        if len(by_stem) != len(labels) or len({path.stem.casefold() for path in images}) != len(images) or set(by_stem) != {path.stem.casefold() for path in images}:
            raise ValueError('Missing, extra, or duplicate image/label stem')
        pairs = [(path, by_stem[path.stem.casefold()]) for path in images]
        rows, crop_by_name = [], {}
        with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as executor:
            with (output / 'raw_members_partial_20261007.jsonl').open('x', encoding='utf-8') as journal:
                for index, (row, crops) in enumerate(executor.map(inspect_pair, pairs), 1):
                    rows.append(row)
                    crop_by_name[row['file_name']] = crops
                    journal.write(json.dumps({'member': row, 'crop_phashes': crops}, ensure_ascii=False) + '\n')
                    if index % 500 == 0:
                        journal.flush()
                        print('LOCAL_TRAIN_DECODED', index, len(images), flush=True)
            crop_refs = official_crop_references(official)
        valid_hash_rows = [row for row in rows if row['phash64']]
        full_rows, border = components(valid_hash_rows, references)
        print('FULL_PHASH_COMPONENTS_DONE', len(full_rows), len(border), flush=True)
        full_index, crop_index = CropCandidateIndex(references), CropCandidateIndex(crop_refs)
        crop_pairs, pending_components = [], set()
        for i, row in enumerate(full_rows, 1):
            candidates = crop_index.query(row['phash64'], query_view='full')
            for item in crop_by_name[row['file_name']]:
                candidates.extend(full_index.query(item['phash64'], query_view=item['view'], query_box=item['box']))
            for candidate in candidates:
                candidate.update(file_name=row['file_name'], image_sha256=row['sha256'], component_id=row['component_id'])
                crop_pairs.append(candidate)
                pending_components.add(row['component_id'])
            if i % 1000 == 0:
                print('CROP_CANDIDATES_DONE', i, len(full_rows), len(crop_pairs), flush=True)
        for row in full_rows:
            if row['component_id'] in pending_components:
                row['quarantine_reasons'] = ';'.join(sorted(set(filter(None, row['quarantine_reasons'].split(';'))) | {'crop_pending_review'}))
        invalid_decode = [row for row in rows if not row['phash64']]
        for row in invalid_decode:
            row.update(component_id='decode_invalid_' + row['sha256'], component_size=1)
        all_rows = full_rows + invalid_decode
        canonicals = canonical_members(full_rows)
        review_rows = [dict(row, visual_category='pending', reviewer='', evidence='', reviewed_image_sha256='',
                            canonical=True) for row in canonicals if row['category'] != 'invalid']
        review_rows.sort(key=lambda row: (hashlib.sha256(('dfire-20261007\0' + row['component_id']).encode()).hexdigest(), row['component_id']))
        fields = list(all_rows[0])
        write_csv(output / 'local_train_audit_members_20261007.csv', all_rows, fields)
        write_csv(output / 'canonical_visual_review_queue_20261007.csv', review_rows,
                  fields + ['visual_category', 'reviewer', 'evidence', 'reviewed_image_sha256', 'canonical'])
        write_csv(output / 'whole_phash_borderline_review_20261007.csv', border,
                  ['file_name', 'component_id', 'image_sha256', 'reference_sha256', 'reference_file_name', 'reference_kind', 'distance', 'decision', 'reviewer', 'evidence'])
        write_csv(output / 'crop_near_duplicate_review_20261007.csv', crop_pairs,
                  list(crop_pairs[0]) if crop_pairs else ['file_name', 'component_id', 'reference_file_name', 'distance', 'decision'])
        summary = dict(status='REVIEW_REQUIRED_NOT_RELEASED', n_train_images=len(images), n_train_labels=len(labels),
                       decoded_images=len(valid_hash_rows), annotation_invalid_images=sum('annotation_invalid' in row['quarantine_reasons'] for row in all_rows),
                       decode_invalid_images=len(invalid_decode), categories=dict(Counter(row['category'] for row in all_rows)),
                       annotation_errors=dict(Counter(row['error'] for row in all_rows if row['error'])),
                       n_components=len(canonicals), quarantined_images=sum(bool(row['quarantine_reasons']) for row in all_rows),
                       full_borderline_pairs=len(border), crop_review_pairs=len(crop_pairs),
                       eligible_unreviewed_components=dict(Counter(row['category'] for row in canonicals if not row['quarantine_reasons'])),
                       visual_reviews_completed=0, selected_training_images=0, training_allowlist_created=False,
                       targets={'fire': 1000, 'pure_smoke': 500, 'background': 500}, reference_registry=registry,
                       official_images_read_only_for_crop_dedup=len(official), evaluation_images_read=0,
                       existing_external_images_read=0, all_near_duplicates_guaranteed_removed=False,
                       crop_search_scope='local full vs official crops; local crops vs official/previous-train full; review-only <=4',
                       official_labels_modified=False, source_dataset_modified=False, training_started=False,
                       user_confirmed_author_original=bool(human_origin_confirmed), author_archive_checksum_verified=False,
                       elapsed_seconds=time.monotonic() - started)
        for kind, path, _, digest in REFERENCES:
            if sha(path) != digest:
                raise ValueError('Dedup reference changed during preparation: ' + kind)
        write_json(output / 'data_preparation_summary_20261007.json', summary)
        output_files = [path for path in output.iterdir() if path.is_file()]
        write_json(output / 'preparation_receipt_20261007.json', dict(
            pass_value=True, status='REVIEW_REQUIRED_NOT_RELEASED',
            files={path.name: sha(path) for path in output_files},
            source_sha256={str(path): sha(path) for path in [Path(__file__), Path(__file__).with_name('crop.py'),
                PROJECT / 'scripts/external_data_audit_20261007/run.py', SOURCES]}))
        print(json.dumps(summary, ensure_ascii=True), flush=True)
        return summary
    except Exception as error:
        write_json(output / 'failure_20261007.json', dict(status='LOCAL_PREPARATION_STOP',
                   error_type=type(error).__name__, error=str(error), source_dataset_modified=False, training_started=False))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-root', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--workers', type=int, default=4, choices=(1, 2, 4))
    parser.add_argument('--human-origin-confirmed', action='store_true')
    args = parser.parse_args()
    prepare(args.dataset_root, args.output, args.workers, args.human_origin_confirmed)
