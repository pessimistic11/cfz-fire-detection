"""Frozen-model competition I/O: integrity audit, explicit lists and strict exports.

This tool does not train, change thresholds, select models from test predictions,
contact a cloud host, or submit anything externally.
"""
import argparse
from collections import Counter
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import stat
import subprocess
import sys
import time
import zipfile

C1_THRESHOLD = 0.013605316169559956
C1_LOGICAL_SHA = 'efd77395c583bd6a7c1182ae4c5a404186405768960adb16d54a429ff7aa2eb9'
C1_MANIFEST_SHA = 'fc069fa73162cfc9bb85d63a2dbed92f05c51136f1b20acd4a48ddff8d1d9ddf'
C1_TAR_SHA = '049e9ae6e758a649754f319d0055755433ddeed41c1a00f640491dc3fda53b6f'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def reject_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key: '+key)
        result[key] = value
    return result


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'), object_pairs_hook=reject_pairs,
                      parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v)))


def write(path, value):
    with Path(path).open('x', encoding='utf8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def ordinary(path):
    path = Path(path)
    attributes = path.lstat()
    if path.is_symlink() or (getattr(attributes, 'st_file_attributes', 0) & 1024):
        raise ValueError('Reparse point/link refused: '+str(path))
    return path


def safe_member(info):
    p = PurePosixPath(info.filename)
    if p.is_absolute() or '..' in p.parts or '\\' in info.orig_filename or ':' in info.filename \
            or stat.S_ISLNK(info.external_attr >> 16):
        raise ValueError('Unsafe ZIP member: '+info.filename)
    if len(p.parts) != 2 or p.suffix.lower() != '.jpg':
        raise ValueError('Unexpected official ZIP layout: '+info.filename)
    return p.name


def verify_package(package):
    package = Path(package)
    path = package/'combined_manifest_20261011.json'
    if sha(path) != C1_MANIFEST_SHA:
        raise ValueError('C1 manifest changed')
    manifest = read(path)
    for name, item in manifest['members'].items():
        rel = PurePosixPath(name)
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError('Unsafe model member')
        p = package/name
        if p.stat().st_size != item['bytes'] or sha(p) != item['sha256']:
            raise ValueError('Model member mismatch: '+name)
    if manifest['pack_sha256'] != C1_LOGICAL_SHA or manifest['config']['threshold'] != C1_THRESHOLD:
        raise ValueError('C1 identity/threshold mismatch')
    return {'pass': True, 'candidate': 'C1', 'members': len(manifest['members']),
            'logical_sha256': C1_LOGICAL_SHA, 'manifest_sha256': C1_MANIFEST_SHA,
            'threshold': C1_THRESHOLD}


def audit(release, out, expected_count):
    from PIL import Image
    release, out = ordinary(release), Path(out)
    out.mkdir(parents=True, exist_ok=False)
    files = list(release.iterdir())
    for p in files:
        ordinary(p)
    zips = [p for p in files if p.suffix.lower() == '.zip']
    pdfs = [p for p in files if p.suffix.lower() == '.pdf']
    dirs = [p for p in files if p.is_dir()]
    if len(zips) != 1 or len(pdfs) != 1 or len(dirs) != 1:
        raise ValueError('Expected one ZIP, one PDF and one extracted image directory')
    image_dir, archive, pdf = dirs[0], zips[0], pdfs[0]
    on_disk = list(image_dir.iterdir())
    for p in on_disk:
        ordinary(p)
        if not p.is_file() or p.suffix.lower() != '.jpg':
            raise ValueError('Unexpected extracted member: '+p.name)
    disk_names = [p.name for p in on_disk]
    records = []
    started = time.perf_counter()
    with zipfile.ZipFile(archive) as z:
        members = [i for i in z.infolist() if not i.is_dir()]
        names = [safe_member(i) for i in members]
        if len(names) != expected_count or len(set(names)) != len(names) or sorted(names) != sorted(disk_names):
            raise ValueError('Official image membership/count mismatch')
        for index, info in enumerate(sorted(members, key=lambda x: x.filename)):
            name = safe_member(info)
            p = image_dir/name
            if p.stat().st_size != info.file_size:
                raise ValueError('Extracted size mismatch: '+name)
            h = hashlib.sha256()
            with z.open(info) as f:
                for chunk in iter(lambda: f.read(4*1024*1024), b''):
                    h.update(chunk)  # Reading through EOF also verifies ZIP CRC.
            digest = sha(p)
            if h.hexdigest() != digest:
                raise ValueError('ZIP/extracted bytes mismatch: '+name)
            with Image.open(p) as image:
                image.verify()
            with Image.open(p) as image:
                image.load()
                width, height, mode = *image.size, image.mode
            records.append({'file_name': name, 'sha256': digest, 'bytes': info.file_size,
                            'zip_crc32': f'{info.CRC:08x}', 'width': width, 'height': height, 'mode': mode})
            if (index+1) % 500 == 0:
                print(json.dumps({'audited': index+1, 'total': len(members)}), flush=True)
    manifest = {'schema_version': 1, 'scope': 'official_test_release_20261014', 'count': len(records),
                'records': records, 'pdf_sha256': sha(pdf), 'zip_sha256': sha(archive),
                'candidate': 'C1', 'threshold': C1_THRESHOLD, 'model_logical_sha256': C1_LOGICAL_SHA,
                'semantic_images_reviewed': False, 'labels_read_or_created': False}
    write(out/'test_manifest_20261014.json', manifest)
    with (out/'test_manifest_20261014.csv').open('x', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    write(out/'images_absolute_local_20261014.json', [str((image_dir/r['file_name']).resolve()) for r in records])
    duplicates = Counter(r['sha256'] for r in records)
    receipt = {'pass': True, 'images': len(records), 'zip_members_exact': True, 'zip_crc_and_bytes_verified': True,
               'all_images_fully_decoded': True, 'duplicate_content_extra_files': sum(n-1 for n in duplicates.values()),
               'data_bytes': sum(r['bytes'] for r in records), 'zip_bytes': archive.stat().st_size,
               'zip_sha256': manifest['zip_sha256'], 'pdf_sha256': manifest['pdf_sha256'],
               'manifest_sha256': sha(out/'test_manifest_20261014.json'), 'seconds': time.perf_counter()-started,
               'formal_inference_started': False, 'cloud_connected': False, 'images_modified': False}
    write(out/'release_verification_20261014.json', receipt)
    return receipt


def prepare(manifest_path, images_root, out):
    manifest, root, out = read(manifest_path), Path(images_root).resolve(), Path(out)
    records = manifest['records']
    names = [r['file_name'] for r in records]
    if len(names) != manifest['count'] or len(set(names)) != len(names):
        raise ValueError('Manifest duplicate/count')
    if any(Path(n).name != n or '/' in n or '\\' in n or ':' in n for n in names):
        raise ValueError('Manifest filename is not a basename')
    actual = [p.name for p in ordinary(root).iterdir()]
    if sorted(actual) != sorted(names):
        raise ValueError('Images root has missing or extra members')
    paths = []
    for row in records:
        p = ordinary(root/row['file_name'])
        if p.stat().st_size != row['bytes'] or sha(p) != row['sha256']:
            raise ValueError('Input changed: '+row['file_name'])
        paths.append(str(p))
    out.mkdir(parents=True, exist_ok=False)
    write(out/'images_absolute_20261014.json', paths)
    write(out/'input_binding_20261014.json', {'manifest_sha256': sha(manifest_path),
          'images_list_sha256': sha(out/'images_absolute_20261014.json'), 'count': len(paths)})
    return {'pass': True, 'count': len(paths), 'list': str(out/'images_absolute_20261014.json')}


def strict_validate(submission_path, manifest_path):
    document, manifest = read(submission_path), read(manifest_path)
    names = [r['file_name'] for r in manifest['records']]
    if not isinstance(document, dict) or len(names) != manifest['count'] or len(set(names)) != len(names) \
            or set(document) != set(names):
        raise ValueError('Submission membership/root mismatch')
    if any(type(v) is not int or v not in (0, 1) for v in document.values()):
        raise ValueError('Submission labels must be plain integers 0/1')
    return document


def check_prediction_rows(predictions, document):
    with Path(predictions).open(encoding='utf8', newline='') as f:
        rows = list(csv.DictReader(f))
    names = [r['file_name'] for r in rows]
    if len(names) != len(set(names)) or set(names) != set(document):
        raise ValueError('Detailed score membership')
    for row in rows:
        old, ext, fused, threshold = [float(row[k]) for k in ['old_visual_score', 'ext_visual_score', 'c1_score', 'threshold']]
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in [old, ext, fused]) \
                or threshold != C1_THRESHOLD or fused != (old+ext)/2.0 \
                or int(row['label']) != document[row['file_name']] or int(fused >= threshold) != document[row['file_name']]:
            raise ValueError('Detailed score/threshold/label mismatch: '+row['file_name'])
    return rows


def run(package, manifest, images_list, acceptance, out, python):
    """Only run a previously accepted platform; no implicit CUDA or paid execution."""
    package, out = Path(package).resolve(), Path(out).resolve()
    gate = read(acceptance)
    if gate.get('pass') is not True or gate.get('candidate') != 'C1' \
            or gate.get('combined_manifest_sha256') != C1_MANIFEST_SHA \
            or gate.get('anchor_images') != 31 or gate.get('anchor_label_changes') != 0 \
            or gate.get('review_decision') != 'ACCEPT_FOR_OFFICIAL_INFERENCE':
        raise ValueError('Reviewed competition platform acceptance is required')
    paths = [Path(p) for p in read(images_list)]
    m = read(manifest)
    expected = {r['file_name']: r for r in m['records']}
    if len(paths) != len(expected) or {p.name for p in paths} != set(expected) or any(not p.is_absolute() for p in paths):
        raise ValueError('Absolute input-list membership')
    for p in paths:
        if sha(p) != expected[p.name]['sha256']:
            raise ValueError('Input changed before inference')
    verify_package(package)
    if out.exists():
        raise ValueError('Preserve existing attempt')
    out.mkdir(parents=True)
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
    env['PYTHONPATH'] = str(package/'code')
    args = [python, '-m', 'scripts.c1_combined_delivery_20261011.run_c1', 'run', '--package', str(package),
            '--images', str(Path(images_list).resolve()), '--out', str(out/'prediction')]
    write(out/'run_binding_20261014.json', {'candidate': 'C1', 'threshold': C1_THRESHOLD,
          'manifest_sha256': sha(manifest), 'images_list_sha256': sha(images_list),
          'platform_acceptance_sha256': sha(acceptance), 'model_logical_sha256': C1_LOGICAL_SHA})
    with (out/'inference_20261014.log').open('x', encoding='utf8') as log:
        result = subprocess.run(args, env=env, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise ValueError('Frozen C1 entry failed; preserve attempt and logs')
    return {'pass': True, 'output': str(out/'prediction')}


def export(run_root, manifest, out):
    run_root, out = Path(run_root), Path(out)
    submission = run_root/'submission_20261011.json'
    document = strict_validate(submission, manifest)
    check_prediction_rows(run_root/'predictions_20261011.csv', document)
    receipt = read(run_root/'run_receipt_20261011.json')
    if receipt.get('pass') is not True or receipt.get('candidate') != 'C1' \
            or receipt.get('combined_pack_sha256') != C1_LOGICAL_SHA \
            or receipt.get('submission_sha256') != sha(submission) \
            or receipt.get('predictions_sha256') != sha(run_root/'predictions_20261011.csv'):
        raise ValueError('Prediction receipt identity/bytes')
    out.mkdir(parents=True, exist_ok=False)
    write(out/'submission_20261014.json', {n: document[n] for n in sorted(document)})
    strict_validate(out/'submission_20261014.json', manifest)
    final = {'pass': True, 'count': len(document), 'candidate': 'C1', 'threshold': C1_THRESHOLD,
             'manifest_sha256': sha(manifest), 'submission_sha256': sha(out/'submission_20261014.json'),
             'prediction_receipt_sha256': sha(run_root/'run_receipt_20261011.json'),
             'platform_submitted': False, 'human_labels_modified': False}
    write(out/'export_receipt_20261014.json', final)
    return final


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('audit')
    for n in ['release', 'out']: a.add_argument('--'+n, required=True)
    a.add_argument('--expected-count', type=int, default=5313)
    a = sub.add_parser('prepare')
    for n in ['manifest', 'images-root', 'out']: a.add_argument('--'+n, required=True)
    a = sub.add_parser('verify-model'); a.add_argument('--package', required=True)
    a = sub.add_parser('validate')
    for n in ['manifest', 'submission']: a.add_argument('--'+n, required=True)
    a = sub.add_parser('run')
    for n in ['package', 'manifest', 'images', 'acceptance', 'out']: a.add_argument('--'+n, required=True)
    a.add_argument('--python', default=sys.executable)
    a = sub.add_parser('export')
    for n in ['run', 'manifest', 'out']: a.add_argument('--'+n, required=True)
    args = p.parse_args(argv)
    try:
        if args.command == 'audit': result = audit(args.release, args.out, args.expected_count)
        elif args.command == 'prepare': result = prepare(args.manifest, args.images_root, args.out)
        elif args.command == 'verify-model': result = verify_package(args.package)
        elif args.command == 'validate': result = {'pass': True, 'images': len(strict_validate(args.submission, args.manifest))}
        elif args.command == 'run': result = run(args.package, args.manifest, args.images, args.acceptance, args.out, args.python)
        else: result = export(args.run, args.manifest, args.out)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, KeyError, zipfile.BadZipFile) as e:
        print(type(e).__name__+': '+str(e), file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
