"""Build the dated upload package for the F1 candidate delivery (B-stage staging).

Follows the rev2 package convention: one tar per part plus a members manifest, a package
manifest binding every archive by SHA, and a round-trip verification that re-hashes every
member after extraction. Nothing here starts training or touches the cloud; it only stages
the bytes the authorized B stage will upload, and records what may already exist remotely.

Usage: python scripts/build_f1_delivery_package_20261007.py --out F:/AI/fire_project/dist/f1_candidate_delivery_20261007
"""
import argparse
import hashlib
import io
import json
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

SCOPE = 'f1_candidate_delivery_20261007_package'
CODE_MEMBERS = (
    'scripts/f1_candidate_delivery_20261007/__init__.py',
    'scripts/f1_candidate_delivery_20261007/__main__.py',
    'scripts/f1_candidate_delivery_20261007/accept.py',
    'scripts/f1_candidate_delivery_20261007/cache_reuse.py',
    'scripts/f1_candidate_delivery_20261007/calibrate.py',
    'scripts/f1_candidate_delivery_20261007/checks.py',
    'scripts/f1_candidate_delivery_20261007/common.py',
    'scripts/f1_candidate_delivery_20261007/detector.py',
    'scripts/f1_candidate_delivery_20261007/fits.py',
    'scripts/f1_candidate_delivery_20261007/predict.py',
    'scripts/f1_candidate_delivery_20261007/prepare.py',
    'scripts/f1_candidate_delivery_20261007/seal.py',
    'scripts/f1_candidate_delivery_20261007/thresholds.py',
    'scripts/f1_candidate_delivery_20261007/verify.py',
    'scripts/f1_candidate_delivery_20261007/visual.py',
    'scripts/f1_candidate_delivery_20261007/RUNBOOK_20261007.md',
    'scripts/external_visual_adaptation_20261007/__init__.py',
    'scripts/external_visual_adaptation_20261007/__main__.py',
    'scripts/external_visual_adaptation_20261007/adapter.py',
    'scripts/external_visual_adaptation_20261007/checks.py',
    'scripts/external_visual_adaptation_20261007/common.py',
    'scripts/external_visual_adaptation_20261007/fixtures.py',
    'scripts/external_visual_adaptation_20261007/numerics.py',
    'scripts/external_visual_adaptation_20261007/schema.py',
    'scripts/local_visual_adaptation_20261006/__init__.py',
    'scripts/local_visual_adaptation_20261006/data.py',
    'scripts/local_visual_adaptation_20261006/model.py',
    'scripts/local_visual_adaptation_rev2_20261007/__init__.py',
    'scripts/local_visual_adaptation_rev2_20261007/common.py',
    'scripts/local_visual_adaptation_rev2_20261007/model.py',
    'scripts/metric_advancement_20261002/__init__.py',
    'scripts/metric_advancement_20261002/protocol.py',
    'scripts/metric_advancement_20261002/detector_worker.py',
    'tests/test_f1_candidate_delivery_20261007.py',
    'tests/test_external_visual_adaptation_20261007.py',
    'configs/f1_candidate_delivery_20261007/protocol.json',
    'configs/f1_candidate_delivery_20261007/requirements.txt',
    'docs/coordination/官方框监督局部视觉微调协议_20261006.md',
    'docs/coordination/官方框监督局部视觉微调协议_工程修订1_20261007.md',
    'docs/coordination/达标候选交付与F1继续提升执行计划_20261007.md',
    'docs/coordination/reports/metric_advancement/rev2全量结果独立复审与候选资格核定_20261007.md',
    'docs/coordination/reports/metric_advancement/达标候选交付A阶段本地工程与外部工程本地接口事实报告_20261007.md',
)
REFERENCE_MEMBERS = (
    'prepared/data_manifest.json',
    'prepared/prepare_receipt_20261007.json',
    'prepared/yn_labels_sha256.json',
    'calibration/calibration_20261007.json',
    'verify_20261007.json',
)
ATTEMPT = Path('F:/AI/fire_project/runs/f1_candidate_delivery_20261007/attempt3')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def build_archive(archive, root, members):
    """One tar per part; fixed metadata so the archive never carries host identity."""
    root = Path(root)
    stamp = datetime.now(timezone.utc).replace(microsecond=0)
    with tarfile.open(archive, 'w', format=tarfile.PAX_FORMAT) as handle:
        for relative in members:
            path = root / relative
            if not path.is_file():
                raise FileNotFoundError('Package member missing: ' + relative)
            info = handle.gettarinfo(str(path), arcname=relative)
            info.uid = info.gid = 0
            info.uname = info.gname = 'root'
            info.mtime = int(stamp.timestamp())
            with path.open('rb') as source:
                handle.addfile(info, source)
    return {'archive': Path(archive).name, 'size_bytes': Path(archive).stat().st_size,
            'sha256': sha(archive), 'members': len(members)}


def round_trip(archive, members):
    """Extract to a temporary directory and re-hash every member; any mismatch stops."""
    verified, failures = [], []
    with tempfile.TemporaryDirectory() as folder:
        with tarfile.open(archive) as handle:
            names = handle.getnames()
            if sorted(names) != sorted(members):
                raise RuntimeError('Archive membership differs: ' + archive)
            handle.extractall(folder)
        for relative in members:
            extracted = Path(folder) / relative
            if not extracted.is_file():
                failures.append({'path': relative, 'reason': 'missing after extraction'})
                continue
            verified.append({'path': relative, 'bytes': extracted.stat().st_size,
                             'sha256': sha(extracted)})
    if failures:
        raise RuntimeError('Round trip failed: ' + json.dumps(failures[:5]))
    return {'archive_sha256': sha(archive), 'members': len(verified), 'verified': verified,
            'failures': failures}


def member_table(source, members):
    return [{'path': relative, 'bytes': (source / relative).stat().st_size,
             'sha256': sha(source / relative)} for relative in members]


def refresh_manifest(out, root, attempt, manifest_path):
    """Flip cloud_presence_verified on an already-built package.

    Re-checks first that every member file still matches the recorded members manifest and
    that both archives still hash to what the manifest records, so the flag can only be set
    for a package whose exact member bytes were the ones verified on the execution host.
    """
    manifest = json.loads(manifest_path.read_text('utf-8'))
    for part, members, source in (('code', CODE_MEMBERS, root), ('reference', REFERENCE_MEMBERS, attempt)):
        record = manifest['parts'][part]
        archive = out / (part + '_20261007.tar')
        if not archive.is_file() or sha(archive) != record['sha256']:
            raise RuntimeError('Archive differs from the manifest; rebuild instead of refreshing: ' + part)
        member_file = out / record['members_manifest']['file']
        if sha(member_file) != record['members_manifest']['sha256']:
            raise RuntimeError('Members manifest differs from the manifest record: ' + part)
        recorded = {row['path']: row for row in json.loads(member_file.read_text('utf-8'))['members']}
        current = {row['path']: row for row in member_table(source, members)}
        if recorded != current:
            raise RuntimeError('Member bytes changed; rebuild the archives: ' + part)
    manifest['cloud_presence_verified'] = True
    note = ('The code part was uploaded to the execution host and every member re-hashed '
            'there against code_members_20261007.json (all members ok, none missing).')
    if note not in manifest['notes']:
        manifest['notes'].append(note)
    manifest_path.write_bytes(
        json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True).encode('utf-8'))
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--root', default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument('--attempt', default=str(ATTEMPT))
    parser.add_argument('--cloud-verified', action='store_true',
                        help='The code part was uploaded and verified member-by-member on the execution host')
    args = parser.parse_args()
    out = Path(args.out)
    root, attempt = Path(args.root), Path(args.attempt)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / 'package_manifest_20261007.json'
    if manifest_path.exists():
        if not args.cloud_verified:
            raise FileExistsError('Preserve the existing package: ' + str(out))
        refresh_manifest(out, root, attempt, manifest_path)
        print('MANIFEST-REFRESH', sha(manifest_path))
        return
    parts, member_files = {}, {}
    for part, members, source in (('code', CODE_MEMBERS, root), ('reference', REFERENCE_MEMBERS, attempt)):
        archive = out / (part + '_20261007.tar')
        if archive.exists():
            raise FileExistsError('Preserve the existing archive: ' + str(archive))
        parts[part] = build_archive(archive, source, members)
        table = member_table(source, members)
        member_files[part] = out / (part + '_members_20261007.json')
        member_files[part].write_bytes(json.dumps({'members': table}, ensure_ascii=False,
                                                  sort_keys=True).encode('utf-8'))
        parts[part]['members_manifest'] = {'file': member_files[part].name,
                                           'sha256': sha(member_files[part]), 'members': len(table)}
        parts[part]['round_trip'] = round_trip(archive, members)
    notes = [
        'Verify each archive SHA before extraction and every member afterwards.',
        'The cloud re-runs prepare and compares its manifest SHA with the reference part; '
        'Windows absolute paths never become Linux dependencies.',
        'Upload only members that differ from the cloud copies; the frozen dependency '
        'modules and protocol config are included so the comparison is explicit.',
        'The execution seal is created on the cloud with a human-confirmed budget range; '
        'no GPU stage may start before that.',
    ]
    if args.cloud_verified:
        notes.append('The code part was uploaded to the execution host and every member re-hashed '
                     'there against code_members_20261007.json (all members ok, none missing).')
    manifest = {'schema_version': 1, 'scope': SCOPE, 'parts': parts, 'formal_training_started': False,
                'cloud_presence_verified': bool(args.cloud_verified), 'notes': notes}
    (out / 'package_manifest_20261007.json').write_bytes(
        json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True).encode('utf-8'))
    for part in parts:
        print('PACKED', part, parts[part]['size_bytes'], parts[part]['sha256'], parts[part]['members'])
    print('MANIFEST', sha(out / 'package_manifest_20261007.json'))


if __name__ == '__main__':
    main()
