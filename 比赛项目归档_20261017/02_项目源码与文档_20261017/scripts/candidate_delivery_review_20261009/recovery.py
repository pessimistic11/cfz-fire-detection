"""Rehash each explicit frozen recovery tar member against its recovered file."""
import argparse
import hashlib
import tarfile
from pathlib import Path
from .audit import RECOVERY, RUN, read, sha, write


def run(out):
    root = (RECOVERY / 'recovered').resolve()
    tar_path = RECOVERY / 'f1_delivery_r5_recovery_20261008.tar'
    index = read(RECOVERY / 'recovery_index_20261008.json')
    assert sha(tar_path) == index['tar_sha256']
    verified, names = [], set()
    with tarfile.open(tar_path) as archive:
        for member in archive:
            assert member.name not in names
            names.add(member.name)
            parts = Path(member.name).parts
            assert not any(p.lower() in {'.git', 'private', 'blind', 'lockbox', 'credentials'} for p in parts)
            assert not member.issym() and not member.islnk()
            if member.isdir():
                continue
            assert member.isfile()
            target = (root / member.name).resolve()
            assert target.is_relative_to(root) and target.stat().st_size == member.size
            h = hashlib.sha256()
            with archive.extractfile(member) as stream:
                for part in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                    h.update(part)
            digest = h.hexdigest()
            assert sha(target) == digest, 'Recovered member hash mismatch'
            verified.append({'member': member.name, 'bytes': member.size, 'sha256': digest})
    assert len(verified) == index['verified'] == 1289
    visual_path = RUN / 'fits/FINAL_VISUAL/training_receipt.json'
    visual = read(visual_path)
    assert visual['epochs'] == 20 and visual['optimizer_steps'] == 2760 and visual['image_passes'] == 22000
    assert visual['runtime_lock']['matmul_tf32'] is False and visual['runtime_lock']['cudnn_tf32'] is False
    detectors = {}
    for seed in (20260721, 20260722, 20260723):
        path = RUN / f'fits/FINAL_YN_seed{seed}/train_manifest.json'
        manifest = read(path)
        assert manifest['epochs_done'] == 50 and not manifest['violations']
        assert manifest['train_members_n'] == 1100 and manifest['optimizer_steps_total'] == 911
        detectors[str(seed)] = {'epochs': 50, 'optimizer_steps': 911, 'sha256': sha(path)}
    write(out, {'pass': True, 'recovered_files_rehashed': len(verified), 'files': verified,
        'recovery_tar_sha256': index['tar_sha256'], 'visual': {'epochs': 20, 'optimizer_steps': 2760,
            'image_passes': 22000, 'training_matmul_tf32': False, 'training_cudnn_tf32': False,
            'training_receipt_sha256': sha(visual_path)}, 'yn': detectors,
        'limits': 'No training rerun; exact recovered bytes and recorded runtime verified. Parent acceptance inference flags differ from the training runtime lock.'})
    print('RECOVERY_REHASH_PASSED 1289/1289')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    run(Path(p.parse_args().out))
