"""Derive exactly three predeclared global thresholds from accepted visual scores. CPU only."""
import argparse
import csv
import hashlib
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
PROTOCOL = PROJECT / 'configs/visual_threshold_candidates_20261016/protocol_20261016.json'
PROTOCOL_SHA = '7df7926f480ab54ec2ef6e67ef03c7069cf4ea799a9fa5d7f5cdd193f3a71c8b'
DEFAULT_RUN = Path('F:/AI/fire_project/runs/visual_threshold_candidates_20261016/attempt1_20261016')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key: ' + key)
        result[key] = value
    return result


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'), object_pairs_hook=unique)


def write(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-root', type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    assert sha(PROTOCOL) == PROTOCOL_SHA, 'Protocol changed'
    contract = read(PROTOCOL)
    assert [x['threshold_decimal'] for x in contract['candidates']] == ['0.40', '0.55', '0.70']
    run = args.run_root
    if run.exists():
        raise ValueError('Preserve existing output: ' + str(run))
    run.mkdir(parents=True)
    source_snapshot = run / 'source_20261016'
    source_snapshot.mkdir()
    source_files = {}
    for source in sorted(Path(__file__).parent.glob('*.py')):
        shutil.copy2(source, source_snapshot / source.name)
        source_files[source.name] = sha(source)
    shutil.copy2(PROTOCOL, run / 'protocol_20261016.json')
    # The protocol and actual sources are persisted before the first new-point count.
    write(run / 'prederive_freeze_20261016.json', {
        'scope': contract['scope'], 'at_utc': datetime.now(timezone.utc).isoformat(),
        'protocol_sha256': PROTOCOL_SHA, 'sources': source_files,
        'fixed_points': ['0.40', '0.55', '0.70'], 'test_counts_for_new_points_computed': False,
    })

    for key in ['source_csv', 'members']:
        assert sha(contract[key]['path']) == contract[key]['sha256'], key + ' changed'
    manifest = read(contract['members']['path'])
    names = [x['file_name'] for x in manifest['records']]
    assert len(names) == len(set(names)) == 5313
    base = contract['base_model_pack']
    pack = Path(base['path'])
    pm = read(pack / 'pack_manifest_20261007.json')
    old_sha = hashlib.sha256(json.dumps({'members': pm['members'], 'config': pm['config']}, sort_keys=True, ensure_ascii=True, allow_nan=False).encode()).hexdigest()
    assert old_sha == pm['pack_sha256'] == base['logical_sha256']
    assert pm['config']['candidate'] == 'V_official' and len(pm['members']) == 25
    for rel, item in pm['members'].items():
        file = pack / rel
        assert file.stat().st_size == item['bytes'] and sha(file) == item['sha256'], rel

    with Path(contract['source_csv']['path']).open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert [x['file_name'] for x in rows] == names
    scores = {x['file_name']: float(x['old_visual_score']) for x in rows}
    assert len(scores) == 5313 and all(math.isfinite(v) and 0 <= v <= 1 for v in scores.values())
    baseline = contract['baseline']
    assert sha(baseline['json_path']) == baseline['json_sha256']
    best = read(baseline['json_path'])
    assert set(best) == set(names) and all(type(v) is int and v in [0, 1] for v in best.values())

    sys.path.insert(0, str(PROJECT))
    from scripts.school_selection.official_json import read_submission, validate_submission
    target = run / 'candidate_drafts_20261016'
    target.mkdir()
    results = []
    prior = best
    for item in contract['candidates']:
        threshold = float(item['threshold_decimal'])
        labels = {name: int(scores[name] >= threshold) for name in names}
        path = target / item['output']
        write(path, labels)
        validate_submission(read_submission(path), names)
        assert all(labels[name] <= prior[name] for name in names), 'Unexpected non-nested output'
        results.append({**item, 'path': str(path), 'sha256': sha(path),
                        'positive': sum(labels.values()), 'negative': len(labels) - sum(labels.values()),
                        'differences_vs_F': sum(labels[n] != best[n] for n in names),
                        'identical_to_F': labels == best})
        prior = labels
    receipt = {
        'scope': contract['scope'], 'status': 'DERIVED_PENDING_INDEPENDENT_CPU_REVIEW',
        'protocol_sha256': PROTOCOL_SHA, 'base_pack_logical_sha256': old_sha,
        'base_pack_manifest_sha256': sha(pack / 'pack_manifest_20261007.json'),
        'base_pack_member_shas': {rel: item['sha256'] for rel, item in pm['members'].items()},
        'source_csv_sha256': sha(contract['source_csv']['path']),
        'sources': source_files, 'candidates': results, 'members': len(names),
        'new_GPU_forward': False, 'cloud_paid': False, 'platform_upload': False,
        'thresholds_changed_after_counts': False,
        'classification': 'Leaderboard-feedback-driven exploration, not fresh independent validation',
    }
    write(run / 'derive_receipt_20261016.json', receipt)
    print(json.dumps({'run': str(run), 'candidates': results}, ensure_ascii=False))


if __name__ == '__main__':
    main()
