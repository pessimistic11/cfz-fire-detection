"""Read-only hash and metric audit; never trains or modifies frozen artifacts."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
DIST = Path('F:/AI/fire_project/dist/f1_candidate_delivery_20261007')
RECOVERY = DIST / 'cloud_results_20261008'
RUN = RECOVERY / 'recovered/runs/f1_candidate_delivery_20261007'
REPORT = PROJECT / 'docs/coordination/reports/metric_advancement/达标候选交付与F1继续提升执行计划完成情况审核汇报_20261008.md'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def write(path, value):
    with Path(path).open('x', encoding='utf8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def run(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    evidence = {str(REPORT): sha(REPORT)}
    registration_path = DIST / 'candidate_delivery_registration_20261008.json'
    registration = read(registration_path)
    evidence[str(registration_path)] = sha(registration_path)
    packs = {}
    for candidate, entry in registration['candidates'].items():
        pack = Path(entry['pack']['local_path'])
        path = pack / 'pack_manifest_20261007.json'
        manifest = read(path)
        evidence[str(path)] = sha(path)
        assert sha(path) == entry['pack']['pack_manifest_sha256']
        for relative, info in manifest['members'].items():
            p = pack / relative
            assert p.stat().st_size == info['bytes'] and sha(p) == info['sha256'], relative
            if relative.startswith('code/'):
                assert sha(PROJECT / relative[5:]) == info['sha256'], relative
        digest = object_sha({'members': manifest['members'], 'config': manifest['config']})
        assert digest == manifest['pack_sha256'] == entry['pack']['pack_sha256']
        assert str(manifest['config']['threshold']) == entry['threshold']
        models = {}
        for relative, info in manifest['members'].items():
            if relative.startswith('models/'):
                task = relative.split('/')[1]
                fit = RUN / 'fits' / task
                original = fit / ('last.pt' if task == 'FINAL_VISUAL' else 'train/weights/last.pt')
                assert sha(original) == info['sha256']
                state_path = fit / 'state.json'
                state = read(state_path)
                assert state['phase'] == 'VERIFIED'
                evidence[str(state_path)] = sha(state_path)
                models[task] = {'sha256': info['sha256'], 'phase': state['phase']}
        packs[candidate] = {'pack_sha256': digest, 'members': len(manifest['members']),
                            'bytes': sum(v['bytes'] for v in manifest['members'].values()), 'models': models}
    predictions = Path('F:/AI/fire_project/runs/local_visual_adaptation_rev2_20261007_cloud_20261007/eval_full/predictions_20261007.csv')
    evidence[str(predictions)] = sha(predictions)
    groups = {}
    with predictions.open(encoding='utf8', newline='') as stream:
        for row in csv.DictReader(stream):
            groups.setdefault((row['arm'], row['candidate']), []).append(row)
    metrics = {}
    for (arm, candidate), rows in groups.items():
        assert len(rows) == 1100 and len({r['file_name'] for r in rows}) == 1100
        counts = Counter(('tp' if int(r['true_label']) else 'fp') if float(r['score']) >= float(r['threshold'])
                         else ('fn' if int(r['true_label']) else 'tn') for r in rows)
        tp, fp, fn, tn = (counts[k] for k in ('tp', 'fp', 'fn', 'tn'))
        metrics[arm + '/' + candidate] = dict(counts, f1=2 * tp / (2 * tp + fp + fn), recall=tp / (tp + fn))
    assert metrics['adapted/main']['tp'] == 824 and metrics['adapted/main']['fp'] == 130
    assert metrics['adapted/visual_only']['tp'] == 788 and metrics['adapted/visual_only']['fp'] == 55
    index_path = RECOVERY / 'recovery_index_20261008.json'
    index = read(index_path)
    tar = RECOVERY / 'f1_delivery_r5_recovery_20261008.tar'
    assert sha(tar) == index['tar_sha256'] and tar.stat().st_size == index['tar_bytes']
    assert index['verified'] == index['members'] == 1289 and not index['failures']
    evidence[str(index_path)] = sha(index_path)
    from scripts.f1_candidate_delivery_20261007.common import source_binding
    binding = object_sha(source_binding())
    assert binding == 'dc7556ea5d0f59356e3e3fa6156e9f954b024b0904c67bbbd92278d7edd2b652'
    for name in ('accept.py', 'predict.py', 'common.py', 'visual.py', 'detector.py'):
        p = PROJECT / 'scripts/f1_candidate_delivery_20261007' / name
        evidence[str(p)] = sha(p)
    result = {'status': 'HASH_AND_INTERNAL_METRIC_AUDIT_PASSED', 'created_at_utc': datetime.now(timezone.utc).isoformat(),
              'packs': packs, 'metrics': metrics, 'source_binding_sha256': binding, 'evidence': evidence,
              'recovery_tar_verified': True, 'recovered_members_claim': index['verified'],
              'recovered_members_rehashed_here': 'pack members and fit model bytes only; full 1289 extraction audit remains the prior receipt',
              'shutdown_erratum': {'ledger_to_command_seconds': 7, 'command_sleep_seconds': 15,
                                   'ledger_to_nominal_earliest_shutdown_seconds': 22, 'platform_billing_verified': False},
              'training_started': False, 'cloud_connected': False}
    write(out / 'audit_receipt_20261009.json', result)
    print(json.dumps({'status': result['status'], 'packs': packs, 'metrics': {k: v for k, v in metrics.items() if k.startswith('adapted/')}}, ensure_ascii=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    run(parser.parse_args().out)
