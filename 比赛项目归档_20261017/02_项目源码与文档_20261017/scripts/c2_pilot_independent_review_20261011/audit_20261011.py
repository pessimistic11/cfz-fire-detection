"""Local, standard-library C2 pilot audit. No model execution or cloud access."""
from pathlib import Path
from collections import Counter
from fractions import Fraction
from decimal import Decimal
from datetime import datetime
import csv
import hashlib
import json
import math
import tarfile

PROJECT = Path(__file__).resolve().parents[2]
BASE = Path('F:/AI/fire_project/runs/c2_roi05_20261011_cloud_20261011')
DATA = BASE / 'c2_pilot_recovery_20261011/c2_pilot_recovery_20261011'
OLD = Path('F:/AI/fire_project/dist/external_visual_adaptation_v2_20261009/cloud_results_20261009/f_stage_20261009/eval_pilot')
PREP = Path('F:/AI/fire_project/runs/local_visual_adaptation_rev2_20261007_cloud_20261007/engineering_attempt1/prepared/data_manifest.json')
OUT = Path('F:/AI/fire_project/reviews/c2_pilot_review_20261011/attempt1_20261011')
TASKS = ['D02', 'D12', 'D23', 'D24', 'E2']
checks = []


def read(p):
    return json.loads(Path(p).read_text(encoding='utf8'))


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def check(name, condition):
    checks.append({'name': name, 'pass': bool(condition)})
    if not condition:
        raise AssertionError(name)


def confusion(scores, labels, threshold):
    z = dict(tp=0, fp=0, fn=0, tn=0)
    for s, y in zip(scores, labels):
        z[('tp' if s >= threshold else 'fn') if y else ('fp' if s >= threshold else 'tn')] += 1
    return z


def choose(scores, labels):
    # Brute-force prediction sets, independent of production's sorted-prefix/bisect.
    values = sorted(set(scores))
    candidates = []
    for i in range(len(values) + 1):
        lo = values[i - 1] if i else 0.
        hi = values[i] if i < len(values) else 1.
        t = (lo + hi) / 2
        if i and t <= lo:
            t = hi if i < len(values) else math.nextafter(lo, math.inf)
        z = confusion(scores, labels, t)
        key = (Fraction(2*z['tp'], max(1, 2*z['tp']+z['fp']+z['fn'])),
               Fraction(z['tp'], max(1, z['tp']+z['fn'])), hi-lo, -t)
        candidates.append((key, t))
    return max(candidates)[1]


def metrics(scores, labels, t):
    z = confusion(scores, labels, t)
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    auc = sum((p > n) + .5*(p == n) for p in pos for n in neg) / (len(pos)*len(neg))
    ap = 0.
    for s in sorted(set(scores), reverse=True):
        same_pos = sum(y for v, y in zip(scores, labels) if v == s)
        selected = [(v, y) for v, y in zip(scores, labels) if v >= s]
        ap += same_pos / len(pos) * sum(y for _, y in selected) / len(selected)
    return {'confusion': z, 'f1': 2*z['tp']/(2*z['tp']+z['fp']+z['fn']),
            'recall': z['tp']/len(pos), 'specificity': z['tn']/len(neg), 'roc_auc': auc, 'pr_auc': ap}


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    manifest = {}
    for line in (DATA/'MANIFEST.sha256').read_text().splitlines():
        expected, name = line.split(None, 1)
        name = name.strip().removeprefix('./')
        check('recovery ' + name, sha(DATA/name) == expected)
        manifest[name] = expected
    check('45 recovery members', len(manifest) == 45)
    check('recovery tar', sha(BASE/'c2_pilot_recovery_20261011.tar') == '3fee6a83031798f30903e015e9680ffbb0533163b687a170c447cfd8420db3c2')
    with tarfile.open(BASE/'c2_pilot_recovery_20261011.tar') as tar:
        members = [m for m in tar if m.isfile()]
        check('tar has 45 payload plus manifest', len(members) == 46)
        for m in members:
            name = '/'.join(Path(m.name).parts[1:])
            check('tar bytes ' + name, hashlib.sha256(tar.extractfile(m).read()).hexdigest() == sha(DATA/name))
    sealpath = DATA/'receipts/c2_seal_20261011.json'
    seal = read(sealpath)
    check('seal SHA', sha(sealpath) == '7d79d1a0d5594fb920002316ad8e7654e7cf252f167c32b7e162fc6688e74156')
    check('prepared SHA', sha(PREP) == seal['official_prepared_sha256'])
    check('plan SHA', sha(PROJECT/'docs/coordination/V_external交付后F1持续推进计划_20261011.md') == seal['plan_sha256'])
    for name, expected in seal['source_sha256'].items():
        check('source '+name, sha(PROJECT/name) == expected)
    check('contract ROI', seal['contract']['roi_loss_weight'] == .5 and seal['roi_loss_weight'] == .5)
    check('range object', seal['range'] == read(DATA/'receipts/c2_range_pilot_20261011.json'))
    check('range human confirmed', seal['range']['human_confirmed'] is True)
    check('review SHA', sha(DATA/'receipts/C2_engineering_review_20261011.json') == seal['engineering_review_sha256'])
    check('engineering SHA', sha(DATA/'receipts/engineering_receipt_20261011.json') == seal['engineering_receipt_sha256'])
    for file in ['c2_preflight_pre_pilot_20261011.json', 'c2_pre_evaluate_20261011.json']:
        p = read(DATA/'receipts'/file)
        check('preflight '+file, p['pass'] is True and p['seal_sha256'] == sha(sealpath)
              and p['prepared_sha256'] == sha(PREP) and p['engineering_review_sha256'] == seal['engineering_review_sha256']
              and p['preflight_tool_sha256'] == sha(PROJECT/'scripts/c2_independent_preflight_20261011/verify_20261011.py'))
    records = {r['file_name']: r for r in read(PREP)['records']}
    scores_by_task, fits = {}, {}
    for task in TASKS:
        root = DATA/'fits'/task
        state, man, receipt, acceptance, scores = [read(root/n) for n in ['state.json', 'train_manifest.json', 'training_receipt.json', 'acceptance_attempt1.json', 'scoring_attempt1/scores.json']]
        check(task+' VERIFIED', state['phase'] == 'VERIFIED' and state['task'] == task)
        check(task+' binding', man['binding'] == state['binding'] and state['binding']['contract'] == seal['contract']
              and state['binding']['execution_seal_sha256'] == sha(sealpath) and state['binding']['source_sha256'] == seal['source_sha256'])
        for name, expected in state['artifacts'].items():
            path = BASE/'fits'/task/name if name == 'last.pt' else root/name
            check(task+' artifact '+name, sha(path) == expected)
        excluded = [2] if task == 'E2' else [int(task[1]), int(task[2])]
        train = sorted(n for n, r in records.items() if r['fold'] not in excluded)
        held = sorted(set(records)-set(train))
        t = man['task']
        check(task+' members isolation', sorted(t['train_members']) == train and sorted(t['held_members']) == held
              and len(t['train_members']) == len(set(train)) and t['excluded_folds'] == excluded)
        expected_updates = math.ceil(len(train)/8)*20
        check(task+' count epochs', receipt['epochs'] == 20 and receipt['members'] == len(train)
              and receipt['updates'] == expected_updates and receipt['image_passes'] == len(train)*20)
        check(task+' runtime', receipt['runtime_lock']['matmul_tf32'] is False and receipt['runtime_lock']['cudnn_tf32'] is False
              and len(receipt['trainable_parameters']) == 34)
        rows = list(csv.DictReader((root/'optimizer_steps.csv').open(encoding='utf8')))
        check(task+' optimizer step count', len(rows) == expected_updates)
        for epoch in range(1, 21):
            epoch_rows = [r for r in rows if int(r['epoch']) == epoch]
            members = [n for r in epoch_rows for n in r['members'].split('|')]
            check(task+' epoch '+str(epoch), Counter(members) == Counter(train))
        for index, row in enumerate(rows):
            warmup = math.ceil(expected_updates*.05)
            factor = (index+1)/warmup if index < warmup else .5*(1+math.cos(math.pi*(index-warmup)/(expected_updates-warmup)))
            check(task+' update '+str(index+1), int(row['step']) == index+1 and math.isfinite(float(row['loss']))
                  and math.isfinite(float(row['grad_norm'])) and abs(float(row['head_lr'])-.001*factor) < 1e-15
                  and abs(float(row['backbone_lr'])-.00001*factor) < 1e-15
                  and int(row['images']) == len(row['members'].split('|')))
        check(task+' acceptance', acceptance['pass'] is True and all(acceptance['checks'].values())
              and acceptance['rgb_replayed'] is True and acceptance['max_rgb_replay_logit_difference'] == 0.
              and acceptance['last_sha256'] == state['artifacts']['last.pt'])
        byname = {r['file_name']: r for r in scores['rows']}
        check(task+' held scores', sorted(byname) == held and len(byname) == len(scores['rows'])
              and scores['last_sha256'] == state['artifacts']['last.pt'])
        for name, row in byname.items():
            logits = row['view_logits']
            check(task+' logit '+name, len(logits) == 21 and all(math.isfinite(v) for v in logits)
                  and row['max_index'] == logits.index(max(logits)) and row['fold'] == records[name]['fold']
                  and abs(row['image_score'] - 1/(1+math.exp(-max(logits)))) < 1e-7)
        scores_by_task[task] = byname
        fits[task] = {'updates': expected_updates, 'image_passes': len(train)*20, 'last_sha256': state['artifacts']['last.pt']}
    roles = read(DATA/'eval/role_scores_20261009.json')
    names = sorted(n for n, r in records.items() if r['fold'] == 2)
    labels = [records[n]['label'] for n in names]
    pool = {}
    for fold in [0, 1, 3, 4]:
        task = 'D'+''.join(str(f) for f in sorted([fold, 2]))
        role = 'inner_o2_i'+str(fold)
        expected = {n: r['image_score'] for n, r in scores_by_task[task].items() if records[n]['fold'] == fold}
        check('role '+role, roles['visual'][role] == expected)
        pool.update(expected)
    check('pool isolation', set(pool) == set(records)-set(names) and len(pool) == 614)
    check('outer scores', roles['visual']['outer_o2'] == {n: scores_by_task['E2'][n]['image_score'] for n in names})
    threshold = choose(list(pool.values()), [records[n]['label'] for n in pool])
    values = [scores_by_task['E2'][n]['image_score'] for n in names]
    result = metrics(values, labels, threshold)
    evaluation = read(DATA/'eval/eval_20261009.json')
    reported = evaluation['outs']['2']['outputs']['V_external']
    check('threshold independent', threshold == reported['threshold'])
    check('confusion independent', result['confusion'] == reported['outer_confusion'])
    check('AUC/AP independent', abs(result['roc_auc']-reported['outer_roc_auc']) < 1e-14 and abs(result['pr_auc']-reported['outer_pr_auc']) < 1e-14)
    prediction_rows = [r for r in csv.DictReader((DATA/'eval/predictions_20261009.csv').open(encoding='utf8')) if r['output'] == 'V_external']
    check('486 predictions', len(prediction_rows) == 486 and {r['file_name'] for r in prediction_rows} == set(names))
    for row in prediction_rows:
        check('prediction '+row['file_name'], int(row['true_label']) == records[row['file_name']]['label']
              and float(row['threshold']) == threshold and float(row['score']) == scores_by_task['E2'][row['file_name']]['image_score'])
    old_eval = read(OLD/'eval_20261009.json')
    check('old pilot SHA', sha(OLD/'eval_20261009.json') == '26e28b1d073e1a5d77c252f8c682e8d0d7365159ce22148126a6ac0fc03be82a')
    old_rows = {r['file_name']: r for r in csv.DictReader((OLD/'predictions_20261009.csv').open(encoding='utf8')) if r['output'] == 'V_external'}
    old_t = old_eval['outs']['2']['outputs']['V_external']['threshold']
    old_values = [float(old_rows[n]['score']) for n in names]
    reference = metrics(old_values, labels, old_t)
    check('reference F1', reference['f1'] == .912850812407681)
    migration = Counter()
    for n, s, old_s, y in zip(names, values, old_values, labels):
        a, b = int(s >= threshold), int(old_s >= old_t)
        migration[('fn_' if y else 'fp_')+('unchanged' if a == b else 'repaired' if a == y else 'new')] += 1
    gate = read(DATA/'receipts/c2_pilot_gate_20261011.json')
    receipt = read(DATA/'eval/c2_evaluate_receipt_20261011.json')
    acceptance = read(DATA/'eval/acceptance_eval_20261009.json')
    for key, path in [('eval_sha256', DATA/'eval/eval_20261009.json'), ('acceptance_sha256', DATA/'eval/acceptance_eval_20261009.json')]:
        check('gate '+key, gate[key] == receipt[key] == sha(path))
    check('gate evaluates correct receipt', gate['c2_evaluate_receipt_sha256'] == sha(DATA/'eval/c2_evaluate_receipt_20261011.json'))
    check('STOP rule', result['f1'] <= reference['f1'] and gate['decision'] == 'STOP_C2' and gate['pass'] is True)
    check('independent acceptance bound', acceptance['pass'] is True and acceptance['eval_sha256'] == sha(DATA/'eval/eval_20261009.json')
          and acceptance['predictions_sha256'] == sha(DATA/'eval/predictions_20261009.csv') and acceptance['checks'] == 4512)
    ledger = read(BASE/'ledger_20261011_closed.json')
    check('closed ledger SHA', sha(BASE/'ledger_20261011_closed.json') == '27822a7e8e1a64bfcc91adc3165923d716521ccfa24bf05b5bf5fcf1a0d99d8c')
    check('all sessions closed', all(s['ended_at_utc'] for s in ledger['sessions']))
    spent = Decimal(ledger['historical_gpu_cny'])
    for session in ledger['sessions']:
        seconds = Decimal(str((datetime.fromisoformat(session['ended_at_utc'])-datetime.fromisoformat(session['started_at_utc'])).total_seconds()))
        spent += seconds*Decimal(session['hourly_gpu_cny'])/Decimal(3600)
    delta = spent-Decimal(seal['range']['range_start_spent_gpu_cny'])
    check('cost within scope', delta <= Decimal(seal['range']['gpu_cap_yuan']))
    check('total within budget', spent < Decimal(ledger['warning_cny']))
    check('update totals', sum(v['updates'] for v in fits.values()) == 6180 and sum(v['image_passes'] for v in fits.values()) == 49120)
    output = {'schema_version': 1, 'scope': 'c2_pilot_independent_review_20261011', 'pass': True,
              'decision': 'REVIEW_PASS_STOP_C2', 'reviewer': 'Codex independent review',
              'cloud_connected': False, 'gpu_used': False, 'additional_training_authorized': False,
              'evidence_archive_complete': True, 'checks_count': len(checks), 'checks': checks,
              'threshold': threshold, 'c2': result, 'reference_v_external': reference,
              'paired_migration': dict(migration), 'fits': fits,
              'cost_estimate_cny': str(spent), 'range_increment_estimate_cny': str(delta),
              'remaining_estimate_cny': str(Decimal(ledger['gpu_limit_cny'])-spent),
              'platform_bill_verified': False, 'platform_poweroff_independently_verified': False,
              'seal_sha256': sha(sealpath), 'gate_sha256': sha(DATA/'receipts/c2_pilot_gate_20261011.json'),
              'ledger_sha256': sha(BASE/'ledger_20261011_closed.json'),
              'boundary': '486-image outer-2 pilot only; no 1100-image score or general ROI conclusion; C1/V_external/N3 unchanged'}
    (OUT/'C2_pilot_review_20261011.json').write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps({k:v for k,v in output.items() if k != 'checks'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
