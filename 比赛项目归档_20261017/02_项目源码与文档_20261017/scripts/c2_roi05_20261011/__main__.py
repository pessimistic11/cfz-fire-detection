"""CLI for the C2 branch: engineering battery, sealed pilot fits, evaluation and the gate.

Exit codes follow the delivery contract: 0 pass, 2 input/isolation/schema, 3 environment or
numeric, 4 budget/capacity/authorization. `seal` and every paid stage return 4 until a
human-confirmed C2 range exists; the pilot fits additionally need the reviewing session's
engineering review, which the seal binds. `plan` is a read-only report and starts nothing.
"""
import argparse
import json
import sys
from pathlib import Path

from . import common, engineering as engineering_module
from .common import (CONTRACT, PILOT_GATE_F1, PILOT_TASKS, SCOPE, AuthorizationFailure,
                     DeliveryError, InputError, environment, now_utc, object_sha, read, sha,
                     single_intervention_diff, write)
from scripts.external_visual_adaptation_v2_20261009.common import (EXIT_BUDGET, EXIT_ENVIRONMENT,
                                                                   EXIT_INPUT, EXIT_OK)

GPU_STAGES = ('engineering', 'train', 'evaluate')


def command_plan(args):
    report = {'scope': SCOPE, 'plan': common.PLAN_DOCUMENT,
              'single_intervention_diff': single_intervention_diff(),
              'contract_sha256': object_sha(CONTRACT),
              'roi_loss_weight': CONTRACT['roi_loss_weight'],
              'pilot_tasks': list(PILOT_TASKS), 'pilot_gate_f1_strict': PILOT_GATE_F1,
              'paid_stages': list(GPU_STAGES),
              'gates': {'seal_required': True, 'engineering_review_required': True,
                        'range_required': True,
                        'pilot_only': 'the train command refuses any task outside the five pilots'},
              'formal_training_started': False}
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return report


def command_engineering(args):
    result = engineering_module.run(args)
    print(json.dumps({'C2_ENGINEERING': bool(result['pass']),
                      'cpu_pass': result['cpu_pass'],
                      'gpu': None if result.get('gpu') is None else bool(result['gpu']['pass'])},
                     ensure_ascii=False))
    return result


def command_seal(args):
    out = Path(args.out)
    if out.exists():
        raise InputError('Preserve the existing C2 execution seal: ' + str(out))
    if not args.range:
        raise AuthorizationFailure('A human-confirmed C2 paid range is required before sealing')
    confirm = read(args.range)
    if confirm.get('scope') != SCOPE or confirm.get('human_confirmed') is not True:
        raise AuthorizationFailure('A new human-confirmed C2 paid range is required')
    measured = read(args.engineering)
    if measured.get('pass') is not True or measured.get('scope') != SCOPE + '_engineering':
        raise InputError('A passing C2 engineering receipt is required')
    if measured.get('formal_training_started') is not False:
        raise InputError('The engineering receipt is not a pre-training receipt')
    root = Path(args.project).resolve() if args.project else Path(__file__).resolve().parents[2]
    from .lifecycle import identity, prepared_sha, require_review
    binding = {'official_prepared_sha256': prepared_sha(args.prepared),
               'weights_sha256': sha(Path(args.weights) / 'model.safetensors'),
               'config_sha256': sha(Path(args.weights) / 'config.json'),
               'reference_head_sha256': sha(args.reference_head),
               'external_encoder_sha256': sha(args.external_encoder),
               'official_cache_manifest_sha256': sha(Path(args.cache) / 'manifest.json'),
               'engineering_receipt_sha256': sha(args.engineering),
               'roi_loss_weight': CONTRACT['roi_loss_weight'],
               'contract_sha256': object_sha(CONTRACT)}
    if measured.get('contract_sha256') != binding['contract_sha256']:
        raise AuthorizationFailure('The engineering receipt contract differs from the C2 contract')
    # The seal must bind the exact inputs the engineering battery ran against; a swapped
    # initialization, cache, head or dataset can never ride on this receipt.
    measured_inputs = verify_engineering_inputs(measured, binding)
    binding['engineering_inputs_sha256'] = object_sha(measured_inputs)
    binding['v2_anchor_csv_sha256'] = measured_inputs.get('v2_steps_csv_sha256')
    expected_review = {**identity(root), 'contract_sha256': binding['contract_sha256'],
                       'roi_loss_weight': binding['roi_loss_weight'],
                       'engineering_receipt_sha256': binding['engineering_receipt_sha256']}
    require_review(args.engineering_review, 'C2_ENGINEERING', expected_review)
    binding['engineering_review_sha256'] = sha(args.engineering_review)
    admission = common.budget_admission(args.ledger, confirm['forecast_hours'],
                                        confirm['hourly_gpu_cny'], kind='research',
                                        scope_authorized=True)
    from scripts.metric_advancement_execution_20261007.budget import money
    if money(confirm['forecast_hours']) * money(confirm['hourly_gpu_cny']) > money(confirm['gpu_cap_yuan']):
        raise AuthorizationFailure('Forecast exceeds the confirmed C2 range cap')
    if 'official' not in confirm.get('allowed_stages', []):
        raise AuthorizationFailure('The confirmed C2 range does not include the official stage')
    seal = {'schema_version': 1, 'scope': SCOPE + '_execution', 'pass': True, 'stage': 'official',
            'plan': common.PLAN_DOCUMENT, 'source_sha256': common.package_sources(root),
            'plan_sha256': sha(root / common.PLAN_DOCUMENT), 'contract': CONTRACT,
            'budget': admission, 'range': confirm, **binding,
            'formal_training_started': False, 'created_at_utc': now_utc()}
    write(out, seal)
    print(json.dumps({'SEALED': True, 'scope': seal['scope'], 'binding': sorted(binding)},
                     ensure_ascii=False))
    return seal


def command_train(args):
    from . import train as train_module
    from .lifecycle import validate_seal
    if args.task not in PILOT_TASKS:
        raise AuthorizationFailure('The C2 release covers the five pilot tasks only: ' + str(args.task))
    if not args.seal:
        raise AuthorizationFailure('C2 fits require a C2 execution seal')
    seal_document = common.require_sealed_execution(args.seal)
    validate_seal(seal_document, project=args.project, stage='official', prepared=args.prepared,
                  weights=args.weights)
    common.budget_admission(args.ledger, args.forecast_hours, args.hourly_gpu_cny,
                            kind='research', scope_authorized=True)
    from scripts.metric_advancement_execution_20261007 import budget
    ledger = budget.load_json(args.ledger)
    active = [session for session in ledger['sessions'] if session.get('ended_at_utc') is None]
    if len(active) != 1 or budget.money(active[0]['hourly_gpu_cny']) != budget.money(args.hourly_gpu_cny):
        raise AuthorizationFailure('One active billing session at the actual hourly price is required')
    confirm = seal_document['range']
    current = budget.spent(ledger) + budget.money(ledger.get('historical_gpu_cny', 0))
    baseline = budget.money(confirm.get('range_start_spent_gpu_cny', ledger.get('historical_gpu_cny', 0)))
    forecast = budget.money(args.forecast_hours) * budget.money(args.hourly_gpu_cny)
    if current - baseline + forecast > budget.money(confirm['gpu_cap_yuan']):
        raise AuthorizationFailure('The confirmed C2 range cannot cover this fit and recovery')
    if budget.money(args.hourly_gpu_cny) != budget.money(confirm['hourly_gpu_cny']):
        raise AuthorizationFailure('The actual hourly price differs from the confirmed range')
    state = train_module.run(weights=args.weights, prepared=args.prepared, out=args.out,
                             task_id=args.task, images_root=args.images_root, project=args.project,
                             cache_root=args.cache, external_encoder=args.external_encoder,
                             reference_head=args.reference_head, seal=args.seal, ledger=args.ledger,
                             forecast_hours=args.forecast_hours, hourly_gpu_cny=args.hourly_gpu_cny)
    print(json.dumps({'TASK': args.task, 'phase': state.get('phase')}, ensure_ascii=False))
    return state


def verify_engineering_inputs(measured, binding, lock=None):
    """The engineering receipt must have run against the exact seal-time and frozen inputs.

    Compares the receipt's recorded inputs against the seal-time files and the frozen
    protocol inputs_lock, and requires the passing GPU battery, the frozen anchor task and
    anchor length and a VERIFIED v2 (0.25) anchor reference fit. A swapped initialization,
    cache, head, dataset or anchor CSV can never ride on this receipt, and a short or
    failed battery is refused before any seal is written.
    """
    measured_inputs = measured.get('inputs') or {}
    for key in ('weights_sha256', 'config_sha256', 'official_prepared_sha256',
                'official_cache_manifest_sha256', 'external_encoder_sha256',
                'reference_head_sha256'):
        if measured_inputs.get(key) != binding[key]:
            raise AuthorizationFailure('The engineering battery ran against different inputs: ' + key)
    lock = common.inputs_lock() if lock is None else lock
    for key, expected in sorted(lock.items()):
        if expected is None:
            raise InputError('The C2 protocol inputs_lock is missing: ' + key)
        if measured_inputs.get(key) != expected:
            raise AuthorizationFailure('The engineering inputs differ from the frozen inputs_lock: ' + key)
    if not measured_inputs.get('v2_steps_csv_sha256'):
        raise AuthorizationFailure('The engineering receipt does not bind the anchor CSV')
    if measured_inputs.get('anchor_task') != common.ANCHOR_TASK:
        raise AuthorizationFailure('The engineering anchor task differs from the frozen anchor')
    if int(measured_inputs.get('anchor_steps') or 0) < common.ANCHOR_STEPS:
        raise AuthorizationFailure('The engineering anchor is shorter than the frozen anchor')
    gpu = measured.get('gpu') or {}
    if gpu.get('pass') is not True:
        raise AuthorizationFailure('The engineering receipt lacks a passing GPU battery')
    anchor = gpu.get('anchor') or {}
    if anchor.get('pass') is not True or int(anchor.get('steps') or 0) < common.ANCHOR_STEPS:
        raise AuthorizationFailure('The engineering anchor did not pass at the frozen length')
    reference = gpu.get('reference_fit') or {}
    if reference.get('pass') is not True or reference.get('state_phase') != 'VERIFIED' \
            or reference.get('contract_roi_loss_weight') != 0.25:
        raise AuthorizationFailure('The anchor reference fit is not a VERIFIED v2 (0.25) fit')
    update = gpu.get('update_c2_050') or {}
    if update.get('pass') is not True:
        raise AuthorizationFailure('The direct 0.50 update evidence did not pass')
    return measured_inputs


def verify_pilot_fits(fits_root, seal_path, prepared):
    """Every pilot fit must be a VERIFIED C2 fit under this seal, its inputs and its task.

    Re-checks, before any scoring: the task and VERIFIED phase, the C2 contract (ROI 0.50),
    the current source identity, the seal's own binding (including the engineering input
    binding), the train manifest against the state binding and against the frozen task
    membership (train/held members and counts), and every recorded artifact byte.
    """
    from .data import official_task_expectations
    from .lifecycle import identity
    seal = read(seal_path)
    expected = {'prepared_sha256': seal.get('official_prepared_sha256'),
                'weights_sha256': seal.get('weights_sha256'),
                'config_sha256': seal.get('config_sha256'),
                'cache_manifest_sha256': seal.get('official_cache_manifest_sha256'),
                'reference_head_sha256': seal.get('reference_head_sha256'),
                'external_encoder_sha256': seal.get('external_encoder_sha256'),
                'execution_seal_sha256': sha(seal_path)}
    if not seal.get('engineering_inputs_sha256') or not seal.get('v2_anchor_csv_sha256'):
        raise AuthorizationFailure('The seal does not bind the engineering inputs')
    identity_now = identity()
    records = read(Path(prepared) / 'data_manifest.json')['records']
    expectations = official_task_expectations(records)
    detail = {}
    verified = []
    for task in PILOT_TASKS:
        fit = Path(fits_root) / task
        state = read(fit / 'state.json')
        if state.get('task') != task or state.get('phase') != 'VERIFIED':
            raise AuthorizationFailure('Pilot fit is not VERIFIED: ' + task)
        binding = state.get('binding') or {}
        if object_sha(binding.get('contract')) != object_sha(CONTRACT):
            raise AuthorizationFailure('Pilot fit contract is not the C2 contract: ' + task)
        if object_sha(binding.get('source_sha256')) != identity_now['source_binding_sha256']:
            raise AuthorizationFailure('Pilot fit was produced by different sources: ' + task)
        for key, value in expected.items():
            if binding.get(key) != value:
                raise AuthorizationFailure('Pilot fit binding differs from the seal: %s/%s'
                                           % (task, key))
        manifest = read(fit / 'train_manifest.json')
        if (manifest.get('task') or {}).get('task') != task:
            raise AuthorizationFailure('Train manifest task differs: ' + task)
        if object_sha(manifest.get('binding')) != object_sha(binding):
            raise AuthorizationFailure('Train manifest binding differs from the state: ' + task)
        row, want = manifest.get('task') or {}, expectations[task]
        for key in ('train_members', 'held_members'):
            if list(row.get(key) or []) != list(want[key]):
                raise AuthorizationFailure('Train manifest %s differ from the frozen task: %s'
                                           % (key, task))
        for key in ('n_train', 'n_held', 'updates', 'n_train_rois'):
            if row.get(key) != want[key]:
                raise AuthorizationFailure('Train manifest %s differs from the frozen task: %s'
                                           % (key, task))
        artifacts = state.get('artifacts') or {}
        required = {'last.pt', 'train_manifest.json', 'training_receipt.json',
                    'optimizer_steps.csv', state.get('score_path')}
        if not required <= set(artifacts):
            raise AuthorizationFailure('VERIFIED state is missing required artifact bindings: ' + task)
        for name, digest in artifacts.items():
            if not (fit / name).is_file() or sha(fit / name) != digest:
                raise AuthorizationFailure('Fit artifact changed or missing: %s/%s' % (task, name))
        detail[task] = {'state_sha256': sha(fit / 'state.json'),
                        'manifest_sha256': sha(fit / 'train_manifest.json'),
                        'last_pt_sha256': artifacts.get('last.pt'),
                        'score_path': state.get('score_path'),
                        'n_train': want['n_train'], 'n_held': want['n_held'],
                        'updates': want['updates']}
        verified.append(task)
    return {'fits': verified, 'seal_sha256': sha(seal_path),
            'source_binding_sha256': identity_now['source_binding_sha256'],
            'contract_sha256': object_sha(CONTRACT),
            'roi_loss_weight': CONTRACT['roi_loss_weight'], 'fits_detail': detail}


def command_evaluate(args):
    from scripts.external_visual_adaptation_v2_20261009 import accept as v2_accept
    from scripts.external_visual_adaptation_v2_20261009 import evaluate as v2_evaluate
    verified = verify_pilot_fits(args.fits, args.seal, args.prepared)
    report = v2_evaluate.evaluate(prepared=args.prepared, fits_root=args.fits, out=args.out,
                                  yn_role_scores=args.role_scores, old_role_scores=args.role_scores,
                                  pilot=True)
    acceptance = v2_accept.accept_eval(prepared=args.prepared, fits_root=args.fits,
                                       eval_dir=args.out, yn_role_scores=args.role_scores,
                                       pilot=True)
    gate = report.get('pilot_gate') or {}
    c2_f1 = gate.get('v_external_f1')
    if c2_f1 is None:
        raise InputError('The C2 evaluation lacks the outer-2 metrics')
    decision = 'CONTINUE_C2' if c2_f1 > PILOT_GATE_F1 else 'STOP_C2'
    # The C2 identity receipt: the C2 continuation gate reads only the outer-2 V_external
    # F1 from this receipt, never the old v2 "F1 or AUC" gate.
    receipt = {'schema_version': 1, 'scope': SCOPE + '_evaluation',
               'pass': acceptance.get('pass') is True, 'pilot': True,
               'outer': gate.get('outer', 2),
               'contract_sha256': verified['contract_sha256'],
               'roi_loss_weight': verified['roi_loss_weight'],
               'source_binding_sha256': verified['source_binding_sha256'],
               'seal_sha256': verified['seal_sha256'],
               'fits': verified['fits'], 'fits_detail': verified['fits_detail'],
               'eval_sha256': sha(Path(args.out) / 'eval_20261009.json'),
               'acceptance_sha256': sha(Path(args.out) / 'acceptance_eval_20261009.json'),
               'c2_outer2_f1': c2_f1, 'c2_outer2_roc_auc': gate.get('v_external_roc_auc'),
               'c2_outer2_confusion': gate.get('v_external_confusion'),
               'reference_v_external_outer2_f1': PILOT_GATE_F1, 'decision': decision,
               'rule': 'the C2 continuation gate reads only the outer-2 V_external F1: '
                       'strictly above 0.912850812407681 continues; ROC-AUC never crosses it',
               'created_at_utc': now_utc()}
    write(Path(args.out) / 'c2_evaluate_receipt_20261011.json', receipt)
    print(json.dumps({'evaluated_outers': report.get('evaluated_outers'),
                      'verified_fits': verified['fits'],
                      'acceptance_pass': acceptance.get('pass'),
                      'C2_GATE': decision, 'c2_outer2_f1': c2_f1}, ensure_ascii=False))
    return {'report': report, 'acceptance': acceptance, 'verified_fits': verified,
            'c2_receipt': receipt}


def command_pilot_gate(args):
    evaluation = Path(args.evaluation)
    receipt_path = evaluation / 'c2_evaluate_receipt_20261011.json'
    if not receipt_path.is_file():
        raise InputError('The C2 evaluation receipt is required; the C2 gate reads only the F1')
    c2_receipt = read(receipt_path)
    if c2_receipt.get('scope') != SCOPE + '_evaluation' or c2_receipt.get('pilot') is not True:
        raise InputError('C2 evaluation receipt scope')
    if c2_receipt.get('eval_sha256') != sha(evaluation / 'eval_20261009.json') \
            or c2_receipt.get('acceptance_sha256') != sha(evaluation / 'acceptance_eval_20261009.json'):
        raise InputError('C2 evaluation receipt does not bind the evaluation files')
    if c2_receipt.get('contract_sha256') != object_sha(CONTRACT) \
            or c2_receipt.get('roi_loss_weight') != CONTRACT['roi_loss_weight']:
        raise InputError('C2 evaluation receipt contract identity')
    report = read(evaluation / 'eval_20261009.json')
    acceptance = read(evaluation / 'acceptance_eval_20261009.json')
    if report.get('pilot') is not True or acceptance.get('pilot') is not True:
        raise InputError('A pilot evaluation directory is required')
    if acceptance.get('pass') is not True or c2_receipt.get('pass') is not True:
        raise AuthorizationFailure('Pilot acceptance did not pass; the gate cannot be signed')
    if acceptance.get('eval_sha256') != sha(evaluation / 'eval_20261009.json'):
        raise InputError('Accepted evaluation file changed')
    reference_verified = False
    if args.reference_eval:
        reference = read(Path(args.reference_eval) / 'eval_20261009.json')
        measured_reference = reference.get('pilot_gate', {}).get('v_external_f1')
        if measured_reference != PILOT_GATE_F1:
            raise InputError('Reference pilot F1 differs from the frozen value: ' + repr(measured_reference))
        reference_verified = True
    gate = report.get('pilot_gate') or {}
    c2_f1 = c2_receipt.get('c2_outer2_f1')
    if c2_f1 is None or c2_f1 != gate.get('v_external_f1'):
        raise InputError('The C2 evaluation receipt does not match the evaluation report')
    decision = 'CONTINUE_C2' if c2_f1 > PILOT_GATE_F1 else 'STOP_C2'
    receipt = {'schema_version': 1, 'scope': SCOPE + '_pilot_gate', 'pass': True,
               'decision': decision, 'outer': gate.get('outer', 2),
               'c2_outer2_f1': c2_f1, 'c2_outer2_roc_auc': gate.get('v_external_roc_auc'),
               'c2_outer2_confusion': gate.get('v_external_confusion'),
               'reference_v_external_outer2_f1': PILOT_GATE_F1,
               'reference_source': str(Path(args.reference_eval).resolve()) if args.reference_eval else None,
               'reference_verified': reference_verified,
               'rule': 'strictly above the reference F1 continues; at or below stops and seals the negative evidence',
               'c2_evaluate_receipt_sha256': sha(receipt_path),
               'eval_sha256': sha(evaluation / 'eval_20261009.json'),
               'acceptance_sha256': sha(evaluation / 'acceptance_eval_20261009.json'),
               'finished_at_utc': now_utc()}
    write(args.out, receipt)
    print(json.dumps({'PILOT_GATE': decision, 'c2_outer2_f1': c2_f1,
                      'reference_f1': PILOT_GATE_F1}, ensure_ascii=False))
    return receipt


def command_ledger(args):
    from scripts.metric_advancement_execution_20261007 import budget
    if args.action == 'init':
        # The C2 branch reuses the existing 2026-10-11 ledger with its accumulated cost;
        # creating a fresh zero-balance ledger is explicitly unsupported.
        raise InputError('The C2 branch reuses the existing ledger; creating a new ledger is unsupported')
    if args.action == 'start':
        budget.open_session(args.ledger, args.session_id, args.at_utc, args.hourly_gpu_cny,
                            args.billing_evidence, args.price_evidence)
    elif args.action == 'stop':
        budget.close_session(args.ledger, args.session_id, args.at_utc, args.shutdown_evidence)
    ledger = budget.load_json(args.ledger)
    total = budget.spent(ledger) + budget.money(ledger.get('historical_gpu_cny', 0))
    print(json.dumps({'spent_gpu_cny_estimate': str(total), 'platform_bill': False,
                      'sessions': ledger['sessions'],
                      'remaining_gpu_cny': str(budget.GPU_LIMIT - total)}))
    return ledger


def build_parser():
    parser = argparse.ArgumentParser(prog='python -m scripts.c2_roi05_20261011',
                                     description='C2 branch (official-stage ROI weight 0.50)')
    sub = parser.add_subparsers(dest='command', required=True)

    sub.add_parser('plan')

    item = sub.add_parser('engineering')
    for key in ('weights', 'prepared', 'cache', 'external-encoder', 'reference-head',
                'images-root', 'v2-steps-csv', 'out'):
        item.add_argument('--' + key, required=True)
    item.add_argument('--anchor-steps', type=int, default=common.ANCHOR_STEPS)
    item.add_argument('--limit', type=int, default=24)

    item = sub.add_parser('seal')
    for key in ('engineering', 'engineering-review', 'range', 'ledger', 'weights', 'prepared',
                'cache', 'external-encoder', 'reference-head', 'out'):
        item.add_argument('--' + key, required=True)
    item.add_argument('--project')

    item = sub.add_parser('train')
    item.add_argument('--task', required=True)
    for key in ('seal', 'ledger', 'weights', 'prepared', 'cache', 'external-encoder',
                'reference-head', 'images-root', 'out'):
        item.add_argument('--' + key, required=True)
    item.add_argument('--forecast-hours', type=float, required=True)
    item.add_argument('--hourly-gpu-cny', type=float, required=True)
    item.add_argument('--project')

    item = sub.add_parser('evaluate')
    for key in ('prepared', 'fits', 'role-scores', 'out', 'seal'):
        item.add_argument('--' + key, required=True)

    item = sub.add_parser('pilot-gate')
    item.add_argument('--evaluation', required=True)
    item.add_argument('--reference-eval')
    item.add_argument('--out', required=True)

    item = sub.add_parser('ledger')
    item.add_argument('--ledger', required=True)
    item.add_argument('--action', choices=['init', 'start', 'stop', 'status'], required=True)
    item.add_argument('--session-id')
    item.add_argument('--at-utc')
    item.add_argument('--hourly-gpu-cny')
    item.add_argument('--billing-evidence')
    item.add_argument('--price-evidence')
    item.add_argument('--shutdown-evidence')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == 'plan':
            command_plan(args)
        elif args.command == 'engineering':
            command_engineering(args)
        elif args.command == 'seal':
            command_seal(args)
        elif args.command == 'train':
            command_train(args)
        elif args.command == 'evaluate':
            command_evaluate(args)
        elif args.command == 'pilot-gate':
            command_pilot_gate(args)
        elif args.command == 'ledger':
            command_ledger(args)
        return EXIT_OK
    except DeliveryError as exc:
        print(f'{args.command}: {type(exc).__name__}: {exc}', file=sys.stderr)
        return exc.exit_code
    except FileExistsError as exc:
        print(f'{args.command}: preserve existing artifact: {exc}', file=sys.stderr)
        return EXIT_INPUT
    except Exception as exc:  # noqa: BLE001 - unexpected failures stay non-zero and loud
        print(f'{args.command}: unexpected failure: {type(exc).__name__}: {exc}', file=sys.stderr)
        return EXIT_ENVIRONMENT


if __name__ == '__main__':
    sys.exit(main())
