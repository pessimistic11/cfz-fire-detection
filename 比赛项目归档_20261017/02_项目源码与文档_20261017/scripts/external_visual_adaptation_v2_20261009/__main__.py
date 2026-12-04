"""CLI for the external v2 branch: local stages, gated paid stages, dispatch and packaging.

Exit codes follow the delivery contract: 0 pass, 2 input/isolation/schema, 3 environment or
numeric, 4 budget/capacity/authorization. `seal` and every GPU stage return 4 until a
human-confirmed range exists, which is the plan's stop condition rather than a failure.
`dispatch` is dry-run by default and starts nothing; `plan` is a read-only report.
"""
import argparse
import json
import sys
from pathlib import Path

from . import checks, common, data, inputs as inputs_module, schedule
from .common import (CONTRACT, EXIT_BUDGET, EXIT_ENVIRONMENT, EXIT_INPUT, EXIT_OK, EXTERNAL_TASK,
                     EXTERNAL_NAMESPACE, OFFICIAL_NAMESPACE, PILOT_TASKS, PRODUCTION_TASK, SCOPE,
                     AuthorizationFailure, DeliveryError, environment, now_utc, object_sha, read,
                     require_sealed_execution, sha, write)

GPU_STAGES = ('engineering', 'cache', 'pretrain', 'train', 'score', 'evaluate', 'accept',
              'fit-final', 'predict', 'accept-pack', 'benchmark-dual')


def command_inputs(args):
    manifest = inputs_module.verify_inputs(args.project, official_images=not args.skip_images,
                                          path_map=args.path_map, images_root=args.images_root)
    path = inputs_module.write_inputs_manifest(manifest, args.out)
    print(json.dumps({'INPUTS_VERIFIED': manifest['pass'], 'items': len(manifest['items']),
                      'sha256': path}, ensure_ascii=False))
    return manifest


def command_reference_head(args):
    result = inputs_module.build_reference_head(args.weights, args.out)
    print(json.dumps({'REFERENCE_HEAD': result['head_initial_sha256'],
                      'tensors': sorted(result['tensors'])}, ensure_ascii=False))
    return result


def command_prepare_external(args):
    out = Path(args.out)
    if out.exists():
        raise common.InputError('Preserve the existing external preparation: ' + str(out))
    official_names = [record['file_name'] for record in
                      data.official_records(args.official_prepared)]
    source_root = Path(args.source_root)
    if not (source_root / 'images').is_dir() or not (source_root / 'labels').is_dir():
        raise common.InputError('The external source root must hold images/ and labels/')
    manifest = data.build_external_prepared(args.allowlist, source_root, official_names)
    capacity = common.disk_admission(args.disk_path)
    out.mkdir(parents=True)
    write(out / 'data_manifest.json', manifest)
    receipt = {'schema_version': 1, 'scope': SCOPE + '_prepare', 'pass': True,
               'external_prepared_sha256': sha(out / 'data_manifest.json'),
               'allowlist_sha256': sha(args.allowlist), 'capacity': capacity,
               'counts': manifest['counts'], 'fire_with_smoke_boxes': manifest['fire_with_smoke_boxes'],
               'fire_boxes_total': manifest['fire_boxes_total'],
               'smoke_boxes_total': manifest['smoke_boxes_total'],
               'official_collisions_checked': True, 'formal_training_started': False,
               'finished_at_utc': now_utc()}
    write(out / 'external_prepare_receipt_20261009.json', receipt)
    print(json.dumps({'EXTERNAL_PREPARED': True, 'members': len(manifest['records']),
                      'mixed': manifest['fire_with_smoke_boxes']}, ensure_ascii=False))
    return receipt


def command_unpack_source(args):
    result = inputs_module.unpack_external_source(args.tar, args.out)
    print(json.dumps({'UNPACKED': True, **result}, ensure_ascii=False))
    return result


def command_verify(args):
    out = Path(args.out)
    if out.exists():
        raise common.InputError('Preserve the existing verification receipt: ' + str(out))
    summary = {'allowlist': None, 'external_prepared': None, 'official_prepared': None}
    if args.allowlist:
        summary['allowlist'] = data.validate_allowlist(args.allowlist)
    if args.external_prepared:
        summary['external_prepared'] = data.validate_external_prepared(
            read(Path(args.external_prepared) / 'data_manifest.json'))
    if args.official_prepared:
        manifest = data.validate_official_prepared(args.official_prepared)
        summary['official_prepared'] = {'members': len(manifest['records'])}
        from .tasks import verify_task_matrix
        summary['task_matrix'] = verify_task_matrix(manifest['records'])
        summary['task_matrix'].pop('tasks', None)
    results = checks.run_all()
    if not all(item['pass'] for item in results):
        raise common.InputError('Interface checks failed: '
                                + ','.join(item['name'] for item in results if not item['pass']))
    if args.environment_scope == 'execution':
        # The execution receipt must record the actual protocol runtime; apply the frozen
        # startup (seeds + both TF32 flags off) exactly as every training process does, then
        # record what the process actually runs with.
        from scripts.local_visual_adaptation_20261006.model import set_seed
        set_seed(CONTRACT['seed'])
    receipt = {'schema_version': 1, 'scope': SCOPE + '_verification', 'pass': True,
               'inputs': summary, 'interface_checks': results, 'checks_sha256': object_sha(results),
               'environment': environment(args.environment_scope), 'environment_scope': args.environment_scope,
               'contract': CONTRACT, 'formal_training_started': False, 'finished_at_utc': now_utc()}
    if args.external_prepared:
        receipt['external_prepared_sha256'] = sha(Path(args.external_prepared) / 'data_manifest.json')
    if args.official_prepared:
        receipt['official_prepared_sha256'] = sha(Path(args.official_prepared) / 'data_manifest.json')
    write(out, receipt)
    print(json.dumps({'VERIFIED_LOCAL': True, 'checks': len(results)}, ensure_ascii=False))
    return receipt


def command_seal(args):
    out = Path(args.out)
    if out.exists():
        raise common.InputError('Preserve the existing execution seal: ' + str(out))
    receipt = read(args.verification)
    if receipt.get('scope') != SCOPE + '_verification' or receipt.get('pass') is not True:
        raise common.InputError('A local verification receipt is required (run verify first)')
    if receipt.get('environment_scope') != 'execution':
        raise common.InputError('Seal needs an execution-scope verification receipt')
    if not args.budget_range:
        raise AuthorizationFailure('A human-confirmed paid range is required before sealing')
    confirm = read(args.budget_range)
    if confirm.get('scope') != SCOPE or confirm.get('human_confirmed') is not True:
        raise AuthorizationFailure('A new human-confirmed v2 paid range is required')
    admission = common.budget_admission(args.ledger, confirm['forecast_hours'], confirm['hourly_gpu_cny'],
        kind='production' if args.stage == 'production' else 'research', scope_authorized=True)
    from scripts.metric_advancement_execution_20261007.budget import money
    if money(confirm['forecast_hours']) * money(confirm['hourly_gpu_cny']) > money(confirm['gpu_cap_yuan']):
        raise AuthorizationFailure('Forecast exceeds the confirmed range cap')
    from .lifecycle import STAGES, identity, prepared_sha, require_review, accepted_evaluation
    stage = args.stage
    if stage != 'engineering' and stage not in confirm.get('allowed_stages', []):
        raise AuthorizationFailure('Paid range does not include ' + stage)
    binding = {}
    for key in ('official_prepared', 'external_prepared', 'reference_head', 'external_encoder'):
        if args.__dict__.get(key):
            binding[key + '_sha256'] = (prepared_sha(args.__dict__[key]) if key.endswith('prepared')
                                       else sha(args.__dict__[key]))
            if key.endswith('prepared') and key + '_sha256' in receipt:
                if receipt[key + '_sha256'] != binding[key + '_sha256']:
                    raise common.InputError('Verified prepared changed: ' + key)
    for key in ('official_cache', 'external_cache'):
        if args.__dict__.get(key):
            manifest = Path(args.__dict__[key]) / 'manifest.json'
            if not manifest.is_file():
                raise common.InputError('Seal cache binding needs an existing manifest: ' + str(manifest))
            binding[key + '_manifest_sha256'] = sha(manifest)
    weights = Path(args.weights)
    if not (weights / 'model.safetensors').is_file() or not (weights / 'config.json').is_file():
        raise common.InputError('Seal needs the base vision weights directory: ' + str(weights))
    binding['weights_sha256'] = sha(weights / 'model.safetensors')
    binding['config_sha256'] = sha(weights / 'config.json')
    root = Path(args.project).resolve() if args.project else Path(__file__).resolve().parents[2]
    plan_path = root / common.PLAN_DOCUMENT
    if not plan_path.is_file():
        raise common.InputError('Seal needs the plan document in the project tree: ' + str(plan_path))
    binding['plan_sha256'] = sha(plan_path)
    binding['source_sha256'] = common.package_sources(root)
    if stage in ('external', 'official', 'production'):
        required = ('official_prepared_sha256', 'external_prepared_sha256',
                    'reference_head_sha256', 'official_cache_manifest_sha256',
                    'external_cache_manifest_sha256')
        if any(key not in binding for key in required):
            raise common.InputError('Training seal must bind both datasets/caches and the reference head')
        evidence = {}
        for namespace, path in (('external2000', args.engineering_external),
                                ('official1100', args.engineering_official)):
            if not path:
                raise common.InputError('Training seal needs both actual engineering receipts')
            measured = read(path)
            if measured.get('pass') is not True or measured.get('namespace') != namespace:
                raise common.InputError('Engineering receipt namespace/pass')
            if measured.get('source_binding_sha256') != identity(root)['source_binding_sha256']:
                raise common.InputError('Engineering receipt source changed')
            if not measured.get('throughput', {}).get('pass'):
                raise common.InputError('Actual cached 96-image/12-update serial throughput is required')
            if namespace == 'official1100' and measured.get('old_anchor_check', {}).get('pass') is not True:
                raise common.InputError('Old D/E reloaded checkpoint anchors must pass')
            evidence[namespace] = sha(path)
        binding['engineering_receipt_sha256'] = evidence
    if stage in ('official', 'production'):
        if not args.external_encoder:
            raise common.InputError('Official seal needs the verified external initialization')
        fit = Path(args.external_encoder).parent
        state = read(fit / 'state.json')
        if state.get('phase') != 'VERIFIED' or state.get('task') != EXTERNAL_TASK:
            raise common.InputError('Initialization must be the VERIFIED external fit')
        if state.get('artifacts', {}).get('last.pt') != binding['external_encoder_sha256']:
            raise common.InputError('Initialization artifact changed')
        r1_binding = {**identity(root), 'external_encoder_sha256': binding['external_encoder_sha256']}
        review = require_review(args.review, 'R1' if stage == 'official' else 'R3',
                                r1_binding if stage == 'official' else {
                                    **r1_binding, **accepted_evaluation(args.evaluation, pilot=False)[1]})
        binding['review_sha256'] = sha(args.review)
        if args.dual_receipt:
            admitted = schedule.validate_dual_receipt(args.dual_receipt,project=root,
                external_encoder=args.external_encoder,reference_head=args.reference_head,cache_root=args.official_cache)
            if review.get('bindings',{}).get('dual_benchmark_sha256') != admitted['admission_sha256']:
                raise AuthorizationFailure('The independent review did not approve this dual benchmark')
            binding['dual_benchmark_sha256'] = admitted['admission_sha256']
    if stage == 'production':
        from .production import validate_production_gate
        validate_production_gate(args.evaluation, args.candidate)
        if args.candidate not in review.get('approved_candidates', []):
            raise AuthorizationFailure('R3 did not approve this output for production')
        binding['candidate'] = args.candidate
        binding['evaluation_directory'] = str(Path(args.evaluation).resolve())
    seal = {'schema_version': 1, 'scope': SCOPE + '_execution', 'pass': True,
            'stage': stage,
            'plan': common.PLAN_DOCUMENT, 'verification_sha256': sha(args.verification),
            'checks_sha256': receipt['checks_sha256'], 'contract': CONTRACT,
            'budget': admission, 'range': confirm, **binding,
            'formal_training_started': False, 'created_at_utc': now_utc()}
    write(out, seal)
    print(json.dumps({'SEALED': True, 'scope': seal['scope'],
                      'binding': sorted(binding)}, ensure_ascii=False))
    return seal


def command_plan(args):
    report = {'scope': SCOPE, 'local_stages': ['inputs', 'reference-head', 'prepare-external',
                                               'unpack-source', 'verify', 'dispatch', 'recovery', 'pack'],
              'paid_stages': list(GPU_STAGES), 'pilot_tasks': list(PILOT_TASKS),
              'rest_tasks': list(common.REST_TASKS), 'production_task': PRODUCTION_TASK,
              'external_task': EXTERNAL_TASK,
              'gates': {'seal_required': True, 'min_new_free_bytes': common.MIN_NEW_FREE_BYTES,
                        'external_prefix_bytes': common.EXTERNAL_PREFIX_BYTES,
                        'pilot_gate': common.PILOT_GATE},
              'formal_training_started': False}
    print(json.dumps(report, ensure_ascii=False))
    return report


def command_dispatch(args):
    plan = schedule.dispatch_plan(runs_root=args.runs_root, tasks=args.tasks.split(',') if args.tasks else None,
                                  owner_id=args.owner, phase=args.phase)
    print(json.dumps(plan, ensure_ascii=False, indent=1))
    return plan


def command_owner(args):
    record = schedule.owner_guard(args.runs_root, args.owner, force=args.force)
    print(json.dumps(record, ensure_ascii=False))
    return record


def command_ledger(args):
    from scripts.metric_advancement_execution_20261007 import budget
    if args.action == 'init':
        return common.new_ledger(args.ledger)
    if args.action == 'start':
        budget.open_session(args.ledger, args.session_id, args.at_utc, args.hourly_gpu_cny,
                            args.billing_evidence, args.price_evidence)
    elif args.action == 'stop':
        budget.close_session(args.ledger, args.session_id, args.at_utc, args.shutdown_evidence)
    ledger = budget.load_json(args.ledger)
    total = budget.spent(ledger) + budget.money(ledger.get('historical_gpu_cny', 0))
    print(json.dumps({'spent_gpu_cny_estimate': str(total), 'platform_bill': False,
                      'sessions': ledger['sessions'], 'remaining_gpu_cny':str(budget.GPU_LIMIT-total)}))
    return ledger


def command_recovery(args):
    from . import recovery as recovery_module
    paths = read(args.paths_file) if args.paths_file else args.paths.split(',')
    index = recovery_module.member_index(paths, root=args.root)
    write(str(args.out) + '.index.json', index)
    packed = recovery_module.build_recovery_tar(index, args.out, root=args.root)
    recovery_module.verify_recovery_tar(args.out, index)
    print(json.dumps({'RECOVERY_INDEX': len(index['members']), **packed},
                     ensure_ascii=False))
    return index


def command_pack(args):
    from . import pack as pack_module
    manifest = pack_module.build_upload_package(project=args.project, out_dir=args.out,
                                                runbook=args.runbook, tests=args.tests)
    print(json.dumps({'PACKED': True, 'members': len(manifest['members']),
                      'package_sha256': manifest['package_sha256']}, ensure_ascii=False))
    return manifest


def command_unpack_battery(args):
    from . import pack as pack_module
    result = pack_module.unpack_and_battery(args.tar, args.work, python=args.python, manifest_path=args.manifest)
    print(json.dumps(result, ensure_ascii=False))
    return result


def _gpu_stage(args):
    """GPU stages: seal + budget, then the real implementation (never a placeholder exit)."""
    if args.command in ('engineering', 'cache', 'pretrain', 'train', 'score', 'evaluate', 'accept',
                        'fit-final', 'predict', 'accept-pack', 'benchmark-dual'):
        seal_document = require_sealed_execution(args.seal)
        from .lifecycle import validate_seal, identity, require_review, accepted_evaluation
        stage = ('engineering' if args.command in ('engineering', 'cache') else
                 'external' if args.command in ('pretrain','benchmark-dual') or args.task == EXTERNAL_TASK else
                 'production' if args.command in ('fit-final', 'accept-pack') else 'official')
        validate_seal(seal_document, project=args.project, stage=stage, prepared=args.prepared,
                      namespace=args.namespace or (EXTERNAL_NAMESPACE if stage == 'external' else OFFICIAL_NAMESPACE),
                      weights=args.weights)
        from .common import budget_admission
        budget_admission(args.ledger, args.forecast_hours, args.hourly_gpu_cny,
                         kind='production' if stage == 'production' else 'research', scope_authorized=True)
        confirm = seal_document['range']
        from scripts.metric_advancement_execution_20261007 import budget
        ledger = budget.load_json(args.ledger)
        active = [session for session in ledger['sessions'] if session.get('ended_at_utc') is None]
        if len(active) != 1 or budget.money(active[0]['hourly_gpu_cny']) != budget.money(args.hourly_gpu_cny):
            raise AuthorizationFailure('One active billing session at the actual hourly price is required')
        current = budget.spent(ledger) + budget.money(ledger.get('historical_gpu_cny', 0))
        baseline = budget.money(confirm.get('range_start_spent_gpu_cny', ledger.get('historical_gpu_cny', 0)))
        forecast = budget.money(args.forecast_hours) * budget.money(args.hourly_gpu_cny)
        if current - baseline + forecast > budget.money(confirm['gpu_cap_yuan']):
            raise AuthorizationFailure('Confirmed paid range cannot cover this stage and recovery')
        if budget.money(args.hourly_gpu_cny) != budget.money(confirm['hourly_gpu_cny']):
            raise AuthorizationFailure('Actual hourly price differs from the confirmed paid range')
        if stage == 'official' and args.task in common.REST_TASKS:
            _, eval_binding = accepted_evaluation(args.evaluation, pilot=True)
            require_review(args.review, 'R2', {**identity(args.project), **eval_binding,
                'external_encoder_sha256': sha(args.external_encoder)})
    if args.command == 'engineering':
        from . import engineering as engineering_module
        return engineering_module.run(args)
    if args.command == 'benchmark-dual':
        from .dual_benchmark import run
        if not args.owner or not args.runs_root:
            raise common.InputError('Dual benchmark needs the registered owner/runs-root')
        schedule.owner_guard(args.runs_root,args.owner)
        return run(args)
    if args.command == 'cache':
        from . import cache as cache_module
        records = read(Path(args.prepared) / 'data_manifest.json')['records']
        if not Path(args.cache).exists():
            if args.namespace != EXTERNAL_NAMESPACE or not args.images_root:
                raise common.InputError('New external cache needs its actual RGB images root')
            common.disk_admission(args.cache if Path(args.cache).exists() else Path(args.cache).parent)
            cache_module.extract_prefix(records, args.images_root, args.weights, args.cache,
                namespace=args.namespace, prepared_sha256=sha(Path(args.prepared) / 'data_manifest.json'))
        if args.namespace == EXTERNAL_NAMESPACE:
            allowlist = read(args.allowlist)
            members = [row['member_id'] for row in allowlist['rows']]
            reader, receipt = cache_module.open_prefix_cache(
                args.cache, args.prepared, args.weights, records, namespace=args.namespace,
                allowlist_members=members, verify_all=args.verify_all, limit=args.limit)
        else:
            reader, receipt = cache_module.open_prefix_cache(
                args.cache, args.prepared, args.weights, records, namespace=args.namespace,
                verify_all=args.verify_all, limit=args.limit)
        write(Path(args.out) / f'prefix_reuse_receipt_{args.namespace}_20261009.json', receipt)
        return receipt
    if args.command in ('pretrain', 'train', 'score', 'accept', 'fit-final'):
        from . import train as train_module
        task_id = (EXTERNAL_TASK if args.command == 'pretrain' else
                   PRODUCTION_TASK if args.command == 'fit-final' else args.task)
        if args.command == 'fit-final':
            from .production import validate_production_gate
            validate_production_gate(args.evaluation, args.candidate)
            if seal_document.get('candidate') != args.candidate:
                raise AuthorizationFailure('Production candidate differs from the R3/seal approval')
            if not args.pack_out or not args.role_scores or (args.candidate == 'F_external' and not args.yn_pack):
                raise common.InputError('Final fitting requires pack-out, role-scores and the F output YN package')
            if Path(args.pack_out).exists():
                raise common.InputError('Final package already exists; preserve it and finish acceptance separately')
        if not args.owner or not args.runs_root:
            raise common.InputError('Training entry needs the registered owner and runs-root')
        schedule.owner_guard(args.runs_root, args.owner)
        slots = schedule.validate_dual_receipt(args.dual_receipt,project=args.project,
            external_encoder=args.external_encoder,reference_head=args.reference_head,cache_root=args.cache)
        if slots['maximum']==2 and seal_document.get('dual_benchmark_sha256')!=slots['admission_sha256']:
            raise AuthorizationFailure('Execution seal did not bind the reviewed dual benchmark')
        with schedule.training_slot(args.runs_root, args.owner, task_id, **slots):
            schedule.claim_task(args.runs_root, task_id, args.owner)
            try:
                state = train_module.run(
                    weights=args.weights, prepared=args.prepared, out=args.out, task_id=task_id,
                    images_root=args.images_root, project=args.project, cache_root=args.cache,
                    external_encoder=args.external_encoder, reference_head=args.reference_head,
                    seal=args.seal, ledger=args.ledger, forecast_hours=args.forecast_hours,
                    hourly_gpu_cny=args.hourly_gpu_cny)
            finally:
                schedule.release_task(args.runs_root, task_id, args.owner)
        if args.command == 'fit-final':
            from .production import finalize
            finalize(args, state)
        return state
    if args.command == 'evaluate':
        from . import evaluate as evaluate_module
        report = evaluate_module.evaluate(
            prepared=args.prepared, fits_root=args.fits, out=args.out,
            yn_role_scores=args.role_scores, old_role_scores=args.role_scores,
            pilot=args.pilot)
        from . import accept as accept_module
        acceptance = accept_module.accept_eval(prepared=args.prepared, fits_root=args.fits,
                                               eval_dir=args.out, yn_role_scores=args.role_scores,
                                               pilot=args.pilot)
        return {'evaluated_outers': report['evaluated_outers'], 'acceptance': acceptance}
    if args.command == 'accept-pack':
        from .production import accept_pack
        return accept_pack(args.pack, read(args.images), args.out)
    if args.command == 'predict':
        from . import predict as predict_module
        images = [Path(item) for item in read(args.images)] if args.images.endswith('.json') \
            else sorted(path for path in Path(args.images).iterdir() if path.is_file())
        return predict_module.run(args.pack, images, args.out, device=args.device)


def build_parser():
    parser = argparse.ArgumentParser(prog='python -m scripts.external_visual_adaptation_v2_20261009',
                                     description='External v2 branch (D-Fire initialization)')
    sub = parser.add_subparsers(dest='command', required=True)

    item = sub.add_parser('inputs')
    item.add_argument('--project', required=True)
    item.add_argument('--out', required=True)
    item.add_argument('--skip-images', action='store_true')
    item.add_argument('--path-map')
    item.add_argument('--images-root')

    item = sub.add_parser('reference-head')
    item.add_argument('--weights', required=True)
    item.add_argument('--out', required=True)

    item = sub.add_parser('anchors')
    for key in ('old-fits', 'prepared', 'role-scores', 'out'):
        item.add_argument('--' + key, required=True)

    item = sub.add_parser('prepare-external')
    for key in ('allowlist', 'source-root', 'official-prepared', 'out', 'disk-path'):
        item.add_argument('--' + key, required=True)

    item = sub.add_parser('unpack-source')
    item.add_argument('--tar', required=True)
    item.add_argument('--out', required=True)

    item = sub.add_parser('verify')
    item.add_argument('--allowlist')
    item.add_argument('--external-prepared')
    item.add_argument('--official-prepared')
    item.add_argument('--out', required=True)
    item.add_argument('--environment-scope', default='local', choices=['local', 'execution'])

    item = sub.add_parser('seal')
    item.add_argument('--verification', required=True)
    item.add_argument('--budget-range')
    item.add_argument('--ledger')
    item.add_argument('--out', required=True)
    item.add_argument('--weights', required=True)
    item.add_argument('--project')
    item.add_argument('--stage', choices=['engineering', 'external', 'official', 'production'], default='engineering')
    item.add_argument('--engineering-external')
    item.add_argument('--engineering-official')
    item.add_argument('--review')
    item.add_argument('--evaluation')
    item.add_argument('--candidate', choices=['V_external', 'F_external'])
    item.add_argument('--dual-receipt')
    for key in ('official_prepared', 'external_prepared', 'reference_head', 'external_encoder',
                'official_cache', 'external_cache'):
        item.add_argument('--' + key.replace('_', '-'), '--' + key, dest=key)

    sub.add_parser('plan')

    item = sub.add_parser('dispatch')
    item.add_argument('--runs-root', required=True)
    item.add_argument('--owner', required=True)
    item.add_argument('--phase', default='pilot', choices=['pilot', 'rest', 'all'])
    item.add_argument('--tasks')

    item = sub.add_parser('owner')
    item.add_argument('--runs-root', required=True)
    item.add_argument('--owner', required=True)
    item.add_argument('--force', action='store_true')

    item = sub.add_parser('ledger')
    item.add_argument('--ledger', required=True)
    item.add_argument('--action', choices=['init','start','stop','status'], required=True)
    item.add_argument('--session-id')
    item.add_argument('--at-utc')
    item.add_argument('--hourly-gpu-cny')
    item.add_argument('--billing-evidence')
    item.add_argument('--price-evidence')
    item.add_argument('--shutdown-evidence')

    item = sub.add_parser('recovery')
    group = item.add_mutually_exclusive_group(required=True)
    group.add_argument('--paths')
    group.add_argument('--paths-file')
    item.add_argument('--root', required=True)
    item.add_argument('--out', required=True)

    item = sub.add_parser('pack')
    item.add_argument('--project', required=True)
    item.add_argument('--out', required=True)
    item.add_argument('--runbook', required=True)
    item.add_argument('--tests', required=True)

    item = sub.add_parser('unpack-battery')
    item.add_argument('--tar', required=True)
    item.add_argument('--work', required=True)
    item.add_argument('--python', default=sys.executable)
    item.add_argument('--manifest')

    for stage in GPU_STAGES:
        item = sub.add_parser(stage)
        item.add_argument('--seal')
        item.add_argument('--ledger')
        item.add_argument('--forecast-hours', type=float)
        item.add_argument('--hourly-gpu-cny', type=float)
        item.add_argument('--project')
        item.add_argument('--weights')
        item.add_argument('--prepared')
        item.add_argument('--cache')
        item.add_argument('--images-root')
        item.add_argument('--out')
        item.add_argument('--task')
        item.add_argument('--namespace', choices=list(common.NAMESPACES))
        item.add_argument('--allowlist')
        item.add_argument('--external-encoder')
        item.add_argument('--reference-head')
        item.add_argument('--fits')
        item.add_argument('--role-scores')
        item.add_argument('--pack')
        item.add_argument('--images')
        item.add_argument('--device', default='cuda')
        item.add_argument('--pilot', action='store_true')
        item.add_argument('--verify-all', action='store_true')
        item.add_argument('--limit', type=int)
        item.add_argument('--review')
        item.add_argument('--evaluation')
        item.add_argument('--candidate', choices=['V_external', 'F_external'])
        item.add_argument('--runs-root')
        item.add_argument('--owner')
        item.add_argument('--pack-out')
        item.add_argument('--yn-pack')
        item.add_argument('--accept-images')
        item.add_argument('--anchors')
        item.add_argument('--anchors-root')
        item.add_argument('--measure-throughput', action='store_true')
        item.add_argument('--dual-receipt')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == 'inputs':
            command_inputs(args)
        elif args.command == 'reference-head':
            command_reference_head(args)
        elif args.command == 'anchors':
            from .engineering import build_anchor_manifest
            build_anchor_manifest(args.old_fits, args.prepared, args.role_scores, args.out)
        elif args.command == 'prepare-external':
            command_prepare_external(args)
        elif args.command == 'unpack-source':
            command_unpack_source(args)
        elif args.command == 'verify':
            command_verify(args)
        elif args.command == 'seal':
            command_seal(args)
        elif args.command == 'plan':
            command_plan(args)
        elif args.command == 'dispatch':
            command_dispatch(args)
        elif args.command == 'owner':
            command_owner(args)
        elif args.command == 'ledger':
            command_ledger(args)
        elif args.command == 'recovery':
            command_recovery(args)
        elif args.command == 'pack':
            command_pack(args)
        elif args.command == 'unpack-battery':
            command_unpack_battery(args)
        elif args.command == 'predict':
            from . import predict as predict_module
            images = [Path(item) for item in read(args.images)] if args.images.endswith('.json') else sorted(
                path for path in Path(args.images).iterdir() if path.is_file())
            predict_module.run(args.pack, images, args.out, device=args.device)
        else:
            _gpu_stage(args)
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
