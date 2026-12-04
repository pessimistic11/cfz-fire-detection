"""CLI for the external branch: the local stages plus explicit gates for the paid stages.

Exit codes follow the delivery contract: 0 pass, 2 input/isolation/schema, 3 environment or
numeric, 4 budget/capacity/authorization. `seal` and every GPU stage return 4 until a
human-confirmed range exists, which is the plan's stop condition rather than a failure.
"""
import argparse
import json
import sys
from pathlib import Path

from . import checks, common, schema
from .adapter import open_prefix, receipt_path
from .common import (CONTRACT, EXTERNAL_NAMESPACE, EXTERNAL_TASK, OFFICIAL_NAMESPACE, OFFICIAL_TASK,
                     AuthorizationFailure, EnvironmentFailure, EXIT_BUDGET, EXIT_ENVIRONMENT,
                     EXIT_INPUT, EXIT_OK, DeliveryError, environment, now_utc, object_sha, read,
                     require_sealed_execution, sha, write)
from scripts.f1_candidate_delivery_20261007.common import budget_range_admission
from .schema import (validate_allowlist, validate_external_prepared, validate_official_prepared)

GPU_STAGES = ('pretrain', 'train', 'score', 'evaluate', 'accept', 'fit-final', 'predict')


def _records_from(prepared, namespace):
    manifest = read(Path(prepared) / 'data_manifest.json')
    records = manifest['records']
    if namespace == OFFICIAL_NAMESPACE:
        validate_official_prepared(prepared)
    return records


def command_allowlist(args):
    official_names = None
    if args.official_prepared:
        official_names = [record['file_name'] for record
                          in read(Path(args.official_prepared) / 'data_manifest.json')['records']]
    summary = validate_allowlist(args.allowlist, official_names=official_names)
    print(json.dumps({'ALLOWLIST_OK': True, **summary}, ensure_ascii=False))
    return summary


def command_prepare(args):
    out = Path(args.out)
    if out.exists():
        raise common.InputError('Preserve the existing external preparation: ' + str(out))
    official_names = [record['file_name'] for record
                      in read(Path(args.official_prepared) / 'data_manifest.json')['records']]
    allowlist = validate_allowlist(args.allowlist, official_names=official_names)
    manifest = read(args.external_prepared)
    external = validate_external_prepared(manifest)
    official = validate_official_prepared(args.official_prepared)
    from .common import refuse_collisions
    refuse_collisions([record['file_name'] for record in manifest['records']], official_names)
    capacity = common.disk_admission(args.disk_path)
    out.mkdir(parents=True)
    receipt = {'schema_version': 1, 'scope': common.SCOPE + '_prepare', 'pass': True,
               'allowlist': allowlist, 'allowlist_sha256': sha(args.allowlist),
               'external_prepared': external, 'external_prepared_sha256': sha(args.external_prepared),
               'official_prepared': official,
               'official_prepared_sha256': sha(Path(args.official_prepared) / 'data_manifest.json'),
               'namespaces': {OFFICIAL_NAMESPACE: official['members'], EXTERNAL_NAMESPACE: external['members']},
               'capacity': capacity, 'collisions_checked': True,
               'formal_training_started': False, 'finished_at_utc': now_utc()}
    write(out / 'external_prepare_receipt_20261007.json', receipt)
    print(json.dumps({'EXTERNAL_PREPARED': True, 'members': external['members'],
                      'free_bytes': capacity['free_bytes']}, ensure_ascii=False))
    return receipt


def command_cache(args):
    out = Path(args.out)
    if out.exists():
        raise common.InputError('Preserve the existing prefix attempt: ' + str(out))
    out.mkdir(parents=True)
    prepared = Path(args.prepared)
    records = _records_from(prepared, args.namespace)
    allowlist_members = None
    if args.namespace == EXTERNAL_NAMESPACE:
        document = read(args.allowlist) if args.allowlist else None
        if document is None:
            raise common.InputError('The external namespace needs its published allowlist')
        allowlist_members = [row['member_id'] for row in document['rows']]
    reader, receipt = open_prefix(args.cache, prepared, args.weights, records, namespace=args.namespace,
                                  allowlist_members=allowlist_members,
                                  verify_all=args.verify_all, limit=args.limit)
    receipt['items'] = len(records)
    write(receipt_path(out, args.namespace), receipt)
    print(json.dumps({'PREFIX_REUSED': args.namespace, 'items': len(records),
                      'tensor_files_verified': receipt['tensor_files_verified']}, ensure_ascii=False))
    return receipt


def command_verify(args):
    out = Path(args.out)
    if out.exists():
        raise common.InputError('Preserve the existing verification receipt: ' + str(out))
    allowlist = validate_allowlist(args.allowlist)
    external = validate_external_prepared(read(args.external_prepared))
    official = validate_official_prepared(args.official_prepared)
    results = checks.run_all()
    if not all(item['pass'] for item in results):
        raise common.InputError('External interface checks failed: '
                                + ','.join(item['name'] for item in results if not item['pass']))
    receipt = {'schema_version': 1, 'scope': common.SCOPE + '_verification', 'pass': True,
               'allowlist_sha256': sha(args.allowlist), 'external_prepared_sha256': sha(args.external_prepared),
               'official_prepared_sha256': sha(Path(args.official_prepared) / 'data_manifest.json'),
               'allowlist': allowlist, 'external_prepared': external, 'official_prepared': official,
               'interface_checks': results, 'checks_sha256': object_sha(results),
               'environment': environment(args.environment_scope), 'environment_scope': args.environment_scope,
               'contract': CONTRACT, 'formal_training_started': False, 'finished_at_utc': now_utc()}
    write(out, receipt)
    print(json.dumps({'EXTERNAL_VERIFIED_LOCAL': True, 'checks': len(results)}, ensure_ascii=False))
    return receipt


def command_seal(args):
    out = Path(args.out)
    if out.exists():
        raise common.InputError('Preserve the existing execution seal: ' + str(out))
    receipt = read(args.verification)
    if receipt.get('scope') != common.SCOPE + '_verification' or receipt.get('pass') is not True:
        raise common.InputError('External verification receipt required (run verify first)')
    admission = budget_range_admission(args.budget_range)
    seal = {'schema_version': 1, 'scope': common.SCOPE + '_execution', 'pass': True,
            'tasks': list(common.TASKS), 'verification_sha256': sha(args.verification),
            'checks_sha256': receipt['checks_sha256'], 'contract': CONTRACT,
            'budget': admission, 'formal_training_started': False, 'created_at_utc': now_utc()}
    write(out, seal)
    print('EXTERNAL_SEALED ' + seal['scope'])
    return seal


def command_plan(args):
    """Read-only report of the remaining paid stages; never starts work."""
    report = {'scope': common.SCOPE, 'local_stages_done': ['allowlist', 'prepare', 'cache', 'verify'],
              'paid_stages': list(GPU_STAGES),
              'gates': {'budget_range_required': True, 'seal_required': True,
                        'min_new_free_bytes': common.MIN_NEW_FREE_BYTES,
                        'external_prefix_bytes': common.EXTERNAL_PREFIX_BYTES},
              'plan_numbers': {'external_stage_hours': [2, 4], 'external_stage_yuan': [3.76, 7.52],
                               'external_full_hours': [6, 10], 'external_full_yuan': [11.28, 18.80],
                               'note': 'plan §9 estimates; the range is confirmed by the owner, never by this CLI'},
              'formal_training_started': False}
    print(json.dumps(report, ensure_ascii=False))
    return report


def _gpu_stage(args):
    require_sealed_execution(args.seal, args.budget_range)
    raise EnvironmentFailure('The ' + args.stage + ' GPU stage implementation lands with the sealed '
                             'external environment; local scope ends at prepare/cache/verify/seal')


def build_parser():
    parser = argparse.ArgumentParser(prog='python -m scripts.external_visual_adaptation_20261007',
                                     description='External initialization branch (Stage D/E local part)')
    sub = parser.add_subparsers(dest='command', required=True)

    item = sub.add_parser('allowlist')
    item.add_argument('--allowlist', required=True)
    item.add_argument('--official-prepared')

    item = sub.add_parser('prepare')
    for key in ('allowlist', 'external-prepared', 'official-prepared', 'out', 'disk-path'):
        item.add_argument('--' + key, required=True)

    item = sub.add_parser('cache')
    for key in ('cache', 'prepared', 'weights', 'namespace', 'out'):
        item.add_argument('--' + key, required=True)
    item.add_argument('--allowlist')
    item.add_argument('--limit', type=int)
    item.add_argument('--verify-all', action='store_true')

    item = sub.add_parser('verify')
    for key in ('allowlist', 'external-prepared', 'official-prepared', 'out'):
        item.add_argument('--' + key, required=True)
    item.add_argument('--environment-scope', default='local', choices=['local', 'execution'])

    item = sub.add_parser('seal')
    item.add_argument('--verification', required=True)
    item.add_argument('--out', required=True)
    item.add_argument('--budget-range')

    sub.add_parser('plan')

    for stage in GPU_STAGES:
        item = sub.add_parser(stage)
        item.add_argument('--seal')
        item.add_argument('--budget-range')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == 'allowlist':
            command_allowlist(args)
        elif args.command == 'prepare':
            command_prepare(args)
        elif args.command == 'cache':
            command_cache(args)
        elif args.command == 'verify':
            command_verify(args)
        elif args.command == 'seal':
            command_seal(args)
        elif args.command == 'plan':
            command_plan(args)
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
