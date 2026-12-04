"""CLI for the seven Stage-A subcommands with the frozen exit codes 0/2/3/4."""
import argparse
import sys

from . import accept, calibrate, common, detector, fits, prepare, predict, seal, verify


def build_parser():
    parser = argparse.ArgumentParser(prog='python -m scripts.f1_candidate_delivery_20261007',
                                     description='F1 candidate production delivery (Stage A)')
    sub = parser.add_subparsers(dest='command', required=True)

    item = sub.add_parser('prepare')
    for key in ('project', 'weights', 'yolo-initial', 'p3-labels', 'statistics-dir', 'out'):
        item.add_argument('--' + key, required=True)
    item.add_argument('--reference-prepared')
    item.add_argument('--predictions-csv')
    item.add_argument('--role-scores')

    item = sub.add_parser('calibrate')
    item.add_argument('--statistics-dir', required=True)
    item.add_argument('--labels-csv', required=True)
    item.add_argument('--out', required=True)
    item.add_argument('--predictions-csv')
    item.add_argument('--role-scores')

    item = sub.add_parser('verify')
    for key in ('prepared', 'calibration', 'weights', 'yolo-initial', 'out'):
        item.add_argument('--' + key, required=True)
    item.add_argument('--project')
    item.add_argument('--environment-scope', default='local', choices=['local', 'execution'])
    item.add_argument('--reference-prepared')

    item = sub.add_parser('seal')
    for key in ('prepared', 'calibration', 'verification', 'out'):
        item.add_argument('--' + key, required=True)
    item.add_argument('--budget-range')
    item.add_argument('--ledger')

    item = sub.add_parser('fit-final')
    for key in ('seal', 'task', 'out', 'project', 'prepared', 'calibration', 'yolo-initial'):
        item.add_argument('--' + key, required=True)
    item.add_argument('--weights')
    item.add_argument('--cache')
    item.add_argument('--old-prepared')
    item.add_argument('--ledger')
    item.add_argument('--device', type=int, default=0)
    item.add_argument('--cache-verify-limit', type=int)

    item = sub.add_parser('accept')
    for key in ('seal', 'prepared', 'calibration', 'fits-root', 'weights', 'samples', 'out'):
        item.add_argument('--' + key, required=True)
    item.add_argument('--device', default='cuda')

    item = sub.add_parser('predict')
    item.add_argument('--pack', required=True)
    item.add_argument('--images', required=True)
    item.add_argument('--out', required=True)
    item.add_argument('--device', default='cuda')
    item.add_argument('--batch', type=int)
    return parser


def dispatch(args):
    if args.command == 'prepare':
        return prepare.run(args.project, args.weights, args.yolo_initial, args.p3_labels,
                           args.statistics_dir, args.out, args.reference_prepared, args.predictions_csv,
                           args.role_scores)
    if args.command == 'calibrate':
        return calibrate.run(args.statistics_dir, args.labels_csv, args.out, args.predictions_csv,
                             args.role_scores)
    if args.command == 'verify':
        return verify.run(args.prepared, args.calibration, args.weights, args.yolo_initial, args.out,
                          project=args.project, env_scope=args.environment_scope,
                          reference_prepared=args.reference_prepared)
    if args.command == 'seal':
        return seal.run(args.prepared, args.calibration, args.verification, args.out,
                        budget_range=args.budget_range, ledger=args.ledger)
    if args.command == 'fit-final':
        return fits.run(args.task, args.seal, args.out, project=args.project, weights=args.weights,
                        yolo_initial=args.yolo_initial, prepared=args.prepared, calibration=args.calibration,
                        cache_root=args.cache, old_prepared=args.old_prepared, ledger=args.ledger,
                        device=args.device, cache_verify_limit=args.cache_verify_limit)
    if args.command == 'accept':
        return accept.run(args.seal, args.prepared, args.calibration, args.fits_root, args.weights,
                          args.samples, args.out, device=args.device)
    if args.command == 'predict':
        source = __import__('pathlib').Path(args.images)
        if source.is_dir():
            images = sorted(path for path in source.iterdir()
                            if path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'})
        else:
            images = [__import__('pathlib').Path(item) for item in common.read(source)]
        return predict.run(args.pack, images, args.out, device=args.device, batch=args.batch)
    raise common.InputError('Unknown command: ' + str(args.command))


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        dispatch(args)
        return common.EXIT_OK
    except common.DeliveryError as exc:
        print(f'{args.command}: {type(exc).__name__}: {exc}', file=sys.stderr)
        return exc.exit_code
    except FileExistsError as exc:
        print(f'{args.command}: preserve existing artifact: {exc}', file=sys.stderr)
        return common.EXIT_INPUT
    except Exception as exc:  # noqa: BLE001 - unexpected failures are still non-zero, never silent
        print(f'{args.command}: unexpected failure: {type(exc).__name__}: {exc}', file=sys.stderr)
        return common.EXIT_ENVIRONMENT


if __name__ == '__main__':
    sys.exit(main())
