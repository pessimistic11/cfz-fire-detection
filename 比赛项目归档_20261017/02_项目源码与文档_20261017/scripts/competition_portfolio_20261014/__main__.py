"""CLI for the competition-day CPU candidate portfolio tool.

    python -m scripts.competition_portfolio_20261014 derive --plan PLAN --run-root DIR \
        --out-dir OUT [--merged-receipt RECEIPT] [--candidates V_external,V_official]
    python -m scripts.competition_portfolio_20261014 verify --portfolio-dir DIR --plan PLAN \
        --run-root DIR [--merged-receipt RECEIPT]

Exit codes: 0 pass; 2 input/identity/schema mismatch; 1 unexpected. The tool is CPU-only:
it never runs a visual model, never touches the GPU and never overwrites existing outputs.
"""
import argparse
import sys
import traceback


def _parse_candidates(value):
    if value is None:
        return None
    names = [part.strip() for part in value.split(',') if part.strip() != '']
    if not names:
        raise argparse.ArgumentTypeError('--candidates takes comma-separated names')
    return names


def build_parser():
    parser = argparse.ArgumentParser(prog='competition_portfolio_20261014', description=__doc__)
    sub = parser.add_subparsers(dest='stage', required=True)
    item = sub.add_parser('derive', help='CPU recombination of frozen branch outputs')
    item.add_argument('--plan', required=True)
    item.add_argument('--run-root', required=True)
    item.add_argument('--out-dir', required=True)
    item.add_argument('--merged-receipt',
                      help='mainline merged C1 receipt or directory (referenced as-is)')
    item.add_argument('--candidates', type=_parse_candidates,
                      help='comma-separated subset of the fixed registry (default: all)')
    item = sub.add_parser('verify', help='independent CPU re-derivation of portfolio outputs')
    item.add_argument('--portfolio-dir', required=True)
    item.add_argument('--plan', required=True)
    item.add_argument('--run-root', required=True)
    item.add_argument('--merged-receipt')
    return parser


def main(argv=None):
    from scripts.competition_execution_20261014.common import EXIT_INPUT, EXIT_OK, InputError
    args = build_parser().parse_args(argv)
    try:
        if args.stage == 'derive':
            from .derive_stage import derive_stage
            derive_stage(plan_path=args.plan, run_root=args.run_root, out_dir=args.out_dir,
                         merged_receipt=args.merged_receipt, candidates=args.candidates)
        else:
            from .verify_stage import verify_stage
            verify_stage(portfolio_dir=args.portfolio_dir, plan_path=args.plan,
                         run_root=args.run_root, merged_receipt=args.merged_receipt)
        return EXIT_OK
    except InputError as exc:
        print('InputError: ' + str(exc), file=sys.stderr)
        return EXIT_INPUT
    except Exception as exc:  # unexpected: report and fail loudly, never silently pass
        traceback.print_exc()
        print('Unexpected %s: %s' % (type(exc).__name__, exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
