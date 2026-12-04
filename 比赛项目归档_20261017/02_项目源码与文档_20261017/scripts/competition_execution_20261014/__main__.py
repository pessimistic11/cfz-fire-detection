"""CLI for the competition-day external shard dispatcher.

    python -m scripts.competition_execution_20261014 plan   --mode formal ...
    python -m scripts.competition_execution_20261014 verify --plan PLAN --manifest M \
        --package PKG --out-dir DIR --python PY [--acceptance R.json]
    python -m scripts.competition_execution_20261014 run    --plan PLAN --manifest M \
        --package PKG --run-root DIR --python PY [--acceptance R.json] [--shards 0,1]
    python -m scripts.competition_execution_20261014 resume --plan PLAN --manifest M \
        --package PKG --from-root OLD --run-root NEW --python PY [--acceptance R.json]
    python -m scripts.competition_execution_20261014 merge  --plan PLAN --run-root DIR \
        --out-dir OUT [--baseline CSV] [--reference CSV]

Exit codes: 0 pass; 2 input/identity/schema mismatch; 3 frozen entry or shard failure;
4 lock/authorization refusal. Formal plans refuse to run without a valid R acceptance
receipt; this tool never signs one.
"""
import argparse
import json
import sys
import traceback

from .common import (C1_ENTRY_MODULE, C1_PACKAGE_DEFAULT, EXIT_EXECUTION, EXIT_INPUT,
                     EXIT_LOCK, EXIT_OK, TEST_MANIFEST_SHA, ExecutionFailure, InputError,
                     LockRefused)


def _parse_shards(value):
    if value is None:
        return None
    try:
        return [int(part) for part in value.split(',') if part.strip() != '']
    except ValueError as exc:
        raise argparse.ArgumentTypeError('--shards takes comma-separated indices') from exc


def build_parser():
    parser = argparse.ArgumentParser(prog='competition_execution_20261014', description=__doc__)
    sub = parser.add_subparsers(dest='stage', required=True)

    item = sub.add_parser('plan', help='fixed shard layout over a frozen member list')
    item.add_argument('--mode', choices=['formal', 'engineering'], required=True)
    item.add_argument('--manifest')
    item.add_argument('--images-root')
    item.add_argument('--images', help='engineering mode: absolute image-path array JSON')
    item.add_argument('--members', help='engineering mode: names+sha256 spec JSON')
    item.add_argument('--compute-members', action='store_true',
                      help='engineering mode on synthetic data: hash the local images')
    item.add_argument('--split', help='engineering mode: e.g. 16,15')
    item.add_argument('--out', required=True)
    item.add_argument('--expect-count', type=int)
    item.add_argument('--expect-manifest-sha')
    item.add_argument('--package', default=C1_PACKAGE_DEFAULT)

    item = sub.add_parser('verify', help='bind inputs, model, source and environment')
    item.add_argument('--plan', required=True)
    item.add_argument('--manifest')
    item.add_argument('--package', default=C1_PACKAGE_DEFAULT)
    item.add_argument('--out-dir', required=True)
    item.add_argument('--python', required=True)
    item.add_argument('--acceptance')
    item.add_argument('--gpu-mode', choices=['full', 'driver-only'], default='full')
    item.add_argument('--images-root')
    item.add_argument('--skip-images', action='store_true')

    for stage in ('run', 'resume'):
        item = sub.add_parser(stage, help='%s shards through the frozen C1 entry' % stage)
        item.add_argument('--plan', required=True)
        item.add_argument('--manifest')
        item.add_argument('--package', default=C1_PACKAGE_DEFAULT)
        item.add_argument('--run-root', required=True)
        if stage == 'resume':
            item.add_argument('--from-root', required=True)
        item.add_argument('--python', required=True)
        item.add_argument('--acceptance')
        item.add_argument('--shards', type=_parse_shards)
        item.add_argument('--entry-module', default=C1_ENTRY_MODULE)
        item.add_argument('--gpu-mode', choices=['full', 'driver-only'], default='full')
        item.add_argument('--images-root')
        item.add_argument('--skip-images', action='store_true')
        item.add_argument('--device-lock',
                          help='cross-attempt executor guard path (default: fixed B family path)')

    item = sub.add_parser('merge', help='full-set recombination of VERIFIED shards')
    item.add_argument('--plan', required=True)
    item.add_argument('--run-root', required=True)
    item.add_argument('--out-dir', required=True)
    item.add_argument('--baseline', help='equality gate CSV (engineering equivalence)')
    item.add_argument('--reference', help='informational comparison CSV (cloud reference)')
    item.add_argument('--verify-images', action='store_true')
    item.add_argument('--manifest')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.stage == 'plan':
            from .plan_stage import build_plan
            plan = build_plan(mode=args.mode, manifest_path=args.manifest,
                              images_root=args.images_root, images_path=args.images,
                              members_path=args.members, split=([int(part) for part in
                                                                 args.split.split(',')]
                                                                if args.split else None),
                              out_path=args.out, expect_count=args.expect_count,
                              expect_manifest_sha=args.expect_manifest_sha or TEST_MANIFEST_SHA,
                              package=args.package, compute_missing_members=args.compute_members)
            print(json.dumps({'plan': args.out, 'mode': plan['mode'],
                              'shards': plan['shard_count'], 'images': plan['expect_count'],
                              'split': plan['split']}))
        elif args.stage == 'verify':
            from .verify_stage import verify_stage
            verify_stage(plan_path=args.plan, manifest_path=args.manifest, package=args.package,
                         out_dir=args.out_dir, python=args.python, acceptance=args.acceptance,
                         gpu_mode=args.gpu_mode, images_root=args.images_root,
                         skip_images=args.skip_images)
        elif args.stage == 'run':
            from .executor import run_stage
            run_stage(plan_path=args.plan, manifest_path=args.manifest, package=args.package,
                      run_root=args.run_root, python=args.python, acceptance=args.acceptance,
                      shards=args.shards, entry_module=args.entry_module, gpu_mode=args.gpu_mode,
                      images_root=args.images_root, skip_images=args.skip_images,
                      device_lock_path=args.device_lock)
        elif args.stage == 'resume':
            from .executor import resume_stage
            resume_stage(plan_path=args.plan, manifest_path=args.manifest, package=args.package,
                         from_root=args.from_root, run_root=args.run_root, python=args.python,
                         acceptance=args.acceptance, shards=args.shards,
                         entry_module=args.entry_module, gpu_mode=args.gpu_mode,
                         images_root=args.images_root, skip_images=args.skip_images,
                         device_lock_path=args.device_lock)
        else:
            from .merge_stage import merge_stage
            merge_stage(plan_path=args.plan, run_root=args.run_root, out_dir=args.out_dir,
                        baseline=args.baseline, reference=args.reference,
                        verify_images=args.verify_images, manifest_path=args.manifest)
        return EXIT_OK
    except InputError as exc:
        print('InputError: ' + str(exc), file=sys.stderr)
        return EXIT_INPUT
    except ExecutionFailure as exc:
        print('ExecutionFailure: ' + str(exc), file=sys.stderr)
        return EXIT_EXECUTION
    except LockRefused as exc:
        print('LockRefused: ' + str(exc), file=sys.stderr)
        return EXIT_LOCK
    except Exception as exc:  # unexpected: report and fail loudly, never silently pass
        traceback.print_exc()
        print('Unexpected %s: %s' % (type(exc).__name__, exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
