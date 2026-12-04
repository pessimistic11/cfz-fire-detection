"""prepare -> evaluate -> accept -> summary, explicit paths and stop codes."""
import argparse
import os
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '1'
from .common import DEFAULT_RUN, IntegrityError

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('prepare','evaluate','accept','summary'))
    parser.add_argument('--run-root', type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    try:
        if args.stage == 'prepare':
            from .pipeline import prepare
            prepare(args.run_root)
        elif args.stage == 'evaluate':
            from .pipeline import evaluate
            evaluate(args.run_root)
        elif args.stage == 'accept':
            from .acceptance import accept
            accept(args.run_root)
        else:
            from .summary import summary
            summary(args.run_root)
    except (IntegrityError, FileExistsError, FileNotFoundError) as e:
        print(type(e).__name__ + ': ' + str(e))
        return 20
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
