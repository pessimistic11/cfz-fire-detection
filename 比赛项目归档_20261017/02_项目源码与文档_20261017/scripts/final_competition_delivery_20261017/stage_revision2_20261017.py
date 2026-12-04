"""Create a new delivery attempt; preserve the already accepted first ZIP."""
import hashlib
import json
from pathlib import Path
import shutil

OLD = Path('F:/AI/fire_project/dist/competition_final_submission_20261017/attempt1_20261017/fire_recognition_final_delivery_20261017')
WORK = Path('F:/AI/fire_project/dist/competition_final_submission_20261017/attempt2_train_repro_20261017')
ROOT = WORK / 'fire_recognition_final_delivery_rev2_20261017'


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    ROOT.mkdir(parents=True, exist_ok=False)
    for line in (OLD / 'SHA256SUMS_20261017.txt').read_text(encoding='utf-8').splitlines():
        expected, name = line.split('  ', 1)
        source, target = OLD / name, ROOT / name
        if sha(source) != expected:
            raise ValueError('Old release changed: ' + name)
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open('rb') as incoming, target.open('xb') as outgoing:
            shutil.copyfileobj(incoming, outgoing, 4 * 1024 * 1024)
        if sha(target) != expected:
            raise ValueError('Copy changed: ' + name)
    for name in ('reproduce_training_20261017.py', 'predict_retrained_20261017.py'):
        shutil.copyfile(Path(__file__).parent / name, ROOT / name)
    print(ROOT, flush=True)


if __name__ == '__main__':
    main()
