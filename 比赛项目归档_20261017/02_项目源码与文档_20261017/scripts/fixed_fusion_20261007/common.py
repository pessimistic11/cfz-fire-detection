"""Shared IO and integrity contract, never importing the old P3 runner."""
from __future__ import annotations
import csv
import hashlib
import json
import math
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
RECOVERED = Path('F:/AI/fire_project/runs/metric_advancement_cloud_results_20261003')
SOURCE = RECOVERED / 'extracted/run_attempt2'
DEFAULT_RUN = Path('F:/AI/fire_project/runs/fixed_fusion_20261007/attempt1')
N3 = Path('F:/AI/fire_project/c_drive_archive_20260830/runs/n3_20260820/recovered/extracted/n3_runs_20260820/calibration/pooled_oof_predictions.csv')
SEEDS = (20260721, 20260722, 20260723)
CORE = {
    PROJECT / 'train/train_image.json': '47bdc7d7bcd4a94d8bdb532e25722121b6e36746a1dd2718f0aa620e957b6c4c',
    PROJECT / 'train/train_coco.json': '990a3853354b03ed626e8226fa0565792af9239d580a82c38cb81194125c8e33',
    PROJECT / 'data/n3_20260820/official1100_grouped_folds.csv': '30b9510b4b0f81cf6a1bcdbf41cdc71374090a78d6965c4cbc24c0c7e6b3a55d',
    PROJECT / 'configs/frozen_candidates/20260830_n3_submission_baseline.json': '15c1f598a9b8d34140e1c0aacbd7c45c6e1cf38c32c586a7892b2440b872ef87',
    N3: 'dcecd4abb0adf8ea61d521d63317dc43d5824665a6a1baa65d5d0c2943bf88d0',
}
OWN_SOURCE_FILES = ('__init__.py', '__main__.py', 'common.py', 'threshold.py', 'pipeline.py', 'acceptance.py', 'summary.py')

class IntegrityError(ValueError):
    """A malformed or mutated dependency must stop the stage."""

def allowed(path):
    p = Path(path)
    if any(part.lower() in {'.git', 'private', 'blind', 'lockbox'} for part in p.parts):
        raise IntegrityError('Protected path')
    return p

def sha(path):
    h = hashlib.sha256()
    with allowed(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()

def check_hash(path, expected):
    if sha(path) != expected:
        raise IntegrityError('SHA mismatch: ' + str(path))

def read(path):
    def pairs(items):
        obj = {}
        for k, v in items:
            if k in obj:
                raise IntegrityError('Duplicate JSON key')
            obj[k] = v
        return obj
    return json.loads(allowed(path).read_text(encoding='utf-8'), object_pairs_hook=pairs)

def write(path, value):
    path = allowed(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)

def rows(path):
    with allowed(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def csvwrite(path, data):
    path = allowed(path)
    if not data:
        raise IntegrityError('No CSV rows')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)

def unique_members(actual, expected, context='members'):
    if len(actual) != len(set(actual)) or set(actual) != set(expected) or len(actual) != len(expected):
        raise IntegrityError('Member mismatch/duplicate: ' + context)

def valid_scores(data, expected):
    unique_members([r['file_name'] for r in data], expected, 'score files')
    ans = {}
    for r in data:
        s = float(r['score'])
        if not math.isfinite(s) or not 0 <= s <= 1:
            raise IntegrityError('Nonfinite/out-of-range score')
        ans[r['file_name']] = s
    return ans

def confusion(labels, predictions):
    y, p = list(labels), list(predictions)
    if len(y) != len(p) or any(type(v) is not int or v not in (0, 1) for v in y + p):
        raise IntegrityError('Invalid binary labels/predictions')
    return {k: sum(a == yt and b == pt for a, b in zip(y, p)) for k, yt, pt in [('tp',1,1), ('fp',0,1), ('fn',1,0), ('tn',0,0)]}

def derived(c):
    pos, neg = c['tp'] + c['fn'], c['fp'] + c['tn']
    den = 2*c['tp'] + c['fp'] + c['fn']
    return {**c, 'n': pos+neg, 'f1': 2*c['tp']/den if pos and den else None,
            'recall': c['tp']/pos if pos else None,
            'precision': c['tp']/(c['tp']+c['fp']) if c['tp']+c['fp'] else None,
            'specificity': c['tn']/neg if neg else None}

def fusion(yn, s16):
    if not (math.isfinite(yn) and math.isfinite(s16) and 0 <= yn <= 1 and 0 <= s16 <= 1):
        raise IntegrityError('Invalid fusion component')
    return (float(yn) + float(s16)) / 2.0

def gate(c):
    return 2*c['tp']*1000000 >= 894130*(2*c['tp']+c['fp']+c['fn'])

def role_ids():
    for o in range(5):
        for i in range(5):
            if i != o:
                yield o, i, f'inner_o{o}_i{i}'
        yield o, None, f'outer_o{o}'
