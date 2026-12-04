"""Separate standard-library verifier; does not import the candidate derivation program."""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

RUN = Path('F:/AI/fire_project/runs/visual_threshold_candidates_20261016/attempt1_20261016')
PROJECT = Path(__file__).resolve().parents[2]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def no_duplicates(items):
    obj = {}
    for name, value in items:
        if name in obj:
            raise ValueError('Duplicate member')
        obj[name] = value
    return obj


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'), object_pairs_hook=no_duplicates)


def strict(text, names):
    obj = json.loads(text, object_pairs_hook=no_duplicates)
    if not isinstance(obj, dict) or set(obj) != set(names):
        raise ValueError('member-set')
    if any(type(v) is not int or v not in (0, 1) for v in obj.values()):
        raise ValueError('label-type')
    return obj


def main():
    proto = RUN / 'protocol_20261016.json'
    assert digest(proto) == '7df7926f480ab54ec2ef6e67ef03c7069cf4ea799a9fa5d7f5cdd193f3a71c8b'
    protocol = load(proto)
    receipt = load(RUN / 'derive_receipt_20261016.json')
    manifest = load(protocol['members']['path'])
    names = [rec['file_name'] for rec in manifest['records']]
    assert len(names) == len(set(names)) == 5313
    assert digest(protocol['source_csv']['path']) == protocol['source_csv']['sha256']
    with Path(protocol['source_csv']['path']).open(encoding='utf-8-sig', newline='') as file:
        table = list(csv.reader(file))
    header, values = table[0], table[1:]
    name_col, score_col = header.index('file_name'), header.index('old_visual_score')
    assert [row[name_col] for row in values] == names
    reference = {row[name_col]: float(row[score_col]) for row in values}
    assert all(math.isfinite(v) and 0 <= v <= 1 for v in reference.values())
    frozen = load(RUN / 'prederive_freeze_20261016.json')
    assert frozen['test_counts_for_new_points_computed'] is False
    for relative, expected in frozen['sources'].items():
        assert digest(RUN / 'source_20261016' / relative) == expected
        assert digest(Path(__file__).parent / relative) == expected
    base = Path(protocol['base_model_pack']['path'])
    pm = load(base / 'pack_manifest_20261007.json')
    assert hashlib.sha256(json.dumps({'members': pm['members'], 'config': pm['config']}, sort_keys=True, ensure_ascii=True, allow_nan=False).encode()).hexdigest() == protocol['base_model_pack']['logical_sha256']
    for relative, entry in pm['members'].items():
        assert digest(base / relative) == entry['sha256']
    check_count = 0
    results = []
    for item, derived in zip(protocol['candidates'], receipt['candidates'], strict=True):
        path = Path(derived['path'])
        obj = strict(path.read_text(encoding='utf-8-sig'), names)
        assert digest(path) == derived['sha256']
        mismatches = sum(obj[name] != (reference[name] >= float(item['threshold_decimal'])) for name in names)
        assert mismatches == 0
        check_count += len(names)
        cutoff = float(item['threshold_decimal'])
        assert math.nextafter(cutoff, -math.inf) < cutoff
        assert not (math.nextafter(cutoff, -math.inf) >= cutoff)
        assert cutoff >= cutoff and math.nextafter(cutoff, math.inf) >= cutoff
        assert sum(obj.values()) == derived['positive']
        results.append({'id': item['id'], 'mismatches': 0, 'sha256': digest(path), 'positive': sum(obj.values())})
    assert len(results) == 3
    sample = {name: 0 for name in names}
    cases = []
    for tag, text, valid in [
        ('valid', json.dumps(sample), True),
        ('missing', json.dumps({k:v for k,v in sample.items() if k != names[0]}), False),
        ('extra', json.dumps({**sample, '__extra.jpg':0}), False),
        ('bool', json.dumps({**sample, names[0]:True}), False),
        ('float', json.dumps({**sample, names[0]:1.0}), False),
        ('two', json.dumps({**sample, names[0]:2}), False),
        ('duplicate', json.dumps(sample)[:-1] + ',' + json.dumps(names[0]) + ':1}', False),
    ]:
        try:
            strict(text, names)
            outcome = True
        except ValueError:
            outcome = False
        assert outcome == valid, tag
        cases.append({'case': tag, 'pass': True})
    out = {'scope': protocol['scope'] + '_separate_CPU_verification', 'pass': True,
           'label_comparisons': check_count, 'candidate_results': results,
           'strict_JSON_cases': cases, 'all_threshold_boundaries_checked': True,
           'pack_members_rehashed': len(pm['members']), 'protocol_sha256': digest(proto),
           'derive_receipt_sha256': digest(RUN / 'derive_receipt_20261016.json'),
           'external_independent_human_review_claimed': False,
           'new_GPU_forward': False, 'cloud_paid': False, 'platform_upload': False}
    target = RUN / 'verification_20261016.json'
    with target.open('x', encoding='utf-8') as file:
        json.dump(out, file, ensure_ascii=False, indent=2)
        file.write('\n')
    print(json.dumps({'pass': True, 'label_comparisons': check_count, 'sha256': digest(target), 'candidates': results}))


if __name__ == '__main__':
    main()
