"""C1 local test battery (CPU only): identity hashes, contract, arithmetic, strict JSON.

Runs without GPU and without loading any model: combined manifest members and identity,
both branch packs re-hashed member-by-member against their own manifests and pack_sha256,
the threshold boundary rule on both sides of the exact threshold value, fusion arithmetic
against the exact rational reference, and the strict-JSON refusals (missing/extra names,
bool, float, string, out-of-range, duplicates).
"""
import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = 'scripts.c1_combined_delivery_20261011'

from .common import (BRANCHES, C1_THRESHOLD, CONTRACT, InputError, fuse, fusion_exactness,
                     label_of, object_sha, read, sha, validate_submission, verify_manifest)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--package', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    package = Path(args.package)
    checks = []

    def record(name, ok, detail=None):
        checks.append({'name': name, 'pass': bool(ok), 'detail': detail})

    manifest = verify_manifest(package)
    record('combined_manifest_identity', True, manifest['pack_sha256'])

    for branch_name, spec in BRANCHES.items():
        pack_dir = package / spec['pack']
        pack_manifest = read(pack_dir / spec['manifest_name'])
        bad = []
        for relative, info in pack_manifest['members'].items():
            path = pack_dir / relative
            if not path.is_file() or path.stat().st_size != info['bytes'] or sha(path) != info['sha256']:
                bad.append(relative)
        record('branch_pack_members_' + branch_name, not bad, bad[:3] or len(pack_manifest['members']))
        identity = object_sha({'members': pack_manifest['members'], 'config': pack_manifest['config']})
        record('branch_pack_identity_' + branch_name,
               identity == pack_manifest['pack_sha256'] == spec['pack_sha256'], identity)
        record('branch_threshold_not_applied_' + branch_name,
               float(pack_manifest['config']['threshold']) == spec['threshold_unused'],
               'pack threshold recorded but unused by the wrapper')

    # threshold boundary: exactly at the threshold -> 1; one ulp below -> 0; above -> 1
    record('threshold_boundary_equal', label_of(C1_THRESHOLD) == 1, C1_THRESHOLD)
    record('threshold_boundary_below', label_of(math.nextafter(C1_THRESHOLD, 0.0)) == 0,
           math.nextafter(C1_THRESHOLD, 0.0))
    record('threshold_boundary_above', label_of(math.nextafter(C1_THRESHOLD, math.inf)) == 1,
           math.nextafter(C1_THRESHOLD, math.inf))

    # fusion arithmetic against exact rationals on fixed cases
    cases = [(0.5, 0.5), (0.0, 0.0), (1.0, 0.0), (0.9, 0.7), (0.013605316169559956, 0.013605316169559956),
             (0.0123456789012345, 0.0987654321098765), (2.0 ** -40, 3.0 * 2.0 ** -40)]
    worst = 0.0
    ok = True
    for p_old, p_ext in cases:
        c1 = fuse(p_old, p_ext)
        if c1 != (p_old + p_ext) / 2.0:
            ok = False
        worst = max(worst, float(fusion_exactness(p_old, p_ext, c1)))
    record('fusion_arithmetic_cases', ok, 'worst exact error %.3e' % worst)
    record('fusion_half_ulp_bound', worst <= 2.0 ** -53, worst)

    # strict JSON refusals
    names = ['a.jpg', 'b.jpg']
    good = {'a.jpg': 1, 'b.jpg': 0}
    refusals = {
        'missing': ({'a.jpg': 1}, names),
        'extra': ({'a.jpg': 1, 'b.jpg': 0, 'c.jpg': 1}, names),
        'bool': ({'a.jpg': True, 'b.jpg': 0}, names),
        'float': ({'a.jpg': 1.0, 'b.jpg': 0}, names),
        'string': ({'a.jpg': '1', 'b.jpg': 0}, names),
        'out_of_range': ({'a.jpg': 2, 'b.jpg': 0}, names),
        'not_object': (['a.jpg'], names),
        'duplicate_list': (good, ['a.jpg', 'a.jpg']),
    }
    try:
        validate_submission(good, names)
        record('strict_json_accepts_valid', True)
    except InputError as exc:
        record('strict_json_accepts_valid', False, str(exc))
    for label, (document, expected) in refusals.items():
        try:
            validate_submission(document, expected)
            record('strict_json_refuses_' + label, False, 'accepted')
        except InputError as exc:
            record('strict_json_refuses_' + label, True, str(exc)[:80])

    # CSV round trip keeps the exact double
    value = 0.013605316169559956
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'x.csv'
        path.write_text('file_name,c1_score\na.jpg,%s\n' % repr(value), encoding='utf8')
        import csv
        back = list(csv.DictReader(path.open(encoding='utf8')))
        record('csv_roundtrip_exact', float(back[0]['c1_score']) == value)

    result = {'scope': 'c1_combined_delivery_20261011_selftest',
              'pass': all(item['pass'] for item in checks), 'checks': checks}
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1, sort_keys=True) + '\n',
                              encoding='utf8')
    print(json.dumps({'pass': result['pass'], 'checks': len(checks),
                      'failed': [item['name'] for item in checks if not item['pass']]}))
    return 0 if result['pass'] else 2


if __name__ == '__main__':
    sys.exit(main())
