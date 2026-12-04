"""Frozen C1 contract: identities, the single threshold, fusion arithmetic and strict JSON.

Every value here is fixed before the acceptance run and re-verified against the packaged
manifest; nothing in this module may search weights, thresholds or subsets.
"""
import hashlib
import json
import math
from pathlib import Path

SCOPE = 'c1_combined_delivery_20261011'
SCOPE_PACK = SCOPE + '_pack'
SCOPE_PREDICT = SCOPE + '_predict'

C1_THRESHOLD = 0.013605316169559956
C1_THRESHOLD_REPR = '0.013605316169559956'

BRANCHES = {
    'V_official': {
        'pack': 'packs/V_official',
        'manifest_name': 'pack_manifest_20261007.json',
        'pack_sha256': '8d635cd4400ade37c3637e660cf74d1e9f29391e0413c93b2ce56c78bd8f354a',
        'entry_module': 'scripts.f1_candidate_delivery_20261007',
        'predictions_file': 'detailed_scores.csv',
        'score_column': 'visual_score',
        'threshold_unused': 0.014730332884937525,
    },
    'V_external': {
        'pack': 'packs/V_external',
        'manifest_name': 'pack_manifest_20261009.json',
        'pack_sha256': '967e3296921a7f1cc2aac5eebc05011150b557edf5b3999a4c4fee86220f7207',
        'entry_module': 'scripts.external_visual_adaptation_v2_20261009',
        'predictions_file': 'predictions_20261009.csv',
        'score_column': 'visual_score',
        'threshold_unused': 0.009277916047722101,
    },
}

CONTRACT = {
    'views': 21,
    'view_chunks': '8+8+5',
    'image_size': 384,
    'precision': 'bfloat16 autocast, float32 logits, float64 fusion mean',
    'pooling': 'first argmax over the 21 view logits, then sigmoid',
    'fusion_level': 'probability (not logit, not binary)',
    'fusion': 'c1_score = (float(p_old) + float(p_ext)) / 2.0',
    'shared_prefix_optimization': False,
    'branch_thresholds_applied_before_fusion': False,
}


class InputError(Exception):
    pass


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def object_sha(document):
    """Same convention as both packs' own common.object_sha (sort_keys, ensure_ascii, no NaN)."""
    raw = json.dumps(document, sort_keys=True, ensure_ascii=True, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def write(path, document):
    Path(path).write_text(json.dumps(document, ensure_ascii=False, indent=1, sort_keys=True) + '\n',
                          encoding='utf8')


def fuse(p_old, p_ext):
    """The frozen fusion arithmetic; callers must pass the two branch probabilities."""
    return (float(p_old) + float(p_ext)) / 2.0


def label_of(c1_score):
    return int(c1_score >= C1_THRESHOLD)


def validate_submission(document, expected_names):
    """Strict integer JSON: exact membership, plain ints, no bools/floats/strings."""
    if not isinstance(document, dict):
        raise InputError('Submission must be a JSON object')
    names = list(document)
    if len(names) != len(set(names)):
        raise InputError('Submission contains duplicate names')
    if sorted(names) != sorted(expected_names):
        missing = sorted(set(expected_names) - set(names))[:3]
        extra = sorted(set(names) - set(expected_names))[:3]
        raise InputError('Submission membership mismatch; missing=%s extra=%s' % (missing, extra))
    for name, value in document.items():
        if type(value) is not int or value not in (0, 1):
            raise InputError('Submission values must be plain integers 0/1: %s=%r' % (name, value))
    return True


def verify_manifest(package_root):
    """Verify the combined manifest: every member SHA, the pack identity, the threshold."""
    package_root = Path(package_root)
    manifest = read(package_root / 'combined_manifest_20261011.json')
    if manifest.get('scope') != SCOPE_PACK or manifest.get('schema_version') != 1:
        raise InputError('Combined manifest scope/schema')
    for relative, info in manifest['members'].items():
        path = package_root / relative
        if not path.is_file() or path.stat().st_size != info['bytes'] or sha(path) != info['sha256']:
            raise InputError('Combined member mismatch: ' + relative)
    if object_sha({'members': manifest['members'], 'config': manifest['config']}) != manifest['pack_sha256']:
        raise InputError('Combined pack SHA mismatch')
    config = manifest['config']
    if float(config['threshold']) != C1_THRESHOLD:
        raise InputError('Threshold drift against the frozen constant')
    if config['formula'] != CONTRACT['fusion']:
        raise InputError('Fusion formula drift')
    for name, branch in BRANCHES.items():
        packaged = config['branches'][name]
        for key in ('pack_sha256', 'entry_module', 'score_column', 'predictions_file'):
            if packaged[key] != branch[key]:
                raise InputError('Branch contract drift: %s/%s' % (name, key))
    return manifest


def fusion_exactness(p_old, p_ext, c1_score):
    """Exact-rational reference for the double-precision mean; returns the absolute error."""
    from fractions import Fraction
    exact = (Fraction(p_old) + Fraction(p_ext)) / 2
    return abs(Fraction(c1_score) - exact)


def nextafter(value, direction):
    return math.nextafter(value, direction)
