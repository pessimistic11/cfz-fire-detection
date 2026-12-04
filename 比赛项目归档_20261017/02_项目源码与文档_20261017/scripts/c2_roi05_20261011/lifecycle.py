"""C2 stage seals, review boundaries and unchanged evidence before any paid operation.

Same rules as the sealed v2 lifecycle, but the identity is the C2 source binding (the C2
module plus every sealed v2 file it executes) and the seal must carry the C2 ROI weight.
"""
from pathlib import Path

from .common import (AuthorizationFailure, CONTRACT, PLAN_DOCUMENT, SCOPE, object_sha,
                     package_sources, read, sha)

STAGES = ('engineering', 'official')


def prepared_sha(path):
    path = Path(path)
    return sha(path / 'data_manifest.json' if path.is_dir() else path)


def identity(project=None):
    root = Path(project).resolve() if project else Path(__file__).resolve().parents[2]
    return {'plan_sha256': sha(root / PLAN_DOCUMENT),
            'source_binding_sha256': object_sha(package_sources(root))}


def validate_seal(seal, *, project=None, stage=None, prepared=None, namespace=None, weights=None):
    if stage and seal.get('stage') != stage:
        raise AuthorizationFailure('Expected a ' + stage + ' seal')
    for key, value in identity(project).items():
        actual = (object_sha(seal.get('source_sha256', {}))
                  if key == 'source_binding_sha256' else seal.get(key))
        if actual != value:
            raise AuthorizationFailure('Execution identity changed: ' + key)
    if seal.get('roi_loss_weight') != CONTRACT['roi_loss_weight']:
        raise AuthorizationFailure('Execution seal ROI weight differs from the C2 contract')
    if seal.get('contract_sha256') != object_sha(CONTRACT):
        raise AuthorizationFailure('Execution seal contract differs from the C2 contract')
    if prepared is not None:
        key = 'official_prepared_sha256'
        if seal.get(key) != prepared_sha(prepared):
            raise AuthorizationFailure('Prepared binding changed: ' + key)
    if weights:
        for filename, key in (('model.safetensors', 'weights_sha256'),
                              ('config.json', 'config_sha256')):
            if seal.get(key) != sha(Path(weights) / filename):
                raise AuthorizationFailure('Base weight binding changed: ' + key)
    return seal


def require_review(path, review_id, expected):
    if not path:
        raise AuthorizationFailure('Awaiting ' + review_id + ' independent review')
    document = read(path)
    if document.get('scope') != SCOPE + '_review' or document.get('review_id') != review_id:
        raise AuthorizationFailure('Review scope/node mismatch')
    if document.get('decision') not in ('REVIEW_PASS', 'ACCEPT_FOR_DELIVERY'):
        raise AuthorizationFailure('Review has not passed: ' + review_id)
    if not document.get('reviewer') or not document.get('evidence'):
        raise AuthorizationFailure('Review lacks reviewer/evidence')
    for key, value in expected.items():
        if document.get('bindings', {}).get(key) != value:
            raise AuthorizationFailure('Review binding changed: ' + key)
    return document
