"""Stage seals, review boundaries and unchanged evidence before any paid operation."""
from pathlib import Path

from .common import (SCOPE, PLAN_DOCUMENT, AuthorizationFailure, InputError,
                     object_sha, package_sources, read, sha)

STAGES = ('engineering', 'external', 'official', 'production')


def prepared_sha(path):
    path = Path(path)
    return sha(path / 'data_manifest.json' if path.is_dir() else path)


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


def identity(project=None):
    root = Path(project).resolve() if project else Path(__file__).resolve().parents[2]
    return {'plan_sha256': sha(root / PLAN_DOCUMENT),
            'source_binding_sha256': object_sha(package_sources(root))}


def validate_seal(seal, *, project=None, stage=None, prepared=None, namespace=None,
                  weights=None):
    if stage and seal.get('stage') != stage:
        raise AuthorizationFailure('Expected a ' + stage + ' seal')
    expected = identity(project)
    for key, value in expected.items():
        actual = (object_sha(seal.get('source_sha256', {}))
                  if key == 'source_binding_sha256' else seal.get(key))
        if actual != value:
            raise AuthorizationFailure('Execution identity changed: ' + key)
    if prepared is not None:
        key = ('external_prepared_sha256' if namespace == 'external2000'
               else 'official_prepared_sha256')
        if seal.get(key) != prepared_sha(prepared):
            raise AuthorizationFailure('Prepared binding changed: ' + key)
    if weights:
        for filename, key in (('model.safetensors', 'weights_sha256'),
                              ('config.json', 'config_sha256')):
            if seal.get(key) != sha(Path(weights) / filename):
                raise AuthorizationFailure('Base weight binding changed: ' + key)


def accepted_evaluation(directory, *, pilot):
    directory = Path(directory)
    report = read(directory / 'eval_20261009.json')
    accepted = read(directory / 'acceptance_eval_20261009.json')
    if report.get('pilot') is not pilot or accepted.get('pilot') is not pilot:
        raise InputError('Evaluation stage mismatch')
    if accepted.get('pass') is not True or accepted.get('eval_sha256') != sha(directory / 'eval_20261009.json'):
        raise InputError('Evaluation acceptance/hash mismatch')
    if accepted.get('predictions_sha256') != sha(directory / 'predictions_20261009.csv'):
        raise InputError('Accepted prediction file changed')
    if pilot and report.get('pilot_gate', {}).get('decision') != 'PILOT_CONTINUE_ELIGIBLE':
        raise AuthorizationFailure('Pilot STOP; no remaining tasks may start')
    return report, {'evaluation_sha256': sha(directory / 'eval_20261009.json'),
                    'acceptance_sha256': sha(directory / 'acceptance_eval_20261009.json')}
