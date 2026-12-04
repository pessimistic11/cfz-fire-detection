"""Independent C2 evaluation preflight, pinned by the engineering review receipt.

No model loading, training, network or billing. Run immediately before C2 evaluate.
Uses the actual frozen prepared bytes, authenticated C2 execution seal, engineering
review/input bindings and the five completed fit artifacts. Original C2 sources stay frozen.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.c2_roi05_20261011 import common as c
from scripts.c2_roi05_20261011.lifecycle import identity, require_review, validate_seal


def verify(*, prepared, seal_path, review_path, fits_root=None):
    frozen = c.inputs_lock()
    actual_prepared = c.sha(Path(prepared) / 'data_manifest.json')
    if actual_prepared != frozen['official_prepared_sha256']:
        raise c.AuthorizationFailure('Actual evaluation prepared differs from frozen official bytes')
    seal = c.require_sealed_execution(seal_path)
    validate_seal(seal, project=ROOT, stage='official', prepared=prepared)
    if c.object_sha(seal.get('contract')) != c.object_sha(c.CONTRACT):
        raise c.AuthorizationFailure('Seal contract object differs from the C2 contract')
    for key, expected in frozen.items():
        seal_key = 'v2_anchor_csv_sha256' if key == 'v2_steps_csv_sha256' else key
        if seal.get(seal_key) != expected:
            raise c.AuthorizationFailure('Seal input differs from frozen input: ' + key)
    expected_review = {**identity(ROOT), 'contract_sha256': c.object_sha(c.CONTRACT),
                       'roi_loss_weight': c.CONTRACT['roi_loss_weight'],
                       'engineering_receipt_sha256': seal.get('engineering_receipt_sha256'),
                       'engineering_inputs_sha256': seal.get('engineering_inputs_sha256'),
                       'v2_anchor_csv_sha256': seal.get('v2_anchor_csv_sha256'),
                       'preflight_tool_sha256': c.sha(__file__)}
    if any(value is None for value in expected_review.values()):
        raise c.AuthorizationFailure('Seal lacks reviewed engineering bindings')
    review = require_review(review_path, 'C2_ENGINEERING', expected_review)
    if seal.get('engineering_review_sha256') != c.sha(review_path):
        raise c.AuthorizationFailure('Seal does not bind this engineering review')
    confirmed = seal.get('range') or {}
    if confirmed.get('scope') != c.SCOPE or confirmed.get('human_confirmed') is not True \
            or 'official' not in confirmed.get('allowed_stages', []):
        raise c.AuthorizationFailure('Seal lacks the human-confirmed C2 official range')
    details = None
    if fits_root is not None:
        from scripts.c2_roi05_20261011.__main__ import verify_pilot_fits
        details = verify_pilot_fits(fits_root, seal_path, prepared)
    return {'schema_version': 1, 'scope': 'c2_independent_preflight_20261011',
            'pass': True, 'formal_training_started': False, 'cloud_connected': False,
            'prepared_sha256': actual_prepared, 'seal_sha256': c.sha(seal_path),
            'engineering_review_sha256': c.sha(review_path),
            'preflight_tool_sha256': c.sha(__file__), 'source_identity': identity(ROOT),
            'review_decision': review['decision'], 'fit_verification': details,
            'created_at_utc': c.now_utc()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('prepared', 'seal', 'review', 'out'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--fits', help='Five-fit root; mandatory before pilot evaluate')
    args = parser.parse_args(argv)
    try:
        if Path(args.out).exists():
            raise c.InputError('Preserve the existing preflight receipt')
        result = verify(prepared=args.prepared, seal_path=args.seal,
                        review_path=args.review, fits_root=args.fits)
        c.write(args.out, result)
        print(json.dumps({'pass': True, 'fits_checked': bool(args.fits),
                          'prepared_sha256': result['prepared_sha256']}))
        return 0
    except c.DeliveryError as exc:
        print(type(exc).__name__ + ': ' + str(exc), file=sys.stderr)
        return exc.exit_code


if __name__ == '__main__':
    sys.exit(main())
