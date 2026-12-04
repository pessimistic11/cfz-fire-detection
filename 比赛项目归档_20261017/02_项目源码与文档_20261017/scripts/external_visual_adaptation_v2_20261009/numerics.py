"""Numeric verification harness: item-by-item comparison with the frozen tolerances.

The frozen tolerances are logit 1e-4, loss 1e-5, parameter 1e-6 and the dual-path speedup
floor 1.20. Any violation, NaN, membership or SHA mismatch stops the stage and preserves the
site; a silently reduced batch size, precision, view count or image size is refused instead
of being tolerated. The comparisons are pure so they can be exercised locally.
"""
import math

from .common import CONTRACT, TOLERANCES, InputError, NumericFailure

CASES = ('multi_image_positive', 'multi_image_negative', 'small_fire', 'random_read',
         'view_logits_21', 'argmax_view', 'group_loss', 'gradient', 'updated_parameter',
         'reload_score')


def _finite(value, what):
    if not math.isfinite(float(value)):
        raise NumericFailure('Non-finite ' + what)


def compare_logits(reference, candidate, *, what, tolerance=TOLERANCES['logit']):
    reference, candidate = list(reference), list(candidate)
    if len(reference) != len(candidate) or not reference:
        raise NumericFailure('Logit vector length: ' + what)
    maximum = 0.0
    for left, right in zip(reference, candidate):
        _finite(left, what)
        _finite(right, what)
        maximum = max(maximum, abs(float(left) - float(right)))
    if maximum > tolerance:
        raise NumericFailure('Logit difference %.3e exceeds %.0e (%s)' % (maximum, tolerance, what))
    return maximum


def compare_view_logits(reference, candidate, *, what):
    if len(reference) != CONTRACT['views'] or len(candidate) != CONTRACT['views']:
        raise NumericFailure('The 21-view contract: ' + what)
    return compare_logits(reference, candidate, what=what)


def compare_argmax(reference, candidate, *, what):
    left, right = int(reference), int(candidate)
    if not 0 <= left < CONTRACT['views'] or left != right:
        raise NumericFailure('Argmax view differs: %d vs %d (%s)' % (left, right, what))
    return left


def compare_scalar(reference, candidate, *, what, tolerance):
    _finite(reference, what)
    _finite(candidate, what)
    difference = abs(float(reference) - float(candidate))
    if difference > tolerance:
        raise NumericFailure('%s difference %.3e exceeds %.0e' % (what, difference, tolerance))
    return difference


def compare_loss(reference, candidate, *, what='group_loss'):
    return compare_scalar(reference, candidate, what=what, tolerance=TOLERANCES['loss'])


def compare_gradients(reference, candidate, *, what='gradient'):
    return compare_tensors(reference, candidate, what=what, tolerance=TOLERANCES['parameter'])


def compare_parameters(reference, candidate, *, what='updated_parameter'):
    return compare_tensors(reference, candidate, what=what, tolerance=TOLERANCES['parameter'])


def compare_tensors(reference, candidate, *, what, tolerance):
    import numpy as np
    left, right = np.asarray(reference), np.asarray(candidate)
    if left.shape != right.shape or left.size == 0:
        raise NumericFailure('Tensor shape: ' + what)
    if not (np.isfinite(left).all() and np.isfinite(right).all()):
        raise NumericFailure('Non-finite tensor: ' + what)
    maximum = float(np.abs(left.astype('float64') - right.astype('float64')).max())
    if maximum > tolerance:
        raise NumericFailure('%s difference %.3e exceeds %.0e' % (what, maximum, tolerance))
    return maximum


def compare_state_dicts(reference, candidate, *, what='updated_parameter'):
    """Per-tensor comparison over two state dicts; the first violation stops the stage."""
    if set(reference) != set(candidate):
        raise NumericFailure('State dict keys differ: ' + what)
    maximum = 0.0
    for name in sorted(reference):
        maximum = max(maximum, compare_parameters(reference[name], candidate[name],
                                                  what='%s:%s' % (what, name)))
    return maximum


def compare_reload_score(reference, candidate, *, what='reload_score'):
    return compare_scalar(reference, candidate, what=what, tolerance=TOLERANCES['logit'])


def refuse_reduction(reference, candidate, *, what):
    """No silent batch-size, precision, view or image-size reduction is ever tolerated."""
    for key in ('batch', 'precision', 'views', 'image_size'):
        if key in reference and reference[key] != candidate.get(key):
            raise NumericFailure('Silent %s reduction refused (%s): %r -> %r'
                                 % (key, what, reference[key], candidate.get(key)))
    return True


def run_case_table(rows, *, reference_config=None, candidate_config=None):
    """Table-driven item verification; the first violation stops the stage."""
    if reference_config is not None and candidate_config is not None:
        refuse_reduction(reference_config, candidate_config, what='case_table')
    report, maximum = [], 0.0
    for row in rows:
        kind = row.get('kind')
        if kind not in CASES:
            raise InputError('Unknown numeric case: ' + str(kind))
        what = '%s:%s' % (kind, row.get('name', 'unnamed'))
        if kind in ('view_logits_21', 'random_read'):
            difference = compare_view_logits(row['reference'], row['candidate'], what=what)
        elif kind == 'argmax_view':
            compare_argmax(row['reference'], row['candidate'], what=what)
            difference = 0.0
        elif kind == 'group_loss':
            difference = compare_loss(row['reference'], row['candidate'], what=what)
        elif kind == 'gradient':
            difference = compare_gradients(row['reference'], row['candidate'], what=what)
        elif kind == 'updated_parameter':
            difference = compare_parameters(row['reference'], row['candidate'], what=what)
        elif kind == 'reload_score':
            difference = compare_reload_score(row['reference'], row['candidate'], what=what)
        else:
            difference = compare_logits(row['reference'], row['candidate'], what=what)
        maximum = max(maximum, difference)
        report.append({'case': kind, 'name': row.get('name'), 'max_difference': difference})
    return {'pass': True, 'cases': report, 'max_difference': maximum, 'tolerances': dict(TOLERANCES)}


def speedup_report(serial_seconds, dual_seconds, *, minimum=TOLERANCES['speedup_min']):
    """Dual-path admission only if the measured speedup clears the plan's floor."""
    serial_seconds, dual_seconds = float(serial_seconds), float(dual_seconds)
    if serial_seconds <= 0 or dual_seconds <= 0:
        raise InputError('Non-positive timing')
    speedup = serial_seconds / dual_seconds
    report = {'serial_seconds': serial_seconds, 'dual_seconds': dual_seconds, 'speedup': speedup,
              'minimum': minimum, 'admitted': speedup >= minimum}
    if not report['admitted']:
        raise NumericFailure('Dual-path speedup %.3f below %.2f; keep the serial path'
                             % (speedup, minimum))
    return report
