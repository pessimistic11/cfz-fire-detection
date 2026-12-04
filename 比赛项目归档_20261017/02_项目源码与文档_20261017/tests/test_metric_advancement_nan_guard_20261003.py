import pytest
from scripts.metric_advancement_20261002.smoke import _nan_stop_evidence

@pytest.mark.parametrize("failure,code,expected", [
    ({"error_type":"ProtocolViolation", "message":"PROTOCOL_DRIFT: earlier loss guard", "records":{"violations":[{"kind":"loss_nonfinite","detail":float('nan')}]}}, 1, True),
    ({"error_type":"ProtocolViolation", "message":"PROTOCOL_DRIFT: finite loss", "records":{"violations":[{"kind":"loss_nonfinite","detail":1.0}]}}, 1, False),
    ({"error_type":"ProtocolViolation", "message":"PROTOCOL_DRIFT: batch drift", "records":{"violations":[{"kind":"batch_drift","detail":8}]}}, 1, False),
    ({"error_type":"ProtocolViolation", "message":"PROTOCOL_NAN_STOP: x"}, 0, False),
])
def test_nan_stop_requires_nonfinite_protocol_failure(failure,code,expected):
    assert _nan_stop_evidence(failure,code) is expected
