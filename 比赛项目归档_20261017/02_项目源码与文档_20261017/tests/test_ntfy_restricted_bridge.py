import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest


CLOUD_DIR = Path(__file__).resolve().parents[1] / "scripts" / "cloud"
sys.path.insert(0, str(CLOUD_DIR))

from ntfy_restricted_bridge import compact_result  # noqa: E402
from ntfy_transport import MAX_WIRE_BYTES, NtfyTransport, TransportError, validate_topic  # noqa: E402
from oss_bridge_protocol import (  # noqa: E402
    ProtocolError,
    add_signature,
    validate_job_freshness,
)


KEY = b"k" * 32


def test_topic_requires_high_entropy_shape():
    assert validate_topic("hxcmd-" + "a" * 48).startswith("hxcmd-")
    with pytest.raises(TransportError):
        validate_topic("predictable")
    with pytest.raises(TransportError):
        validate_topic("A" * 64)


def test_transport_rejects_unapproved_relay_server():
    with pytest.raises(TransportError, match="fixed HTTPS"):
        NtfyTransport("a" * 48, "b" * 48, server="http://example.invalid")


def test_freshness_rejects_old_and_future_jobs():
    now = datetime(2026, 8, 17, tzinfo=timezone.utc)
    old = {"created_at": (now - timedelta(minutes=16)).isoformat()}
    future = {"created_at": (now + timedelta(minutes=2)).isoformat()}
    with pytest.raises(ProtocolError, match="expired"):
        validate_job_freshness(old, now=now)
    with pytest.raises(ProtocolError, match="future"):
        validate_job_freshness(future, now=now)


def test_compact_result_stays_under_wire_limit_and_resigns():
    result = add_signature(
        {
            "schema_version": 1,
            "bridge_id": "fire-detection-910b",
            "job_id": "1" * 32,
            "action": "tail_log",
            "started_at": "2026-08-17T00:00:00+00:00",
            "finished_at": "2026-08-17T00:00:01+00:00",
            "ok": True,
            "data": {"tail": "safe log\n" * 2000},
        },
        KEY,
    )
    compact = compact_result(result, KEY)
    wire = json.dumps(compact, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    assert len(wire) <= MAX_WIRE_BYTES
    assert "safe log" in compact["data"]["tail"]


def test_publish_refuses_oversized_message_before_network():
    transport = NtfyTransport("a" * 48, "b" * 48)
    with pytest.raises(TransportError, match="exceeds"):
        transport.publish(transport.command_topic, {"value": "x" * MAX_WIRE_BYTES})
