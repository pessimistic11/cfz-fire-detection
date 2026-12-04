"""Shared protocol helpers for the restricted object-storage command bridge."""
from __future__ import annotations

import hashlib
import hmac
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
ALLOWED_ACTIONS = frozenset(
    {
        "status",
        "run_smoke",
        "tail_log",
        "list_artifacts",
        "stop_own_job",
        "shutdown_bridge",
    }
)
JOB_ID_RE = re.compile(r"^[a-f0-9]{32}$")
MAX_RESULT_TEXT = 256 * 1024
REMOTE_BASE_RE = re.compile(r"^[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+$")


class ProtocolError(ValueError):
    """Raised when a bridge message violates the fixed protocol."""


def validate_remote_base(value: str) -> str:
    if not REMOTE_BASE_RE.fullmatch(value):
        raise ProtocolError("remote_base must be an mc alias/path without spaces or URL query data")
    if any(part in {".", ".."} for part in value.split("/")):
        raise ProtocolError("remote_base cannot contain dot path segments")
    return value.rstrip("/")


def canonical_payload(message: dict[str, Any]) -> bytes:
    unsigned = {key: value for key, value in message.items() if key != "signature"}
    return json.dumps(
        unsigned,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sign_message(message: dict[str, Any], key: bytes) -> str:
    if not key:
        raise ProtocolError("the HMAC key is empty")
    return hmac.new(key, canonical_payload(message), hashlib.sha256).hexdigest()


def add_signature(message: dict[str, Any], key: bytes) -> dict[str, Any]:
    signed = dict(message)
    signed["signature"] = sign_message(signed, key)
    return signed


def validate_job(message: dict[str, Any], key: bytes, bridge_id: str) -> dict[str, Any]:
    if set(message) != {
        "schema_version",
        "bridge_id",
        "job_id",
        "created_at",
        "action",
        "signature",
    }:
        raise ProtocolError("job fields do not match the fixed schema")
    if message["schema_version"] != SCHEMA_VERSION:
        raise ProtocolError("unsupported schema_version")
    if message["bridge_id"] != bridge_id:
        raise ProtocolError("bridge_id does not match")
    if not isinstance(message["job_id"], str) or not JOB_ID_RE.fullmatch(message["job_id"]):
        raise ProtocolError("invalid job_id")
    if not isinstance(message["created_at"], str) or len(message["created_at"]) > 64:
        raise ProtocolError("invalid created_at")
    if message["action"] not in ALLOWED_ACTIONS:
        raise ProtocolError("action is not permitted")
    expected = sign_message(message, key)
    if not hmac.compare_digest(str(message["signature"]), expected):
        raise ProtocolError("invalid signature")
    return message


def validate_job_freshness(
    message: dict[str, Any],
    *,
    max_age_seconds: int = 900,
    future_tolerance_seconds: int = 60,
    now: datetime | None = None,
) -> None:
    try:
        created_at = datetime.fromisoformat(str(message["created_at"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise ProtocolError("created_at is not a valid ISO-8601 timestamp") from exc
    if created_at.tzinfo is None:
        raise ProtocolError("created_at must include a timezone")
    current = now or datetime.now(timezone.utc)
    age = (current - created_at.astimezone(timezone.utc)).total_seconds()
    if age > max_age_seconds:
        raise ProtocolError("job has expired")
    if age < -future_tolerance_seconds:
        raise ProtocolError("job timestamp is too far in the future")


_SECRET_PATTERNS = (
    re.compile(
        r"(?i)(access[_-]?key|secret[_-]?key|password|authorization|bearer|token)"
        r"(\s*[:=]\s*)([^\s,;]+)"
    ),
    re.compile(r"(?i)(X-Amz-(?:Credential|Signature|Security-Token)=)[^&\s]+"),
)


def sanitize_text(value: str, limit: int = MAX_RESULT_TEXT) -> str:
    text = value
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(lambda match: f"{match.group(1)}{match.group(2) if match.lastindex and match.lastindex >= 2 else ''}[REDACTED]", text)
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= limit:
        return text
    return encoded[:limit].decode("utf-8", errors="ignore") + "\n[TRUNCATED]\n"


def read_key(path: Path) -> bytes:
    key = path.read_bytes().strip()
    if len(key) < 32:
        raise ProtocolError("HMAC key must contain at least 32 bytes")
    return key
