"""Tiny HTTPS transport for the restricted bridge using a private ntfy topic."""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


NTFY_SERVER = "https://ntfy.sh"
TOPIC_RE = re.compile(r"^[a-z0-9_-]{32,64}$")
MAX_WIRE_BYTES = 3900


class TransportError(RuntimeError):
    """Raised for an invalid or failed bridge transport operation."""


def validate_topic(topic: str) -> str:
    if not TOPIC_RE.fullmatch(topic):
        raise TransportError("topic must be a high-entropy lowercase identifier")
    return topic


class NtfyTransport:
    def __init__(self, command_topic: str, result_topic: str, server: str = NTFY_SERVER):
        if server.rstrip("/") != NTFY_SERVER:
            raise TransportError("only the fixed HTTPS ntfy.sh relay is permitted")
        self.server = NTFY_SERVER
        self.command_topic = validate_topic(command_topic)
        self.result_topic = validate_topic(result_topic)

    def publish(self, topic: str, payload: dict[str, Any], timeout: int = 30) -> str:
        validate_topic(topic)
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(body) > MAX_WIRE_BYTES:
            raise TransportError(f"message exceeds {MAX_WIRE_BYTES} bytes")
        request = urllib.request.Request(
            f"{self.server}/{urllib.parse.quote(topic, safe='')}",
            data=body,
            headers={"Content-Type": "text/plain; charset=utf-8", "User-Agent": "restricted-ascend-bridge/1"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            acknowledgement = json.loads(response.read().decode("utf-8"))
        return str(acknowledgement.get("id", ""))

    def poll(
        self,
        topic: str,
        *,
        since: str = "all",
        timeout: int = 30,
    ) -> list[dict[str, Any]]:
        validate_topic(topic)
        if since != "all" and not re.fullmatch(r"[A-Za-z0-9_-]{6,32}", since):
            raise TransportError("invalid ntfy cursor")
        query = urllib.parse.urlencode({"poll": "1", "since": since})
        url = f"{self.server}/{urllib.parse.quote(topic, safe='')}/json?{query}"
        request = urllib.request.Request(url, headers={"User-Agent": "restricted-ascend-bridge/1"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                text = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return []
            raise
        messages: list[dict[str, Any]] = []
        for line in text.splitlines():
            try:
                envelope = json.loads(line)
            except json.JSONDecodeError:
                continue
            if envelope.get("event") != "message" or not isinstance(envelope.get("message"), str):
                continue
            try:
                payload = json.loads(envelope["message"])
            except json.JSONDecodeError:
                payload = None
            messages.append(
                {
                    "cursor": str(envelope.get("id", "")),
                    "payload": payload,
                }
            )
        return messages
