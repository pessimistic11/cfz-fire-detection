#!/usr/bin/env python3
"""Direct client for the official Aihuanxin web terminal.

This uses the same documented-by-frontend flow as the web UI:
1. refresh the Keycloak token when needed;
2. query the development environment for its current pod name;
3. request a short-lived shell WebSocket URL;
4. connect with the Bearer token as the WebSocket subprotocol.

Credentials stay in a local ignored file. No training data is relayed elsewhere.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import socket
import ssl
import struct
import sys
import time
from typing import Any
from urllib import error, parse, request


ORIGIN = "https://aihuanxin.cn"
API_BASE = f"{ORIGIN}/kunlun"
REALM = "TechnicalMiddlePlatform"
CLIENT_ID = "kunlun-front"
TOKEN_URL = f"{ORIGIN}/auth/realms/{REALM}/protocol/openid-connect/token"
DEFAULT_AUTH_FILE = Path(".secrets/aihuanxin_auth.json")
DEFAULT_ENV_ID = "dl-3047a93974683a248d83c449abc2c27e"
DEFAULT_PROJECT_ID = "c62635892712451ba2a3cae941e5279b"
DEFAULT_POOL_ID = "2"


def _jwt_payload(token: str) -> dict[str, Any]:
    try:
        body = token.split(".")[1]
        body += "=" * (-len(body) % 4)
        return json.loads(base64.urlsafe_b64decode(body))
    except Exception:
        return {}


def _http_json(
    url: str,
    *,
    method: str = "GET",
    token: str | None = None,
    headers: dict[str, str] | None = None,
    body: dict[str, Any] | None = None,
    form: dict[str, str] | None = None,
    timeout: float = 30,
) -> dict[str, Any]:
    outgoing = dict(headers or {})
    outgoing.setdefault("Accept", "application/json")
    data = None
    if token:
        outgoing["Authorization"] = f"Bearer {token}"
    if body is not None:
        outgoing["Content-Type"] = "application/json"
        data = json.dumps(body, separators=(",", ":")).encode()
    elif form is not None:
        outgoing["Content-Type"] = "application/x-www-form-urlencoded"
        data = parse.urlencode(form).encode()
    req = request.Request(url, data=data, headers=outgoing, method=method)
    try:
        with request.urlopen(req, timeout=timeout) as response:
            raw = response.read()
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:1000]
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc
    return json.loads(raw)


def save_auth_from_stdin(path: Path) -> None:
    value = json.load(sys.stdin)
    save_auth(value, path)


def save_auth(value: dict[str, Any], path: Path) -> None:
    token = value.get("access_token") or value.get("token")
    refresh = value.get("refresh_token") or value.get("refreshToken")
    if not token or not refresh:
        raise SystemExit("JSON must contain access_token/token and refresh_token/refreshToken")
    payload = {
        "access_token": token,
        "refresh_token": refresh,
        "expires_at": int(_jwt_payload(token).get("exp", 0)),
        "updated_at": int(time.time()),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    print(f"Saved authentication to {path}")


def receive_auth(path: Path, port: int) -> None:
    class Handler(BaseHTTPRequestHandler):
        def _cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", ORIGIN)
            self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(204)
            self._cors()
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/auth" or self.headers.get("Origin") != ORIGIN:
                self.send_error(403)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size <= 0 or size > 32768:
                    raise ValueError("invalid request size")
                value = json.loads(self.rfile.read(size))
                save_auth(value, path)
                body = b"AUTH_SAVED"
                self.send_response(200)
                self._cors()
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                self.server.received = True  # type: ignore[attr-defined]
            except Exception as exc:
                self.send_error(400, str(exc))

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.received = False  # type: ignore[attr-defined]
    server.timeout = 1
    print(f"Waiting for one-time browser authorization on http://127.0.0.1:{port}/auth")
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline and not server.received:  # type: ignore[attr-defined]
        server.handle_request()
    server.server_close()
    if not server.received:  # type: ignore[attr-defined]
        raise TimeoutError("browser authorization was not received within 5 minutes")


def load_fresh_token(path: Path) -> str:
    auth = json.loads(path.read_text(encoding="utf-8"))
    token = auth["access_token"]
    expires_at = int(auth.get("expires_at") or _jwt_payload(token).get("exp", 0))
    if expires_at > int(time.time()) + 90:
        return token
    refreshed = _http_json(
        TOKEN_URL,
        method="POST",
        form={
            "grant_type": "refresh_token",
            "client_id": CLIENT_ID,
            "refresh_token": auth["refresh_token"],
        },
    )
    auth.update(
        access_token=refreshed["access_token"],
        refresh_token=refreshed.get("refresh_token", auth["refresh_token"]),
        expires_at=int(time.time()) + int(refreshed.get("expires_in", 300)),
        updated_at=int(time.time()),
    )
    path.write_text(json.dumps(auth, ensure_ascii=False, indent=2), encoding="utf-8")
    return auth["access_token"]


def get_shell_url(token: str, env_id: str, project_id: str, pool_id: str) -> tuple[str, str]:
    headers = {"projectId": project_id, "poolId": pool_id}
    detail_url = f"{API_BASE}/web/develop/v1/detail?{parse.urlencode({'id': env_id})}"
    detail = _http_json(detail_url, token=token, headers=headers)
    if detail.get("code") != 0:
        raise RuntimeError(f"environment detail failed: {detail}")
    pods = (detail.get("data") or {}).get("podInfoList") or []
    if not pods or not pods[0].get("podName"):
        raise RuntimeError("environment has no running pod")
    pod_name = pods[0]["podName"]
    response = _http_json(
        f"{API_BASE}/web/develop/v1/getShellVisitUrl",
        method="POST",
        token=token,
        headers=headers,
        body={"id": env_id, "podName": pod_name, "type": "terminal"},
    )
    if response.get("code") != 0 or not response.get("data"):
        raise RuntimeError(f"shell URL request failed: {response}")
    return str(response["data"]), pod_name


class WebSocket:
    def __init__(self, url: str, bearer_token: str, timeout: float = 30):
        parsed = parse.urlsplit(url)
        if parsed.scheme not in {"ws", "wss"} or not parsed.hostname:
            raise ValueError(f"invalid WebSocket URL: {url}")
        port = parsed.port or (443 if parsed.scheme == "wss" else 80)
        raw = socket.create_connection((parsed.hostname, port), timeout=timeout)
        if parsed.scheme == "wss":
            raw = ssl.create_default_context().wrap_socket(raw, server_hostname=parsed.hostname)
        self.sock = raw
        self.sock.settimeout(timeout)
        key = base64.b64encode(secrets.token_bytes(16)).decode()
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        protocol = parse.quote("Bearer " + bearer_token, safe="~()*!.'-")
        host = parsed.hostname if parsed.port is None else f"{parsed.hostname}:{parsed.port}"
        handshake = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}\r\n"
            f"Origin: {ORIGIN}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            f"Sec-WebSocket-Protocol: {protocol}\r\n\r\n"
        ).encode()
        self.sock.sendall(handshake)
        response = self._read_http_headers()
        status = response.split(b"\r\n", 1)[0]
        if b" 101 " not in status:
            self.sock.close()
            raise RuntimeError(f"WebSocket handshake failed: {status.decode('latin1')}")
        expected = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()
        )
        if expected.lower() not in response.lower():
            self.sock.close()
            raise RuntimeError("WebSocket server returned an invalid accept key")

    def _read_http_headers(self) -> bytes:
        data = bytearray()
        while b"\r\n\r\n" not in data:
            chunk = self.sock.recv(4096)
            if not chunk:
                break
            data.extend(chunk)
            if len(data) > 65536:
                raise RuntimeError("oversized WebSocket handshake")
        return bytes(data)

    def _read_exact(self, length: int) -> bytes:
        data = bytearray()
        while len(data) < length:
            chunk = self.sock.recv(length - len(data))
            if not chunk:
                raise EOFError("WebSocket closed")
            data.extend(chunk)
        return bytes(data)

    def send(self, payload: str | bytes, opcode: int = 1) -> None:
        data = payload.encode() if isinstance(payload, str) else payload
        mask = secrets.token_bytes(4)
        size = len(data)
        header = bytearray([0x80 | opcode])
        if size < 126:
            header.append(0x80 | size)
        elif size < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", size))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", size))
        header.extend(mask)
        masked = bytes(value ^ mask[index % 4] for index, value in enumerate(data))
        self.sock.sendall(header + masked)

    def recv(self) -> tuple[int, bytes]:
        first, second = self._read_exact(2)
        opcode = first & 0x0F
        masked = bool(second & 0x80)
        size = second & 0x7F
        if size == 126:
            size = struct.unpack("!H", self._read_exact(2))[0]
        elif size == 127:
            size = struct.unpack("!Q", self._read_exact(8))[0]
        mask = self._read_exact(4) if masked else b""
        payload = self._read_exact(size)
        if mask:
            payload = bytes(value ^ mask[index % 4] for index, value in enumerate(payload))
        if opcode == 9:
            self.send(payload, opcode=10)
            return self.recv()
        if opcode == 8:
            raise EOFError("WebSocket closed by server")
        return opcode, payload

    def close(self) -> None:
        try:
            self.send(b"", opcode=8)
        finally:
            self.sock.close()


def execute(
    auth_file: Path,
    env_id: str,
    project_id: str,
    pool_id: str,
    command: str,
    timeout: float,
) -> int:
    token = load_fresh_token(auth_file)
    ws_url, pod_name = get_shell_url(token, env_id, project_id, pool_id)
    marker = "__CODEX_DONE_" + secrets.token_hex(12) + "__"
    ws = WebSocket(ws_url, token, timeout=timeout)
    ws.send(json.dumps(["set_size", 160, 45]))
    ws.send(command + "\nprintf '\\n" + marker + ":%s\\n' \"$?\"\n")
    deadline = time.monotonic() + timeout
    collected = bytearray()
    matcher = re.compile(re.escape(marker.encode()) + rb":(\d+)\r?\n")
    try:
        while time.monotonic() < deadline:
            ws.sock.settimeout(max(0.2, deadline - time.monotonic()))
            _, payload = ws.recv()
            collected.extend(payload)
            match = matcher.search(collected)
            if match:
                output = collected[: match.start()].decode("utf-8", "replace")
                sys.stdout.write(output)
                if output and not output.endswith("\n"):
                    print()
                print(f"[aihuanxin pod={pod_name} exit={match.group(1).decode()}]")
                return int(match.group(1))
    finally:
        ws.close()
    raise TimeoutError(f"command did not finish within {timeout:g}s")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--auth-file", type=Path, default=DEFAULT_AUTH_FILE)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("import-auth", help="read browser token JSON from standard input")
    receive = sub.add_parser("receive-auth", help="receive one-time auth from the logged-in browser")
    receive.add_argument("--port", type=int, default=38471)
    run = sub.add_parser("exec", help="execute a command through the official web terminal")
    run.add_argument("--env-id", default=DEFAULT_ENV_ID)
    run.add_argument("--project-id", default=DEFAULT_PROJECT_ID)
    run.add_argument("--pool-id", default=DEFAULT_POOL_ID)
    run.add_argument("--timeout", type=float, default=60)
    run.add_argument("command")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.action == "import-auth":
        save_auth_from_stdin(args.auth_file)
        return 0
    if args.action == "receive-auth":
        receive_auth(args.auth_file, args.port)
        return 0
    return execute(
        args.auth_file,
        args.env_id,
        args.project_id,
        args.pool_id,
        args.command,
        args.timeout,
    )


if __name__ == "__main__":
    raise SystemExit(main())
