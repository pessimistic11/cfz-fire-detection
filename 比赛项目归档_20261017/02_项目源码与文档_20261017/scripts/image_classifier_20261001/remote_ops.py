"""Private DPAPI-backed SSH transport; credentials and endpoints stay outside project."""
from __future__ import annotations

import argparse
import base64
import ctypes
import getpass
import json
import os
import shlex
import time
from ctypes import wintypes
from pathlib import Path


class Blob(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_ubyte))]


def crypt(data, decrypt=False):
    buffer = ctypes.create_string_buffer(data)
    source = Blob(len(data), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte)))
    output = Blob()
    function = ctypes.windll.crypt32.CryptUnprotectData if decrypt else ctypes.windll.crypt32.CryptProtectData
    if not function(ctypes.byref(source), None, None, None, None, 0, ctypes.byref(output)):
        raise ctypes.WinError()
    try:
        return ctypes.string_at(output.pbData, output.cbData)
    finally:
        ctypes.windll.kernel32.LocalFree(output.pbData)


def configure(path):
    path = Path(path)
    if path.exists():
        raise FileExistsError("new private configuration must not overwrite existing file")
    payload = {"host": input("Host: ").strip(), "port": int(input("Port: ")), "username": input("User: ").strip(), "password": getpass.getpass("Password (hidden): ")}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(base64.b64encode(crypt(json.dumps(payload).encode())))
    print("PRIVATE_CONFIGURATION_SAVED_DPAPI", flush=True)


def connect(config):
    import paramiko
    path = Path(config)
    payload = json.loads(crypt(base64.b64decode(path.read_bytes()), True))
    payload["hostname"] = payload.pop("host")
    client = paramiko.SSHClient()
    host_keys = path.parent/"known_hosts"
    if host_keys.exists():
        client.load_host_keys(str(host_keys))
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(**payload, timeout=30, banner_timeout=30, auth_timeout=30, allow_agent=False, look_for_keys=False)
    client.save_host_keys(str(host_keys))
    client.get_transport().set_keepalive(20)
    return client


def execute(client, command):
    _, stdout, stderr = client.exec_command(command)
    channel = stdout.channel
    while not channel.exit_status_ready() or channel.recv_ready() or channel.recv_stderr_ready():
        if channel.recv_ready(): print(channel.recv(65536).decode("utf-8", errors="replace"), end="", flush=True)
        if channel.recv_stderr_ready(): print(channel.recv_stderr(65536).decode("utf-8", errors="replace"), end="", flush=True)
        time.sleep(.05)
    return channel.recv_exit_status()


def upload(client, local, remote):
    import paramiko
    local = Path(local)
    if not remote.startswith("/root/fire-dino-20261001/") or "/../" in remote:
        raise ValueError("upload must stay inside new experiment directory")
    sftp = paramiko.SFTPClient.from_transport(client.get_transport(), window_size=16777216, max_packet_size=262144)
    sftp.get_channel().settimeout(180)
    for target in [remote, remote+".part"]:
        try: sftp.stat(target)
        except FileNotFoundError: pass
        else: raise FileExistsError("remote upload destination exists; no overwrite")
    started, last = time.monotonic(), [0]
    def progress(sent, total):
        if sent-last[0] >= 32*1048576 or sent == total:
            print(f"UPLOAD {sent/1048576:.0f}/{total/1048576:.0f} MiB elapsed={time.monotonic()-started:.0f}s", flush=True)
            last[0] = sent
    sftp.put(str(local), remote+".part", callback=progress, confirm=True)
    sftp.rename(remote+".part", remote)
    sftp.close()


def download(client, remote, local):
    import paramiko
    local = Path(local)
    if local.exists() or local.with_name(local.name+".part").exists():
        raise FileExistsError("download destination exists; no overwrite")
    local.parent.mkdir(parents=True, exist_ok=True)
    sftp = paramiko.SFTPClient.from_transport(client.get_transport(), window_size=16777216, max_packet_size=262144)
    sftp.get_channel().settimeout(180)
    sftp.get(remote, str(local)+".part")
    Path(str(local)+".part").rename(local)
    sftp.close()
    print(f"DOWNLOADED {local.name} bytes={local.stat().st_size}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("configure")
    q = sub.add_parser("exec"); q.add_argument("--command", required=True)
    q = sub.add_parser("upload"); q.add_argument("--local", type=Path, required=True); q.add_argument("--remote", required=True)
    q = sub.add_parser("download"); q.add_argument("--remote", required=True); q.add_argument("--local", type=Path, required=True)
    a = p.parse_args()
    if a.action == "configure": return configure(a.config)
    client = connect(a.config)
    try:
        if a.action == "exec": return execute(client, a.command)
        if a.action == "upload": return upload(client, a.local, a.remote)
        if a.action == "download": return download(client, a.remote, a.local)
    finally:
        client.close()


if __name__ == "__main__":
    import sys
    if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8")
    try:
        sys.exit(main() or 0)
    except Exception as exc:
        # Do not print host/password-bearing exception representations.
        print("REMOTE_OPERATION_FAILED "+type(exc).__name__, flush=True)
        import traceback
        for frame in traceback.extract_tb(exc.__traceback__):
            print(f"TRACE {Path(frame.filename).name}:{frame.lineno} {frame.name}", flush=True)
        sys.exit(1)
