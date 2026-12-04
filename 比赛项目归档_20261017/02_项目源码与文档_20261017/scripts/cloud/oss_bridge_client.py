"""Send signed allowlisted jobs to an OSS restricted bridge using MinIO mc."""
from __future__ import annotations

import argparse
import hmac
import json
import re
import subprocess
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from oss_bridge_protocol import (
    ALLOWED_ACTIONS,
    add_signature,
    read_key,
    sign_message,
    validate_remote_base,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {"bridge_id", "remote_base", "hmac_key_file"}
    missing = sorted(required - set(config))
    if missing:
        raise ValueError(f"missing config fields: {', '.join(missing)}")
    validate_remote_base(config["remote_base"])
    return config


class BridgeClient:
    def __init__(self, config: dict[str, Any], config_path: Path):
        self.bridge_id = config["bridge_id"]
        self.remote_base = validate_remote_base(config["remote_base"])
        key_path = Path(config["hmac_key_file"])
        if not key_path.is_absolute():
            key_path = config_path.parent / key_path
        self.key = read_key(key_path)
        mc_bin = Path(config.get("mc_bin", "mc"))
        if mc_bin.name != str(mc_bin) and not mc_bin.is_absolute():
            mc_bin = config_path.parent.parent / mc_bin
        self.mc_bin = str(mc_bin)
        mc_config_dir = config.get("mc_config_dir")
        if mc_config_dir:
            mc_config_path = Path(mc_config_dir)
            if not mc_config_path.is_absolute():
                mc_config_path = config_path.parent / mc_config_path
            self.mc_config_dir = str(mc_config_path.resolve())
        else:
            self.mc_config_dir = None

    def _run_mc(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        command = [self.mc_bin]
        if self.mc_config_dir:
            command.extend(["--config-dir", self.mc_config_dir])
        command.extend(args)
        return subprocess.run(
            command,
            check=check,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def send(self, action: str) -> str:
        if action not in ALLOWED_ACTIONS:
            raise ValueError("action is not permitted")
        job_id = uuid.uuid4().hex
        job = add_signature(
            {
                "schema_version": 1,
                "bridge_id": self.bridge_id,
                "job_id": job_id,
                "created_at": utc_now(),
                "action": action,
            },
            self.key,
        )
        with tempfile.TemporaryDirectory(prefix="oss_bridge_client_") as temporary:
            source = Path(temporary) / f"{job_id}.json"
            source.write_text(json.dumps(job, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            self._run_mc("cp", str(source), f"{self.remote_base}/inbox/{job_id}.json")
        return job_id

    def fetch(self, job_id: str) -> dict[str, Any] | None:
        if not re.fullmatch(r"[a-f0-9]{32}", job_id):
            raise ValueError("invalid job_id")
        with tempfile.TemporaryDirectory(prefix="oss_bridge_result_") as temporary:
            destination = Path(temporary) / f"{job_id}.json"
            completed = self._run_mc(
                "cp",
                f"{self.remote_base}/results/{job_id}.json",
                str(destination),
                check=False,
            )
            if completed.returncode != 0:
                return None
            result = json.loads(destination.read_text(encoding="utf-8"))
        signature = str(result.get("signature", ""))
        if not signature or not hmac.compare_digest(signature, sign_message(result, self.key)):
            raise ValueError("result signature is invalid")
        if result.get("job_id") != job_id or result.get("bridge_id") != self.bridge_id:
            raise ValueError("result identity does not match")
        return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(".secrets/aihuanxin_oss_bridge.json"))
    subparsers = parser.add_subparsers(dest="command", required=True)
    send_parser = subparsers.add_parser("send")
    send_parser.add_argument("action", choices=sorted(ALLOWED_ACTIONS))
    send_parser.add_argument("--wait", action="store_true")
    send_parser.add_argument("--timeout", type=int, default=120)
    result_parser = subparsers.add_parser("result")
    result_parser.add_argument("job_id")
    result_parser.add_argument("--wait", action="store_true")
    result_parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()

    config_path = args.config.resolve()
    client = BridgeClient(load_config(config_path), config_path)
    job_id = client.send(args.action) if args.command == "send" else args.job_id
    print(json.dumps({"job_id": job_id, "sent": args.command == "send"}, ensure_ascii=False))
    if not args.wait:
        return 0
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        result = client.fetch(job_id)
        if result is not None:
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result.get("ok") else 2
        time.sleep(2)
    print(json.dumps({"job_id": job_id, "timeout": True}, ensure_ascii=False))
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
